"""Frozen backbones. The language pass retains gradients to injected features."""
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import (AutoModel, AutoTokenizer, DINOv3ViTConfig, Qwen3_5Config,
                          Qwen3_5ForConditionalGeneration)
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

from ..geometry.spatial import point_stats


class LinearPatchProjection(torch.nn.Module):
    """Reuse the frozen Conv3d parameters when each input is exactly one patch."""
    def __init__(self, conv):
        super().__init__()
        if (not isinstance(conv, torch.nn.Conv3d) or conv.groups != 1
                or conv.padding != (0, 0, 0) or conv.dilation != (1, 1, 1)
                or conv.stride != conv.kernel_size):
            raise ValueError("Expected an unpadded, non-overlapping Qwen patch projection")
        self.weight, self.bias = conv.weight, conv.bias

    def forward(self, x):
        if x.ndim != 5 or x.shape[1:] != self.weight.shape[1:]:
            raise ValueError("Expected a single prepacked patch per batch entry")
        y = torch.nn.functional.linear(x.flatten(1), self.weight.flatten(1), self.bias)
        return y[:, :, None, None, None]


def tiny_qwen(attention, vocab, *, dino_v1=False):
    kinds = (["linear_attention"] * 3 + ["full_attention"]) * 6 if dino_v1 else [
        "linear_attention", "full_attention"]
    config = Qwen3_5Config(
        image_token_id=1, vision_start_token_id=2, vision_end_token_id=3, video_token_id=4,
        tie_word_embeddings=True,
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=len(kinds),
                         layer_types=kinds,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         linear_key_head_dim=16, linear_value_head_dim=16,
                         linear_num_key_heads=2, linear_num_value_heads=2,
                         vocab_size=vocab, tie_word_embeddings=True,
                         rope_parameters=dict(rope_type="default", rope_theta=10000.,
                                              partial_rotary_factor=1., mrope_section=[3, 3, 2])),
        vision_config=dict(depth=1, hidden_size=64, num_heads=4, intermediate_size=128,
                           num_position_embeddings=64, out_hidden_size=64),
    )
    config._attn_implementation = attention
    return Qwen3_5ForConditionalGeneration(config)


class FrozenTowers:
    def __init__(self, args, device, dtype):
        self.device, self.dtype = device, dtype
        self.dino_model = getattr(args, "dino_model", "dinov3-vitb16")
        self.grid_size = args.size // 16
        self.grid = torch.tensor([[1, self.grid_size, self.grid_size]], device=device)
        self.dino = self.moge = self.depth_model = self.tokenizer = None
        if args.smoke:
            self.qwen = tiny_qwen(args.attention, args.smoke_vocab,
                                  dino_v1=args.variant.startswith("DINO-"))
            self.processor = Qwen2VLImageProcessorPil(patch_size=16)
        else:
            path = Path(args.weights) / "Qwen3.5-2B"
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.processor = Qwen2VLImageProcessorPil.from_pretrained(path, local_files_only=True)
            self.qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
                path, dtype=dtype, local_files_only=True, attn_implementation=args.attention)
        self.qwen.to(device, dtype).eval().requires_grad_(False)
        if getattr(args, "linear_patches", False):
            embed = self.qwen.model.visual.patch_embed
            embed.proj = LinearPatchProjection(embed.proj).eval()
        self.deferred_merger = None
        if args.variant.startswith("DINO-") and getattr(args, "injection", "premerge") == "premerge":
            # The HF ViT calls its merger unconditionally. Keep the original frozen
            # module outside extract() so it runs once, with gradients to the fusion.
            visual = self.qwen.model.visual
            self.deferred_merger = visual.merger
            visual.merger = torch.nn.Identity()
        if args.gradient_checkpointing:
            lm = self.qwen.model.language_model
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lm.train()
        if args.variant != "B0":
            if args.smoke:
                self.dino = AutoModel.from_config(DINOv3ViTConfig(
                    hidden_size=64, intermediate_size=128, num_attention_heads=4,
                    num_hidden_layers=1, patch_size=16, num_register_tokens=2))
            else:
                self.dino = AutoModel.from_pretrained(Path(args.weights) / self.dino_model,
                                                       dtype=dtype, local_files_only=True)
            self.dino.to(device, dtype).eval().requires_grad_(False)
        if getattr(args, "unfreeze_vision", False):
            self.qwen.model.visual.requires_grad_(True)
            if self.deferred_merger is not None:
                self.deferred_merger.requires_grad_(True)
        self.depth = getattr(args, "depth", False)
        self.depth_model_name = getattr(args, "depth_model", "depth-anything-v2-small")
        self.geometry = self.depth or getattr(args, "geometry", False) or args.variant in ("B2", "B4")
        if self.geometry and not args.smoke:
            if self.depth:
                from transformers import AutoModelForDepthEstimation
                self.depth_model = AutoModelForDepthEstimation.from_pretrained(
                    Path(args.weights) / self.depth_model_name,
                    local_files_only=True).to(device).eval().requires_grad_(False)
            else:
                from moge.model.v2 import MoGeModel
                path = Path(args.weights) / "moge-2-vits-normal" / "model.pt"
                self.moge = MoGeModel.from_pretrained(str(path)).to(device).eval().requires_grad_(False)

    def encode(self, prompt, symbols):
        count = self.grid_size ** 2 // 4
        if self.tokenizer is None:
            ids = [2] + [1] * count + [3] + [8 + c for c in prompt.encode("ascii")]
            codes = [8 + ord(str(i)) for i in symbols]
        else:
            msgs = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": prompt}]}]
            tok = self.tokenizer
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            ids = tok.encode(text.replace("<|image_pad|>", "<|image_pad|>" * count),
                             add_special_tokens=False)
            rows = [tok.encode(str(s), add_special_tokens=False) for s in symbols]
            if any(len(row) != 1 for row in rows):
                raise ValueError("Each output digit must have one vocabulary ID")
            codes = [row[0] for row in rows]
        if len(set(codes)) != len(codes) or ids.count(self.qwen.config.image_token_id) != count:
            raise ValueError("Invalid class codes or image placeholder count")
        return torch.tensor([ids], device=self.device), torch.tensor([codes], device=self.device)

    def extract(self, rgb):
        # Keep the graph when the visual tower is unfrozen; frozen weights still
        # produce no graph because no input requires grad.
        s = self.grid_size
        images = list(rgb.unbind()) if rgb.ndim == 4 else [rgb]
        b = len(images)
        inp = self.processor(images=images, do_resize=False, do_rescale=False, return_tensors="pt")
        if inp.image_grid_thw.tolist() != [[1, s, s]] * b:
            raise ValueError("Expected square images with 16-pixel patches")
        vis = self.qwen.model.visual(inp.pixel_values.to(self.device, self.dtype),
                                     grid_thw=self.grid.expand(b, -1).contiguous())
        pre = vis.last_hidden_state.view(b, s//2, s//2, 2, 2, -1).permute(0, 1, 3, 2, 4, 5)
        pre = pre.reshape(b, s*s, -1)
        if self.dino is None:
            return pre.float(), vis.pooler_output, None
        rgb = rgb.to(self.device)
        mean = rgb.new_tensor([.485, .456, .406])[:, None, None]
        std = rgb.new_tensor([.229, .224, .225])[:, None, None]
        d = self.dino(((rgb - mean) / std).to(self.dtype).reshape(b, 3, s*16, s*16)).last_hidden_state
        features = torch.cat((pre, d[:, 1 + self.dino.config.num_register_tokens:]), -1)
        stats = None
        if self.geometry:
            if self.depth_model is not None:
                rgb_b = rgb.unsqueeze(0) if rgb.ndim == 3 else rgb
                x = F.interpolate(rgb_b, size=(518, 518), mode="bilinear", align_corners=False)
                mean = x.new_tensor([.485, .456, .406])[:, None, None]
                std = x.new_tensor([.229, .224, .225])[:, None, None]
                with torch.no_grad():
                    pred = self.depth_model(pixel_values=((x - mean) / std).to(self.dtype)).predicted_depth
                depth = pred.float()
                scale = depth.flatten(1).median(1).values.clamp_min(1e-6)
                z = depth / scale[:, None, None]
                h, w = z.shape[-2:]
                yy, xx = torch.meshgrid(
                    torch.linspace(-1, 1, h, device=z.device),
                    torch.linspace(-1, 1, w, device=z.device), indexing="ij")
                xyz = torch.stack((xx.expand_as(z), yy.expand_as(z), z), -1)
                valid = torch.ones_like(z, dtype=torch.bool)
                stats = point_stats(xyz, valid, s)
            else:
                batch_images = [rgb] if rgb.ndim == 3 else list(rgb.unbind())
                rows = []
                for image in batch_images:
                    if self.moge is None:
                        # Smoke fixture only. Never substitute synthetic depth for missing real weights.
                        xyz = torch.cat((image[:2], 1 + image[2:]), 0).permute(1, 2, 0)
                        valid = torch.ones_like(xyz[..., 0], dtype=torch.bool)
                    else:
                        result = self.moge.infer(image, num_tokens=1200, force_projection=True, apply_mask=True)
                        xyz, valid = result["points"], result["mask"]
                    rows.append(point_stats(xyz[None], valid[None], s))
                stats = torch.cat(rows, 0)
        return features.float(), None if self.deferred_merger is not None else vis.pooler_output, stats

    def merge_fused(self, fused):
        """Restore Qwen's contiguous 2x2 patch groups from the row-major dense grid."""
        s = self.grid_size
        grouped = fused.reshape(len(fused), s // 2, 2, s // 2, 2, -1).permute(0, 1, 3, 2, 4, 5)
        return self.deferred_merger(grouped.reshape(-1, fused.size(-1)).to(self.dtype))

    def language_inputs(self, ids, merged, mask=None):
        q = self.qwen
        image = ids == q.config.image_token_id
        x = q.get_input_embeddings()(ids).clone()
        x[image] = merged.to(x.dtype)
        if mask is None:
            mask = torch.ones_like(ids)
        pos = q.model.compute_3d_position_ids(
            input_ids=ids, inputs_embeds=x, image_grid_thw=self.grid.expand(len(ids), -1).contiguous(),
            attention_mask=mask, mm_token_type_ids=image.long())
        return x, pos, mask, image

    def language(self, ids, merged):
        x, pos, mask, image = self.language_inputs(ids, merged)
        h = self.qwen.model.language_model(inputs_embeds=x, position_ids=pos,
                                           attention_mask=mask, use_cache=False).last_hidden_state
        end = image.long().argmax(1) + self.grid_size ** 2 // 4 + 1
        valid = torch.arange(ids.size(1), device=self.device)[None] >= end[:, None]
        return h.float(), valid
