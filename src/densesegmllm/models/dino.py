"""DINO-only V1. All indices exposed by this module are one-based."""
from contextlib import ExitStack
import math

import torch
from torch import nn
import torch.nn.functional as F

from ..data.rules import MARKER
from .geometry.spatial import SpatialFusion, pool_grid
from .heads.vocabulary import full_vocab_predict


VARIANTS = ("DINO-Base", "DINO-S", "DINO-B")


def response_ids(towers, text):
    if towers.tokenizer is None:
        return [8 + c for c in text.encode("ascii")]
    return towers.tokenizer.encode(text, add_special_tokens=False)


def eos_id(towers):
    return 5 if towers.tokenizer is None else towers.tokenizer.eos_token_id


class LowRank(nn.Module):
    """Train a residual on a frozen linear layer. Keep the base out of checkpoints."""
    def __init__(self, base, rank):
        super().__init__()
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        base.register_forward_hook(self._add)

    def _add(self, module, inputs, output):
        # LoRA alpha = 2 * rank. The hook is also active during checkpoint replay.
        return output + 2 * self.up(self.down(inputs[0].float())).to(output.dtype)


class DenseBlock(nn.Module):
    """Only dense queries update. Context and dense K/V share one softmax."""
    def __init__(self, width, language, baseline=False):
        super().__init__()
        self.d_norm = nn.RMSNorm(width, eps=1e-6)
        self.h_norm = nn.RMSNorm(language, eps=1e-6)
        self.q = nn.Linear(width, width, bias=False)
        self.context_kv = nn.Linear(language, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.baseline = baseline
        if not baseline:
            self.dense_kv = nn.Linear(width, 2 * width, bias=False)
            self.norm = nn.RMSNorm(width, eps=1e-6)
            self.gate_up = nn.Linear(width, 6 * width, bias=False)
            self.down = nn.Linear(3 * width, width, bias=False)

    def forward(self, dense, context, context_mask=None):
        def heads(x):
            return x.unflatten(-1, (8, -1)).transpose(1, 2)

        x = self.d_norm(dense)
        kv = self.context_kv(self.h_norm(context.float()))
        if not self.baseline:
            kv = torch.cat((self.dense_kv(x), kv), dim=1)
            if context_mask is not None:
                context_mask = F.pad(context_mask, (0, x.size(1)), value=True)
        k, v = kv.chunk(2, dim=-1)
        result = F.scaled_dot_product_attention(heads(self.q(x)), heads(k), heads(v),
                                                attn_mask=context_mask, is_causal=False)
        dense = dense + self.out(result.transpose(1, 2).flatten(2))
        if not self.baseline:
            gate, up = self.gate_up(self.norm(dense)).chunk(2, dim=-1)
            dense = dense + self.down(F.silu(gate) * up)
        return dense


def grid_encoding(side, width):
    # Row-major coordinates match the unpacked Qwen and DINO patch grids.
    axis = torch.arange(side, dtype=torch.float32)
    phase = axis[:, None] * torch.exp(-math.log(10000) * torch.arange(width // 4) / (width // 4))
    emb = torch.cat((phase.sin(), phase.cos()), -1)
    return torch.cat((emb[:, None].expand(-1, side, -1),
                      emb[None].expand(side, -1, -1)), dim=-1).reshape(1, side * side, width)


class DinoSegmenter(nn.Module):
    """One image, unpadded context. Only adapters, experts and optional LoRA train."""
    def __init__(self, towers, variant, width, lora_rank=0, injection="premerge",
                 read_layers=None, lora_targets="qv", lora_vision=False, lora_dino=False,
                 focus=False):
        super().__init__()
        if variant not in VARIANTS or width % 8:
            raise ValueError("DINO V1 requires a DINO variant and width divisible by 8")
        cfg = towers.qwen.config
        language = cfg.text_config.hidden_size
        full = tuple(i for i, kind in enumerate(cfg.text_config.layer_types, 1)
                     if kind == "full_attention")
        if full != (4, 8, 12, 16, 20, 24):
            raise ValueError(f"Expected Qwen3.5-2B full attention schedule, got {full}")
        layers = {"DINO-Base": full[-1:], "DINO-S": full[1::2], "DINO-B": full}
        if read_layers is not None:
            read_layers = tuple(int(i) for i in read_layers)
            if (not read_layers or list(read_layers) != sorted(set(read_layers))
                    or read_layers[0] < 1 or read_layers[-1] > len(cfg.text_config.layer_types)):
                raise ValueError("read_layers must be strictly increasing LM layer indices in range")
            layers = read_layers
        else:
            layers = layers[variant]
        self.read_layers = layers
        self.inject_layers = {"premerge": (), "early": (1, 2, 3), "input": (0,), "full": (4, 8, 12)}[injection]
        self.premerge = injection == "premerge"
        if self.premerge != (towers.deferred_merger is not None):
            raise ValueError("Backbones and segmenter must use the same merger placement")
        self.q_dim = cfg.vision_config.hidden_size
        self.sync_qa = False
        d_dim = towers.dino.config.hidden_size
        self.q_align = nn.Sequential(nn.LayerNorm(self.q_dim), nn.Linear(self.q_dim, width))
        if self.premerge:
            self.d_align = nn.Sequential(nn.LayerNorm(d_dim), nn.Linear(d_dim, width),
                                         nn.GELU(), nn.Linear(width, self.q_dim))
            self.scales = nn.Parameter(torch.tensor([0.02]))
        else:
            self.d_align = nn.Sequential(nn.LayerNorm(d_dim), nn.Linear(d_dim, width))
            self.fuse = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.LayerNorm(width))
            self.inject = nn.ModuleList(nn.Linear(width, language) for _ in self.inject_layers)
            self.scales = nn.Parameter(torch.full((len(self.inject_layers),), 0.02))
        self.register_buffer("position", grid_encoding(towers.grid_size, width), persistent=False)
        self.spatial = SpatialFusion(towers.grid_size, width, False) if towers.geometry else None
        self.focus = None
        if focus:
            # CoPRS-style focus query: the marker hidden state (last token) produces
            # a spatial gate over the detail grid. It interacts with the dense experts.
            self.focus = nn.Sequential(nn.LayerNorm(language), nn.Linear(language, width),
                                       nn.GELU(), nn.Linear(width, width))
            self.heat_proj = nn.Linear(width, width, bias=False)
            self.heat_scale = nn.Parameter(torch.tensor(0.02))
        self.blocks = nn.ModuleList(DenseBlock(width, language, baseline=variant == "DINO-Base")
                                    for _ in self.read_layers)
        self.project = nn.Sequential(nn.Linear(width, language), nn.RMSNorm(language, eps=1e-6))
        self.lora = nn.ModuleList()
        if lora_rank:
            if lora_targets not in ("qv", "qkvo_mlp", "all"):
                raise ValueError(f"Unknown LoRA targets: {lora_targets}")
            for i, kind in enumerate(cfg.text_config.layer_types, 1):
                if kind == "full_attention":
                    layer = towers.qwen.model.language_model.layers[i-1]
                    attn = layer.self_attn
                    if lora_targets == "qv":
                        modules = (attn.q_proj, attn.v_proj)
                    else:
                        modules = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj,
                                   layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
                elif lora_targets == "all":
                    layer = towers.qwen.model.language_model.layers[i-1]
                    attn = layer.linear_attn
                    modules = (attn.out_proj, attn.in_proj_qkv, attn.in_proj_z,
                               layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
                else:
                    continue
                for linear in modules:
                    self.lora.append(LowRank(linear, lora_rank))
            if lora_vision:
                for block in towers.qwen.model.visual.blocks:
                    for linear in (block.attn.qkv, block.attn.proj,
                                   block.mlp.linear_fc1, block.mlp.linear_fc2):
                        self.lora.append(LowRank(linear, lora_rank))
                merger = towers.deferred_merger
                if merger is None:
                    merger = towers.qwen.model.visual.merger
                for linear in (merger.linear_fc1, merger.linear_fc2):
                    self.lora.append(LowRank(linear, lora_rank))
            if lora_dino:
                for layer in towers.dino.model.layer:
                    for linear in (layer.attention.q_proj, layer.attention.k_proj,
                                   layer.attention.v_proj, layer.attention.o_proj,
                                   layer.mlp.up_proj, layer.mlp.down_proj):
                        self.lora.append(LowRank(linear, lora_rank))

    def align(self, towers, visual):
        pre, merged, stats = visual
        if self.premerge:
            # Share one high-resolution grid. Only the language path reduces resolution.
            fused = pre[..., :self.q_dim] + self.scales * self.d_align(pre[..., self.q_dim:])
            fine = self.q_align(fused) + self.position
            merged = towers.merge_fused(fused)
            residuals = {}
        else:
            q = self.q_align(pre[..., :self.q_dim])
            d = self.d_align(pre[..., self.q_dim:])
            fine = self.fuse(torch.cat((q, d), dim=-1)) + self.position
            pooled = pool_grid(fine)
            residuals = {i: layer(pooled) * self.scales[j] for j, (i, layer)
                         in enumerate(zip(self.inject_layers, self.inject))}
        if self.spatial is not None:
            fine = self.spatial(fine, stats)
        return fine, merged, residuals

    def _language(self, towers, ids, merged, residuals, *, cache=None, generate=False, mask=None):
        # Only prefill contains image tokens. Incremental decoding reuses Qwen's cache.
        core = towers.qwen.model
        lm = core.language_model
        deltas = {}
        if cache is None:
            x, pos, mask, image = towers.language_inputs(ids, merged, mask)
            idx = image[0].nonzero().flatten()
            for layer, delta in residuals.items():
                # Build the scattering operation outside the checkpointed layer.
                deltas[layer] = torch.zeros_like(x).index_copy(1, idx, delta.to(x.dtype))
            if 0 in deltas:
                x = x + deltas[0]
        else:
            x = towers.qwen.get_input_embeddings()(ids[:, -1:])
            mask = torch.ones_like(ids)
            pos = core.compute_3d_position_ids(
                input_ids=None, inputs_embeds=x, attention_mask=mask, past_key_values=cache
            )[..., -1:]

        states = {}

        def observe(i):
            def hook(module, args, output):
                if i in deltas:
                    output = output + deltas[i]
                if i in self.read_layers:
                    states[i] = output
                return output
            return hook

        # Captures block outputs before the final LM norm. Residual addition
        # saves no backward tensors. Hooks cannot leak across examples.
        with ExitStack() as stack:
            for i in sorted((set(deltas) | set(self.read_layers)) - {0}):
                stack.callback(lm.layers[i-1].register_forward_hook(observe(i)).remove)
            out = lm(inputs_embeds=x, position_ids=pos, attention_mask=mask,
                     past_key_values=cache, use_cache=generate)
        return out.last_hidden_state, tuple(states[i] for i in self.read_layers), out.past_key_values

    def readout(self, fine, states, mask=None):
        context_mask = mask[:, None, None, :].bool() if mask is not None else None
        if self.focus is not None and states:
            # The marker / answer ends the sequence, so its last hidden state is
            # the focus token. Use it as a query over the detail grid.
            query = self.focus(states[-1][:, -1])
            query = F.normalize(query, dim=-1, eps=1e-6)
            heat = (F.normalize(fine, dim=-1, eps=1e-6) * query[:, None]).sum(-1)
            heat = torch.sigmoid(heat / fine.size(-1) ** 0.5)
            fine = fine + self.heat_scale * heat[..., None] * self.heat_proj(fine)
        for block, state in zip(self.blocks, states):
            fine = block(fine, state, context_mask)
        return self.project(fine)

    def forward(self, towers, visual, ids, *, segment=True, mask=None, seg_rows=None):
        """Teacher forcing. ids include the answer prefix up to and including <SEG>."""
        fine, merged, residuals = self.align(towers, visual)
        hidden, states, _ = self._language(towers, ids, merged, residuals, mask=mask)
        if seg_rows is not None:
            fine = fine.index_select(0, seg_rows)
            states = tuple(h.index_select(0, seg_rows) for h in states)
            mask = mask.index_select(0, seg_rows)
        if not segment and self.sync_qa:
            # Other ranks may be segmenting. Participate in the same gradient
            # reductions with zero contribution, without evaluating the expert.
            zero = sum(p.reshape(-1)[0] * 0 for p in self.parameters())
            hidden = hidden + zero.to(hidden.dtype)
        return (self.readout(fine, states, mask) if segment else None), hidden

    @torch.no_grad()
    def generate(self, towers, visual, prompt_ids, max_tokens=64, chunk=64):
        """Greedy, single-image generation. No forced mask when the marker is absent."""
        fine, merged, residuals = self.align(towers, visual)
        marker = response_ids(towers, MARKER)
        table = towers.qwen.lm_head.weight
        tokens, history, cache = [], [[] for _ in self.blocks], None
        ids = prompt_ids
        for _ in range(max_tokens + 1):
            hidden, states, cache = self._language(towers, ids, merged, residuals,
                                                   cache=cache, generate=True)
            for stream, state in zip(history, states):
                stream.append(state)
            # Run the marker's last token through Qwen before reading its state.
            if tokens[-len(marker):] == marker:
                context = [torch.cat(stream, dim=1) for stream in history]
                features = self.readout(fine, context)
                return tokens, full_vocab_predict(features, table, chunk)
            if len(tokens) == max_tokens:
                break
            token = F.linear(hidden[:, -1].to(table.dtype), table).argmax(-1).item()
            if token == eos_id(towers):
                break
            tokens.append(token)
            ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
        return tokens, None
