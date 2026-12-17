"""DINO V1 data mixtures and text supervision."""
import json
from pathlib import Path
import random

from safetensors.torch import load_model
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..data.segmentation import SegmentationData, prepare_image
from ..data.rules import examples, paired, read_rule
from ..data.shards import ShardedRows, open_photo
from ..models.dino import MARKER, DinoSegmenter, eos_id, response_ids
from ..models.heads.vocabulary import dense_loss


class Mixture:
    """An exact, shuffled task schedule. Shard its global positions, including on resume."""
    def __init__(self, sources, size, seed, smoke=False):
        self.seed = seed
        self.sources, self.cycle = [], []
        self._orders = {}
        self.paired_sources = set()
        self.echo_sources = set()
        for i, src in enumerate(sources):
            kind = src["task"]
            if kind not in ("seg", "list", "qa") or src["count"] <= 0:
                raise ValueError("Expected seg/list/qa and a positive count")
            data = SegmentationData(None if smoke else src["manifest"], size,
                                    src.get("mapping", "fixed"), seed)
            if isinstance(data.rows, ShardedRows):
                if data.rows.qa != (kind == "qa"):
                    raise ValueError("Wrong task for this shard index")
                if not data.rows.qa and data.mapping != "rules":
                    raise ValueError("Use --mapping rules with VLM shard indexes")
            if src.get("echo", False):
                if data.mapping != "rules":
                    raise ValueError("Echo requires rules")
                self.echo_sources.add(i)
            if data.mapping not in ("fixed", "swap", "random", "rules"):
                raise ValueError("Invalid mapping")
            if data.mapping == "rules" and kind != "seg":
                raise ValueError("Rule rows require segmentation supervision")
            if data.mapping == "rules" and paired(data.rows):
                self.paired_sources.add(i)
            self.sources.append((kind, data, src["count"]))
            self.cycle.extend((i, j) for j in range(src["count"]))

    def order(self, source, epoch):
        # Cache one permutation per source, including the global schedule. A
        # shared eight-entry LRU would reshuffle large shards on a nine-way mix.
        if source not in self._orders or self._orders[source][0] != epoch:
            self._orders[source] = (epoch, self._shuffle(source, epoch))
        return self._orders[source][1]

    def _shuffle(self, source, epoch):
        n = len(self.cycle) if source == -1 else len(self.sources[source][1])
        # A single source needs only its row shuffle, never a second cycle shuffle.
        if source == -1 and len(self.sources) == 1 and self.paired_sources:
            return range(n)
        if (source == -1 and self.paired_sources
                and all(count % 2 == 0 for _, _, count in self.sources)):
            # Keep both directions within the same optimizer update when mixing sources.
            pairs = list(range(0, n, 2))
            random.Random(f"{self.seed}/pairs/{epoch}").shuffle(pairs)
            return [j for i in pairs for j in (i, i + 1)]
        stride = 2 if source in self.paired_sources else 1
        indices = list(range(0, n, stride))
        rng = random.Random(f"{self.seed}/{source}/{epoch}")
        rng.shuffle(indices)
        if stride == 2:
            return [j for i in indices for j in rng.sample([i, i + 1], 2)]
        return indices

    def __getitem__(self, offset):
        repeat, pos = divmod(offset, len(self.cycle))
        src, j = self.cycle[self.order(-1, repeat)[pos]]
        kind, data, count = self.sources[src]
        epoch, i = divmod(repeat * count + j, len(data))
        row = self.order(src, epoch)[i]
        if data.mapping == "rules":
            rgb, labels, query, classes = data.example(row)
            if data.rows is None:
                record = next(examples(dict(query=query, classes=classes), row, self.seed))[1]
            else:
                record = data.rows[row]
            return rgb, labels, *read_rule(record, echo=src in self.echo_sources)
        if kind == "qa":
            if data.rows is None:
                rgb = data.example(row)[0]
                return rgb, None, "What color is the rectangle?", [], "Red."
            rec = data.rows[row]
            with open_photo(data.root, rec["image"]) as image:
                rgb, _ = prepare_image(image, None, data.size, 0)
            if not rec["answer"].strip() or MARKER in rec["answer"]:
                raise ValueError("QA targets must be nonempty and exclude the mask marker")
            return rgb, None, rec["query"], [], rec["answer"]
        if kind == "list":
            rgb, labels, _, classes = data.example(row)
            if (labels.sum(0)[1:] == 0).any():
                raise ValueError("Auto-list requires present foreground classes only")
            symbols = list(range(len(classes)))
            answer = "\n".join(f"{name} = {i}" for i, name in enumerate(classes))
            return rgb, labels, "List and segment the visible classes.", symbols, answer + "\n"
        rgb, labels, query, symbols = data[epoch * len(data) + row]
        return rgb, labels, query, symbols, ""


def build_model(towers, args):
    return DinoSegmenter(towers, args.variant, args.width, args.lora_rank, args.injection,
                         getattr(args, "read_layers", None),
                         getattr(args, "lora_targets", "qv"),
                         getattr(args, "lora_vision", False),
                         getattr(args, "lora_dino", False),
                         getattr(args, "focus", False))


def initialize(model, folder, args):
    """Transfer adapters across stages, allowing new LoRA parameters only."""
    prev = json.loads((folder / "run.json").read_text(encoding="utf-8"))["config"]
    for k in ("variant", "width", "injection", "smoke", "smoke_vocab", "weights"):
        if prev[k] != (str(args.weights) if k == "weights" else getattr(args, k)):
            raise ValueError(f"Incompatible initialization: {k}")
    if prev["size"] != args.size and not getattr(args, "resize_init", False):
        raise ValueError(f"Incompatible initialization: size {prev['size']} -> {args.size}; "
                         "use --resize-init to adapt a DINO V1 stage to a new image/grid size")
    if args.smoke and prev["seed"] != args.seed:
        raise ValueError("Smoke backbones depend on the random seed")
    missing, unexpected = load_model(model, str(folder / "model.safetensors"), strict=False)
    if unexpected or any(not k.startswith("lora.") for k in missing) or (missing and prev["lora_rank"]):
        raise ValueError(f"Invalid transfer keys: {missing}, {unexpected}")


def _text_ce(h, table, y):
    logits = F.linear(h.to(table.dtype), table)
    return F.cross_entropy(logits.float(), y, reduction="sum")


def supervised_step(net, towers, sample, chunk, text_weight, max_seq_len=1024):
    return supervised_batch(net, towers, [sample], chunk, text_weight, max_seq_len)


def _encode(towers, sample, max_seq_len):
    _, labels, prompt, symbols, answer = sample
    prefix, codes = towers.encode(prompt, symbols)
    is_seg = labels is not None
    # Encode the marker separately so its IDs have an unambiguous suffix even
    # when the tokenizer would merge the newline and the next punctuation.
    end = response_ids(towers, MARKER) if is_seg else [eos_id(towers)]
    target = prefix.new_tensor(response_ids(towers, answer) + end)
    ids = torch.cat((prefix, target[None]), dim=1)
    if ids.size(1) > max_seq_len:
        raise ValueError(f"Sequence length {ids.size(1)} exceeds --max-seq-len {max_seq_len} "
                         "including image tokens. Refusing to truncate the mapping or marker.")
    return ids[0], codes, target


def supervised_batch(net, towers, samples, chunk, text_weight, max_seq_len=1024):
    """Batch both backbones, then average the per-image losses with equal weight."""
    encoded = [_encode(towers, sample, max_seq_len) for sample in samples]
    sequences = [row[0] for row in encoded]
    ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
    mask = None
    if len(samples) > 1:
        lengths = ids.new_tensor([seq.numel() for seq in sequences])
        mask = (torch.arange(ids.size(1), device=ids.device) < lengths[:, None]).long()
    seg = [i for i, sample in enumerate(samples) if sample[1] is not None]
    rows = ids.new_tensor(seg) if 0 < len(seg) < len(samples) else None
    rgb = torch.stack([sample[0] for sample in samples])
    features, hidden = net(towers, towers.extract(rgb), ids, segment=bool(seg), mask=mask,
                           seg_rows=rows)
    stats = torch.zeros(5, device=ids.device)
    losses = []
    j = 0
    for i, (seq, codes, target) in enumerate(encoded):
        labels = samples[i][1]
        grid = None if labels is None else features[j:j+1]
        j += int(labels is not None)
        loss, metrics = _image_loss(hidden[i, :seq.numel()], grid, towers.qwen.lm_head.weight,
                                    codes, target, labels, chunk, text_weight)
        losses.append(loss)
        stats += metrics
    return torch.stack(losses).mean(), stats


def _image_loss(hidden, features, table, codes, target, labels, chunk, text_weight):
    text_ce = hidden.new_zeros((), dtype=torch.float32)
    if text_weight:
        # Assistant next-token loss only. The final position has no next target.
        h = hidden[-len(target)-1:-1]
        pieces = [checkpoint(_text_ce, x, table, y, use_reentrant=False, preserve_rng_state=False)
                  for x, y in zip(h.split(chunk), target.split(chunk))]
        text_ce = torch.stack(pieces).sum() / len(target)
    stats = torch.zeros(5, device=hidden.device)
    if labels is None:
        return text_weight * text_ce, stats
    labels = labels[None].to(hidden.device)
    loss, pred = dense_loss(features, table, codes, labels, chunk)
    matches = pred[..., None] == codes[:, None]
    mass = labels.sum(-1)
    stats[:3] = torch.stack(((matches.any(-1) * mass).sum(), (labels * matches).sum(), mass.sum()))
    stats[3] = loss.detach()
    stats[4] = 1
    return loss + text_weight * text_ce, stats
