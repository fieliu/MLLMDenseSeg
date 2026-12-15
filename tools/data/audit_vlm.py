"""Verify every VLM pair, mask and training sequence length with the real tokenizer."""
import argparse
from collections import Counter
import json
from pathlib import Path

from pycocotools import mask as coco
from transformers import AutoTokenizer

from densesegmllm.data.rules import MARKER, paired, read_rule
from densesegmllm.data.shards import ShardedRows


def audit(index, tok, size, limit, echo=False):
    rows = ShardedRows(index)
    placeholder = "TRAIN_PROMPT_PLACEHOLDER"
    def template(text):
        return tok.apply_chat_template([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": text}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    layout = template(placeholder)
    image = "<|image_pad|>"
    if layout.count(image) != 1 or layout.count(placeholder) != 1:
        raise ValueError("Unexpected Qwen image template")
    extra = (size // 32) ** 2 - 1
    marker = len(tok.encode(MARKER, add_special_tokens=False))
    lengths = Counter()
    prompts, responses = [], []

    def flush():
        # A single special image ID expands to the known grid length. Verify this
        # against the exact training template once per shard.
        ids = tok.backend_tokenizer.encode_batch(prompts, add_special_tokens=False)
        targets = tok.backend_tokenizer.encode_batch(responses, add_special_tokens=False)
        end_tokens = 1 if rows.qa else marker
        lengths.update(len(seq.ids) + extra + len(target.ids) + end_tokens
                       for seq, target in zip(ids, targets))
        prompts.clear()
        responses.clear()

    for shard, end in zip(rows.files, rows.ends):
        with shard.open(encoding="utf-8") as f:
            n = 0
            for line in f:
                pair = [json.loads(line)]
                if rows.paired:
                    pair.append(json.loads(next(f)))
                n += len(pair)
                for row in pair:
                    row["image"], = row["images"]
                    user, answer = row["messages"]
                    if not user["content"].startswith("<image>") or (user["role"], answer["role"]) != ("user", "assistant"):
                        raise ValueError("Invalid conversation")
                    row.update(prompt=user["content"][7:], answer=answer["content"])
                    if rows.qa:
                        prompt, text = row["prompt"], row["answer"]
                        if not text.strip() or MARKER in prompt + text:
                            raise ValueError("Unexpected mask instruction in QA")
                    else:
                        prompt, _, text = read_rule(row, echo=echo)
                    if "<|" in prompt + text or "<image>" in prompt + text:
                        raise ValueError("Unexpected special token")
                    if n == len(pair):
                        expected = template(prompt).replace(image, image * (extra + 1))
                        if tok.encode(expected, add_special_tokens=False).count(tok.convert_tokens_to_ids(image)) != extra + 1 or template(prompt) != layout.replace(placeholder, prompt):
                            raise ValueError("Image token expansion mismatch")
                    prompts.append(layout.replace(placeholder, prompt))
                    responses.append(text)
                if len(prompts) >= 512:
                    flush()
                if rows.qa:
                    continue
                if not paired(pair) or pair[0]["mask"] != pair[1]["mask"]:
                    raise ValueError(f"Unpaired records in {shard}")
                mask = pair[0]["mask"]
                if isinstance(mask, str):
                    if not (index.parent / mask).is_file():
                        raise FileNotFoundError(mask)
                elif not coco.area(mask):
                    raise ValueError("Empty RLE")
            if sum(lengths.values()) + len(prompts) != end:
                raise ValueError("Shard count mismatch")
    if prompts:
        flush()
    report = dict(source=index.parent.name, rows=sum(lengths.values()), shards=len(rows.files),
                  shortest=min(lengths), longest=max(lengths), over_limit=sum(
                      count for length, count in lengths.items() if length > limit))
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--tokenizer", default="weights/Qwen3.5-2B")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--echo", action="store_true", help="Include repeated tables for given mappings")
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    reports = [audit(path, tokenizer, args.size, args.max_seq_len, args.echo)
               for path in sorted(args.root.glob("*/index.json"))]
    if not reports or any(r["over_limit"] for r in reports):
        raise SystemExit("Check missing or overlength data")
