"""Free-generation validation and retention for complete, resumable checkpoints."""
import json
from pathlib import Path
import uuid

from ..evaluation.swap import evaluate_loaded


def validate(acc, model, towers, args, step):
    if args.fsdp2:
        model.unshard()
    else:
        model = acc.unwrap_model(model)
    lm = towers.qwen.model.language_model
    was_training, was_lm_training = model.training, lm.training
    model.eval()
    lm.eval()
    result = None
    try:
        if acc.is_main_process:
            scores = {}
            for path in args.val_manifest:
                scores[str(path)] = evaluate_loaded(
                    model, towers, args, acc.device, path, None, 10**9, True, 32, True)
            # Equal dataset weights. A single good direction cannot dominate the score.
            score = sum(min(r["grid_fg_iou"] or 0., r["swapped_grid_fg_iou"] or 0.)
                        for r in scores.values()) / len(scores)
            result = dict(step=step, score=score, datasets=scores)
            line = json.dumps(result, allow_nan=False)
            print("validation", line, flush=True)
            with (args.output / "validation.jsonl").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
    finally:
        model.train(was_training)
        lm.train(was_lm_training)
        if args.fsdp2:
            model.reshard()
    acc.wait_for_everyone()
    return result


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def prune_for_save(root, limit):
    """Drop one old non-best checkpoint before writing the next one.

    This keeps the transient disk use at ``limit`` checkpoints instead of
    ``limit + 1`` when checkpoints are large. The best and latest slots are
    preserved by the normal commit after the save.
    """
    index = root / "checkpoints.json"
    if not limit or not index.is_file():
        return
    state = json.loads(index.read_text(encoding="utf-8"))
    while len(state["steps"]) >= limit:
        best = state.get("best")
        old = next((i for i in state["steps"] if not best or i != best["step"]), None)
        if old is None:
            break
        folder = root / f"step-{old:06d}"
        if folder.is_symlink() or folder.resolve().parent != root.resolve():
            raise ValueError(f"Unsafe checkpoint directory {folder}")
        meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if meta["owner"] != state["owner"] or meta["step"] != old:
            raise ValueError(f"Checkpoint ownership mismatch {folder}")
        for name in meta["files"]:
            if Path(name).name != name:
                raise ValueError("Invalid checkpoint filename")
            (folder / name).unlink(missing_ok=True)
        (folder / "run.json").unlink()
        if not any(folder.iterdir()):
            folder.rmdir()
        state["steps"].remove(old)
        remaining = state["steps"]
        state["latest"] = f"step-{remaining[-1]:06d}" if remaining else None
        write_json(index, state)


def commit_checkpoint(folder, config, step, validation, limit):
    """Register only checkpoints created here. Never prune unrelated directories."""
    root = folder.parent
    index = root / "checkpoints.json"
    state = (json.loads(index.read_text(encoding="utf-8")) if index.exists() else
             dict(owner=uuid.uuid4().hex, steps=[], best=None))
    if state["steps"] and step <= state["steps"][-1]:
        raise ValueError("Resume the latest checkpoint or specify a new output directory")
    if not (folder / "model.safetensors").is_file() or not any(folder.glob("optimizer.*")):
        raise ValueError(f"Incomplete checkpoint {folder}")
    names = sorted(p.name for p in folder.iterdir() if p.is_file() and p.name != "run.json")
    write_json(folder / "run.json", dict(config=config, step=step, owner=state["owner"],
                                        validation=validation, files=names))
    state["steps"].append(step)
    state["latest"] = folder.name
    best = state["best"]
    if validation is not None and (best is None or validation["score"] > best["score"]):
        best = dict(step=step, score=validation["score"], folder=folder.name)
        state["best"] = best
    write_json(index, state)
    while limit and len(state["steps"]) > limit:
        old = next(i for i in state["steps"] if not best or i != best["step"])
        obsolete = root / f"step-{old:06d}"
        if obsolete.is_symlink() or obsolete.resolve().parent != root.resolve():
            raise ValueError(f"Unsafe checkpoint directory {obsolete}")
        meta = json.loads((obsolete / "run.json").read_text(encoding="utf-8"))
        if meta["owner"] != state["owner"] or meta["step"] != old:
            raise ValueError(f"Checkpoint ownership mismatch {obsolete}")
        for name in meta["files"]:
            if Path(name).name != name:
                raise ValueError("Invalid checkpoint filename")
            (obsolete / name).unlink(missing_ok=True)
        (obsolete / "run.json").unlink()
        if not any(obsolete.iterdir()):
            obsolete.rmdir()
        state["steps"].remove(old)
        write_json(index, state)
