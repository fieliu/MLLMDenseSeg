from pathlib import Path
import io
import json
import tomllib
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from densesegmllm.data.rules import MARKER, instruction, paired, read_rule
from densesegmllm.training.dino import Mixture
from tools.data.prepare_sft import Writer, qa_turn, remap, stuff
from densesegmllm.data.shards import ShardedRows


def test_qa_uses_independent_first_turn():
    turns = [{"from": "human", "value": "What is this?\n<image>"},
             {"from": "gpt", "value": "A boat."},
             {"from": "human", "value": "Describe it."}]
    assert qa_turn({"conversations": turns}) == ("What is this?", "A boat.")
    turns[1]["value"] = MARKER
    assert qa_turn({"conversations": turns}) is None


def test_multiclass_alignment():
    names = {0: "zebra", 1: "cat"}
    classes, y = remap(np.array([[0, 1, 255]], dtype=np.uint8), names)
    assert classes == ["other", "cat", "zebra"]
    assert y.tolist() == [[2, 1, 255]]
    x = np.repeat(np.arange(12, dtype=np.uint8), np.arange(1, 13))
    names = {i: f"c{i:02d}" for i in range(12)}
    classes, reduced = remap(x, names)
    assert len(classes) == 10 and set(reduced) == set(range(10))
    assert (reduced[x < 3] == 0).all()
    with pytest.raises(ValueError):
        instruction("List.", classes, list(range(10))[::-1], "discover")


def test_rule_explanation_and_echo():
    prompt, answer = instruction("Which?", ["other", "object"], [7, 1], "explain",
                                 explanation="The spoon is used for soup.")
    assert "spoon" not in prompt
    assert answer == "other = 7\nobject = 1\nThe spoon is used for soup.\n<SEG>"
    row = dict(query="Segment.", classes=["other", "object"], symbols=[1, 2],
               mode="given", reverse=False)
    row["prompt"], row["answer"] = instruction(**row)
    assert read_rule(row, echo=True)[2] == "other = 1\nobject = 2\n"
    assert read_rule(row)[2] == ""


def test_sft_mix_with_odd_qa_shard_and_counterfactual_tables(tmp_path):
    pic = io.BytesIO()
    Image.new("RGB", (64, 64)).save(pic, format="PNG")
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        z.writestr("x.png", pic.getvalue())
    mask = np.ones((64, 64), dtype=np.uint8)
    mask[:32] = 2
    Image.fromarray(mask).save(tmp_path / "mask.png")
    with Writer(tmp_path / "qa", qa=True) as w:
        w.write("../x.zip::x.png", "Which?", "Boat.")
    with Writer(tmp_path / "discover") as w:
        w.pair("../x.zip::x.png", "../mask.png", "List.", ["other", "boat", "sea"],
               [0, 1, 2], "discover")
    q = dict(task="qa", manifest=tmp_path / "qa/index.json", count=2)
    seg = dict(task="seg", mapping="rules", manifest=tmp_path / "discover/index.json", count=2)
    mix = Mixture([q, seg], 64, 17)
    samples = [mix[i] for i in range(4)]
    assert all((a[1] is None) == (b[1] is None) for a, b in zip(samples[::2], samples[1::2]))
    a, b = [s for s in samples if s[1] is not None]
    assert torch.equal(a[1], b[1]) and a[3] == b[3][::-1]
    assert "boat" not in a[2] and "boat" in a[4] and MARKER not in a[4]
    rows = mix.sources[1][1].rows
    assert paired([rows[0], rows[1]])
    assert [s[4] for s in samples if s[1] is None] == ["Boat.", "Boat."]
    with pytest.raises(ValueError, match="Wrong task"):
        Mixture([dict(q, task="seg")], 64, 17)


def test_stuff_keeps_holdout_apart_and_preserves_void(tmp_path):
    root = tmp_path / "sft"
    pairs = tmp_path / "extended/panoptic/train2017_pairs.jsonl"
    pairs.parent.mkdir(parents=True)
    root.mkdir()
    (tmp_path / "raw").mkdir()
    names = [f"class{i}" for i in range(182)]
    names[16] = "cat"
    (root / "labels.txt").write_text("".join(f"{i}: {n}\n" for i, n in enumerate(names, 1)))
    pairs.write_text("".join(json.dumps(dict(image_id=i, image=f"pics/{i}.jpg")) + "\n"
                             for i in range(4)))
    with zipfile.ZipFile(tmp_path / "raw/stuffthingmaps_trainval2017.zip", "w") as z:
        for i in (0, 1, 3):
            b = io.BytesIO()
            pixels = [[0, 16, 255]] if i < 3 else [[0, 0, 255]]
            Image.fromarray(np.array(pixels, dtype=np.uint8)).save(b, format="PNG")
            z.writestr(f"train2017/{i:012d}.png", b.getvalue())
    stuff(tmp_path, root, blocked={1, 2}, dev={1}, workers=2)
    for split, key in (("", 0), ("dev_", 1)):
        for mode in ("echo", "discover"):
            folder = root / (split + mode)
            rows = ShardedRows(folder / "index.json")
            assert len(rows) == 2 and paired([rows[0], rows[1]])
            assert rows[0]["image"].endswith(f"pics/{key}.jpg")
            assert rows[0]["classes"] == ["other", "cat", "class0"]
            with Image.open(folder / rows[0]["mask"]) as mask:
                assert np.asarray(mask).tolist() == [[2, 1, 255]]


def test_sft_sampling_budgets():
    folder = Path(__file__).resolve().parents[2] / "configs/train"
    for recipe in ["sft_check", "sft_mixed"]:
        config = tomllib.loads((folder / (recipe + ".toml")).read_text(encoding="utf-8"))
        train = config["train"]
        batch = train.get("global_batch", train.get("accum"))
        assert batch * train["steps"] == sum(s["count"] for s in config["source"])
        assert all(s["count"] % 2 == 0 and "/dev_" not in s["manifest"] for s in config["source"])
