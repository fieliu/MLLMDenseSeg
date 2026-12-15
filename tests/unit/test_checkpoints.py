import json

from densesegmllm.training.checkpoints import commit_checkpoint


def test_best_and_latest_are_retained(tmp_path):
    other = tmp_path / "step-000000"
    other.mkdir()
    (other / "model.safetensors").write_bytes(b"untouched")
    for step, score in enumerate([.5, .1, .2, .3, .8, .7], 1):
        folder = tmp_path / f"step-{step:06d}"
        folder.mkdir()
        for filename in ("model.safetensors", "optimizer.bin", "random_states_0.pkl"):
            (folder / filename).write_bytes(b"checkpoint")
        commit_checkpoint(folder, {}, step, {"score": score}, 3)
        index = json.loads((tmp_path / "checkpoints.json").read_text())
        assert index["latest"] == folder.name
        assert len(index["steps"]) <= 3
        assert index["best"]["step"] == (1 if step < 5 else 5)
        if step == 4:
            assert index["steps"] == [1, 3, 4]
    assert index["steps"] == [4, 5, 6]
    assert not (tmp_path / "step-000001").exists()
    assert (other / "model.safetensors").read_bytes() == b"untouched"
