from types import SimpleNamespace
import json
import tomllib
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_model

from densesegmllm.data.segmentation import SegmentationData
from densesegmllm.models.backbones.qwen import FrozenTowers
from densesegmllm.models.dino import DinoSegmenter, MARKER, response_ids
from densesegmllm.training.dino import Mixture, initialize, supervised_batch, supervised_step


def fixture(variant="DINO-B", injection="premerge", rank=0, checkpoint=False):
    torch.manual_seed(12)
    args = SimpleNamespace(variant=variant, size=64, smoke=True, smoke_vocab=256,
                           attention="sdpa", gradient_checkpointing=checkpoint, injection=injection)
    t = FrozenTowers(args, "cpu", torch.float32)
    m = DinoSegmenter(t, variant, 32, rank, injection)
    return t, m, SegmentationData(None, 64, "random", 5)[0]


@pytest.mark.parametrize("variant,layers,inject", [
    ("DINO-Base", (24,), "input"),
    ("DINO-S", (8, 16, 24), "early"),
    ("DINO-B", (4, 8, 12, 16, 20, 24), "full"),
    ("DINO-B", (4, 8, 12, 16, 20, 24), "premerge"),
])
def test_dino_gradients(variant, layers, inject):
    t, m, sample = fixture(variant, inject, rank=4, checkpoint=True)
    assert m.read_layers == layers and t.moge is None
    loss, stats = supervised_step(m, t, (*sample, ""), 8, 1.)
    loss.backward()
    assert stats[-1] == 1 and torch.isfinite(loss)
    assert all(p.grad is None for p in t.qwen.parameters())
    assert all(p.grad is None for p in t.dino.parameters())
    if inject == "premerge":
        assert all(not p.requires_grad and p.grad is None for p in t.deferred_merger.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.scales.grad.abs().min() > 0
    assert m.lora[0].up.weight.grad.norm() > 0
    assert all(block.context_kv.weight.grad.norm() > 0 for block in m.blocks)


@torch.no_grad()
def test_shared_grid_and_original_merger():
    # Identical frozen weights in both fixtures. The original HF merger processes
    # the native patch order in the reference pass.
    ref, _, _ = fixture(injection="early")
    t, m, (rgb, *_) = fixture()
    expected = ref.extract(rgb)[1]
    inputs = []
    t.deferred_merger.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    visual = t.extract(rgb)
    assert visual[1] is None and not inputs
    pre = visual[0]
    q, d = pre.split(m.q_dim, dim=-1)
    fine, merged, residuals = m.align(t, visual)
    assert not residuals and not m.inject_layers and len(inputs) == 1
    fused = q + m.scales * m.d_align(d)
    torch.testing.assert_close(fine, m.q_align(fused) + m.position)
    torch.testing.assert_close(inputs[0].reshape(2, 2, 2, 2, -1).transpose(1, 2).reshape_as(q), fused)
    assert fine.shape == (1, 16, 32) and merged.shape == (4, 64)
    m.scales.zero_()
    q_only, original, _ = m.align(t, visual)
    torch.testing.assert_close(original, expected)
    assert not torch.allclose(fine, q_only) and not torch.allclose(merged, original)


def test_resize_transfer_changes_only_the_grid(tmp_path):
    # DINO V1 weights do not depend on the grid side; the position table is
    # rebuilt at runtime. --resize-init must be explicit for a size change.
    t, source, _ = fixture()
    folder = tmp_path / "step-000001"
    folder.mkdir()
    save_model(source, str(folder / "model.safetensors"))
    config = dict(variant="DINO-B", width=32, size=64, injection="premerge",
                  smoke=True, smoke_vocab=256, weights="weights", seed=12, lora_rank=0)
    (folder / "run.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    target_args = SimpleNamespace(**dict(config, size=128), resize_init=False)
    t2 = FrozenTowers(SimpleNamespace(variant="DINO-B", size=128, smoke=True, smoke_vocab=256,
                                      attention="sdpa", injection="premerge",
                                      gradient_checkpointing=False), "cpu", torch.float32)
    target = DinoSegmenter(t2, "DINO-B", 32, 0, "premerge")
    with pytest.raises(ValueError, match="resize-init"):
        initialize(target, folder, target_args)
    target_args.resize_init = True
    initialize(target, folder, target_args)
    assert t2.grid_size == 8 and target.position.shape == (1, 64, 32)
    assert torch.equal(target.q_align[1].weight, source.q_align[1].weight)
    assert torch.equal(target.scales, source.scales)


def test_qa_does_not_run_expert():
    t, m, sample = fixture(rank=2)
    loss, stats = supervised_step(m, t, (sample[0], None, "Color?", [], "Red."), 8, 1.)
    loss.backward()
    assert stats.sum() == 0 and loss > 0
    assert m.blocks[0].q.weight.grad is None
    assert m.d_align[-1].weight.grad.norm() > 0
    assert m.scales.grad.abs().min() > 0
    assert m.lora[-1].up.weight.grad.norm() > 0


def test_multibatch_matches_independent_variable_length_examples():
    towers, model, (x, labels, prompt, codes) = fixture(rank=2)
    multi = torch.cat((labels[:, :1], labels[:, 1:] * .25, labels[:, 1:] * .75), dim=1)
    samples = [
        (x, labels, prompt, codes, ""),
        (1 - x, None, "What is the shape of the object?", [], "A red rectangle."),
        (x.flip(2), multi, "Segment left and right parts.", [8, 5, 1], "other=8\nleft=5\nright=1\n"),
    ]
    results = [supervised_step(model, towers, s, 8, 1.) for s in samples]
    expected = torch.stack([r[0] for r in results]).mean()
    expected.backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    loss, stats = supervised_batch(model, towers, samples, 8, 1.)
    loss.backward()
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stats, sum(r[1] for r in results))
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, grads[name], atol=1e-5, rtol=1e-4, msg=name)


@torch.no_grad()
def test_cache_matches_full_forward_and_marker_gates_readout(monkeypatch):
    t, m, (rgb, _, prompt, symbols) = fixture()
    visual = t.extract(rgb)
    ids, _ = t.encode(prompt, symbols)
    _, merged, residuals = m.align(t, visual)
    prefix, first, cache = m._language(t, ids, merged, residuals, generate=True)
    more = torch.cat((ids, ids.new_tensor([[42]])), 1)
    last, next_states, _ = m._language(t, more, merged, residuals, cache=cache, generate=True)
    whole, whole_states, _ = m._language(t, more, merged, residuals)
    torch.testing.assert_close(last, whole[:, -1:], atol=2e-5, rtol=2e-4)
    for a, b, c in zip(first, next_states, whole_states):
        torch.testing.assert_close(torch.cat((a, b), 1), c, atol=2e-5, rtol=2e-4)

    # Force deterministic language logits only. The expert and its LM head remain real.
    marker = response_ids(t, MARKER)
    seq = iter([5, *marker])
    original = m._language
    def fake_text(*args, **kwargs):
        h, states, cache = original(*args, **kwargs)
        token = next(seq, 5)
        h[:, -1] = t.qwen.lm_head.weight[token]
        return h, states, cache

    monkeypatch.setattr(m, "_language", fake_text)
    calls = []
    m.blocks[0].register_forward_pre_hook(lambda _, args: calls.append(args[1].size(1)))
    assert m.generate(t, visual, ids) == ([], None)
    assert not calls
    tokens, raw = m.generate(t, visual, ids, max_tokens=len(marker))
    assert tokens == marker and raw.shape == (1, 16)
    assert calls == [ids.size(1) + len(marker)]


@pytest.mark.parametrize("stage", ["u1", "u2", "u3"])
def test_recipe_budget(stage):
    path = Path(__file__).resolve().parents[2] / f"configs/train/dino_{stage}.toml"
    recipe = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg = recipe["train"]
    assert cfg["steps"] * cfg["accum"] == sum(s["count"] for s in recipe["source"])


def test_mixture_includes_qa_and_auto_list_without_input_leak():
    mix = Mixture([dict(count=1, task=t) for t in ("qa", "seg", "list")], 64, 10, smoke=True)
    examples = [mix[i] for i in range(3)]
    assert sum(y is None for _, y, *_ in examples) == 1
    auto = next(row for row in examples if "List" in row[2])
    assert "target" not in auto[2] and "target = 1" in auto[4]
