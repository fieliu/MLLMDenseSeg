import pytest
import torch

from densesegmllm.models.backbones.qwen import LinearPatchProjection


@pytest.mark.parametrize("bias", [True, False])
def test_projection_reuses_frozen_conv3d(bias):
    layer = torch.nn.Conv3d(3, 16, (2, 4, 4), stride=(2, 4, 4), bias=bias).double()
    layer.requires_grad_(False)
    fast = LinearPatchProjection(layer)
    assert fast.weight is layer.weight and fast.bias is layer.bias
    x = torch.randn(7, 3, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    a, b = layer(x), fast(x)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(torch.autograd.grad(a.sum(), x)[0], torch.autograd.grad(b.sum(), x)[0])
    with pytest.raises(ValueError):
        fast(x.repeat(1, 1, 2, 1, 1))


def test_reject_incompatible_patch_geometry():
    with pytest.raises(ValueError):
        LinearPatchProjection(torch.nn.Conv3d(3, 16, 2, padding=1))
