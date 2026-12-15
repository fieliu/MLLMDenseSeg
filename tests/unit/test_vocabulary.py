import torch
from torch.nn import functional as F

from densesegmllm.models.heads.vocabulary import dense_loss, full_vocab_predict


def test_chunked_matches_whole_vocabulary_and_gradient():
    torch.manual_seed(17)
    x = torch.randn(2, 5, 7, requires_grad=True)
    w = torch.randn(13, 7)
    ids = torch.tensor([[2, 8, 3], [9, 4, 6]])
    y = torch.rand(2, 5, 3).softmax(-1)
    y[:, -1] = 0
    y[:, 0] *= .5
    loss, pred = dense_loss(x, w, ids, y, 3)
    logits = F.linear(x, w)
    full = torch.zeros_like(logits).scatter(-1, ids[:, None].expand_as(y), y)
    ce = -(full * logits.log_softmax(-1)).sum() / full.sum()
    p = logits.softmax(-1).gather(-1, ids[:, None].expand_as(y))[..., 1:]
    gt = y[..., 1:]
    dice = 1 - (2 * (p * gt).sum(1) + 1e-6) / (
        (p * y.sum(-1, keepdim=True) + gt).sum(1) + 1e-6)
    ref = ce + dice.mean()
    torch.testing.assert_close(pred, logits.argmax(-1))
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.autograd.grad(ref, x)[0])


def test_invalid_token_can_win():
    x = torch.tensor([[[0., 1., 9.]]])
    w = torch.eye(3)
    _, pred = dense_loss(x, w, torch.tensor([[0, 1]]), torch.tensor([[[0., 1.]]]), 1)
    assert pred.item() == full_vocab_predict(x, w, 1).item() == 2
