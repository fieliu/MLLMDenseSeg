"""Exact full-vocabulary normalization without a [batch, grid, vocab] allocation."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _chunk(x, weight, codes, targets):
    # All vocabulary rows compete. Gather only AFTER normalization for the sparse
    # soft targets and Dice. Keep the reduction in fp32 even under autocast.
    logits = F.linear(x.to(weight.dtype), weight).float()
    log_probs = logits.gather(1, codes) - logits.logsumexp(-1, keepdim=True)
    return -(targets * log_probs).sum(), log_probs.exp(), logits.detach().argmax(-1)


def dense_loss(features, weight, codes, targets, chunk_size):
    """codes [B,K] are labels, targets [B,N,K] are valid pixel fractions.

    Invalid/padded pixels contribute zero mass. Class 0 is background.
    """
    b, n, _ = features.shape
    x = features.flatten(0, 1)
    ids = codes[:, None].expand(-1, n, -1).flatten(0, 1)
    labels = targets.flatten(0, 1).float()
    losses, probs, predictions = [], [], []
    for start in range(0, len(x), chunk_size):
        sl = slice(start, start + chunk_size)
        args = (x[sl], weight, ids[sl], labels[sl])
        if torch.is_grad_enabled() and x.requires_grad:
            result = checkpoint(_chunk, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            result = _chunk(*args)
        loss, prob, pred = result
        losses.append(loss)
        probs.append(prob)
        predictions.append(pred)

    p = torch.cat(probs).reshape_as(targets)[..., 1:]
    gt = targets[..., 1:]
    mass = targets.sum(-1, keepdim=True)
    ce = torch.stack(losses).sum() / mass.sum().clamp_min(1e-8)
    intersection = (p * gt).sum(1)
    denom = (p * mass + gt).sum(1)
    present = gt.sum(1) > 0
    dice = 1 - (2 * intersection + 1e-6) / (denom + 1e-6)
    dice = (dice * present).sum() / present.sum().clamp_min(1)
    raw = torch.cat(predictions).view(b, n)
    return ce + dice, raw


@torch.no_grad()
def full_vocab_predict(features, weight, chunk_size):
    """No labels, codebook or allowed-token list at inference."""
    chunks = features.flatten(0, 1).split(chunk_size)
    return torch.cat([F.linear(x.to(weight.dtype), weight).argmax(-1) for x in chunks]).view(
        features.shape[:2])
