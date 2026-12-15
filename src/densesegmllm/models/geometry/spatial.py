"""Coarse reference selection and fine local boundary updates."""
import torch
from torch import nn
import torch.nn.functional as F


def pool_grid(x):
    b, n, d = x.shape
    s = int(n ** 0.5)
    return x.reshape(b, s // 2, 2, s // 2, 2, d).mean((2, 4)).flatten(1, 2)


def point_stats(points, valid, grid):
    # Normalize each image by its valid median depth before pooling.
    valid = valid.bool() & torch.isfinite(points).all(-1) & (points[..., 2] > 0)
    clean = points.masked_fill(~valid[..., None], 0).float()
    depth = clean[..., 2].masked_fill(~valid, float("nan"))
    scale = depth.flatten(1).nanmedian(1).values.nan_to_num(nan=1).clamp_min(1e-6)
    clean = clean / scale[:, None, None, None]

    def avg(t):
        return F.adaptive_avg_pool2d(t.permute(0, 3, 1, 2), grid).flatten(2).transpose(1, 2)

    fraction = avg(valid[..., None].float())
    xyz = avg(clean) / fraction.clamp_min(1e-6)
    var = avg(clean[..., 2:].square()) / fraction.clamp_min(1e-6) - xyz[..., 2:].square()
    return torch.cat((xyz, fraction, var.clamp_min(0).sqrt()), -1)


def neighborhood(grid):
    v = torch.arange(grid, dtype=torch.float32)
    xy = torch.stack(torch.meshgrid(v, v, indexing="xy"), -1).view(-1, 2)
    # Exact grid distance. Stable tie breaking gives reproducible neighbors.
    near = (xy[:, None] - xy).square().sum(-1).argsort(stable=True)[:, 1:17]
    return xy / grid, near


class SpatialFusion(nn.Module):
    def __init__(self, grid, width, restricted):
        super().__init__()
        xy, near = neighborhood(grid)
        self.register_buffer("xy", xy[None], persistent=False)
        self.register_buffer("near", near, persistent=False)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.relation = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, width))
        self.local = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width + 2, 1) if restricted else None

    def forward(self, f, stats):
        xyz, fraction = stats[..., :3], stats[..., 3:4]
        coarse = pool_grid(f)
        center = pool_grid(xyz * fraction) / pool_grid(fraction).clamp_min(1e-6)
        pos = torch.cat((pool_grid(self.xy).expand(len(f), -1, -1), center), -1)
        delta = pos[:, None] - pos[:, :, None]
        ok = pool_grid(fraction) > 0
        pair = ok[:, None] & ok[:, :, None]
        dxyz = delta[..., 2:] * pair
        rel = torch.cat((delta[..., :2], dxyz, dxyz.norm(dim=-1, keepdim=True), pair.float()), -1)
        scores = self.query(coarse) @ self.key(coarse).transpose(1, 2) / f.shape[-1] ** 0.5
        # Extra zero logit is the null reference, with a zero message.
        a = F.pad(scores.float(), (0, 1)).softmax(-1)[..., :-1]
        context = (a[..., None] * self.relation(rel)).sum(2)
        if self.gate is None:  # B2 can also pass reference appearance.
            context = context + a @ coarse
        s = int(f.size(1) ** 0.5)
        context = context.view(len(f), s // 2, s // 2, -1)
        context = context.repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1, 2)

        neighbor = f[:, self.near]
        sim = F.cosine_similarity(f.float()[:, :, None], neighbor.float(), dim=-1)
        dist = (xyz[:, self.near] - xyz[:, :, None]).norm(dim=-1)
        good = (fraction[:, self.near, 0] > 0) & (fraction > 0)
        weights = (sim / 0.1 - dist * good).softmax(-1)
        update = self.local((weights[..., None] * (neighbor - f[:, :, None])).sum(2))
        if self.gate is not None:
            update = update * self.gate(torch.cat((f, stats[..., 3:]), -1)).sigmoid()
        return f + context + update
