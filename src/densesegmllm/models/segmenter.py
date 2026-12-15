import torch
from torch import nn

from .geometry.spatial import SpatialFusion, pool_grid


class Segmenter(nn.Module):
    """Only trainable layers are registered here, keeping checkpoints small."""
    def __init__(self, towers, variant, width):
        super().__init__()
        config = towers.qwen.config
        d = config.vision_config.hidden_size
        if towers.dino is not None:
            d += towers.dino.config.hidden_size
        language = config.text_config.hidden_size
        self.fuse = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width), nn.GELU())
        self.inject = nn.Linear(width, language)
        self.scale = nn.Parameter(torch.tensor(0.02))
        self.text_norm = nn.LayerNorm(language)
        self.read = nn.MultiheadAttention(width, 4, kdim=language, vdim=language, batch_first=True)
        self.spatial = (SpatialFusion(towers.grid_size, width, variant == "B4")
                        if towers.geometry else None)
        self.project = nn.Sequential(nn.Linear(width, language), nn.LayerNorm(language))

    def forward(self, towers, visual, ids):
        pre, merged, stats = visual
        fine = self.fuse(pre)
        residual = self.scale * self.inject(pool_grid(fine))[0]
        text, valid = towers.language(ids, merged + residual)
        text = self.text_norm(text)
        fine = fine + self.read(fine, text, text, key_padding_mask=~valid, need_weights=False)[0]
        if self.spatial is not None:
            fine = self.spatial(fine, stats)
        return self.project(fine)
