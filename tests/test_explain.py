"""The occlusion map lights up the part of the photo a model's answer depends on."""

import numpy as np
import torch
from PIL import Image
from torch import nn

from geowarlock.explain import occlusion_map


class _TextureModel(nn.Module):
    """Class 0 gets more likely the more texture (pixel spread) a crop has."""

    def forward(self, x):
        texture = x.flatten(1).std(dim=1, keepdim=True)
        return torch.cat([8 * texture, torch.full_like(texture, 4.0)], dim=1)


def test_texture_region_lights_up():
    pixels = np.full((256, 448, 3), 128, dtype=np.uint8)
    checker = (np.indices((96, 160)).sum(axis=0) // 4 % 2 * 255).astype(np.uint8)
    pixels[:96, :160] = checker[..., None]  # texture only in the top-left corner
    heat = occlusion_map(_TextureModel(), Image.fromarray(pixels), 0, "cpu")
    grid = np.array(heat["grid"])
    assert grid.shape == (heat["rows"], heat["cols"]) == (5, 8)
    assert heat["drop"] > 0
    top_left = grid[:2, :3].mean()
    bottom_right = grid[-2:, -3:].mean()
    assert top_left > 0.5 > bottom_right
