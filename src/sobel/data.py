"""
data.py -- the target picture, the seed, the damage and the sample pool, all
as in the paper.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_target(image_path, size, padding):
    """The picture as (4, size + 2 * padding, size + 2 * padding): red, green
    and blue premultiplied by alpha, then alpha. The image needs
    transparency, which is what tells the organism from the empty space."""
    image = Image.open(image_path).convert("RGBA")
    image.thumbnail((size, size), Image.LANCZOS)  # keeps the aspect ratio
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
    pixels = pixels.permute(2, 0, 1)              # (4, height, width)
    pixels[:3] *= pixels[3:]                      # premultiply
    return F.pad(pixels, (padding,) * 4)


def make_seed(batch, channels, height, width, device, sparsity):
    """Empty grids with one living cell in the middle: alpha and every hidden
    channel are 1, the colours are 0. The sparsity channel, if there is one,
    is 0, so that the seed talks (98% of its messages arrive)."""
    state = torch.zeros(batch, channels, height, width, device=device)
    state[:, 3:, height // 2, width // 2] = 1.0
    if sparsity:
        state[:, -1] = 0.0
    return state


def damage(state):
    """Wipe one random disc out of every sample. All channels become 0, so
    a wiped cell sends zeros (see model.py). Position and
    radius are drawn in coordinates that run from -1 to 1 over the grid."""
    batch, _, height, width = state.shape
    device = state.device
    y = torch.linspace(-1, 1, height, device=device)[None, :, None]
    x = torch.linspace(-1, 1, width, device=device)[None, None, :]
    centre_x, centre_y = torch.rand(2, batch, 1, 1, device=device) - 0.5
    radius = 0.1 + 0.3 * torch.rand(batch, 1, 1, device=device)
    inside = ((x - centre_x) ** 2 + (y - centre_y) ** 2) < radius ** 2
    return state * (~inside[:, None]).float()


def picture_loss(state, target):
    """Squared error of red, green, blue and alpha: one number per sample."""
    return ((state[:, :4] - target) ** 2).mean(dim=(1, 2, 3))


def to_rgb(state):
    """What the cells look like on a white background, for figures."""
    rgb, alpha = state[:, :3], state[:, 3:4].clamp(0, 1)
    return (1.0 - alpha + rgb).clamp(0, 1)
