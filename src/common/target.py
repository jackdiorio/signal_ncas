"""
target.py -- the picture to grow, and the state it is grown from.
"""

import torch
import torch.nn.functional as F
from matplotlib.image import imread  # reads the target picture


# ----------------------------------------------------------------------
# Target and starting state
# ----------------------------------------------------------------------

def make_smiley(graph):
    """The binary smiley as (nodes, 1): 1 = face, 0 = background. It is
    centred on the cell (grid // 2, grid // 2), like the seed points."""
    grid = graph.grid
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid),
                          indexing="ij")
    c = grid // 2
    radius = torch.sqrt((y - c) ** 2 + (x - c) ** 2)
    left_eye = (y - (c - 3)) ** 2 + (x - (c - 4)) ** 2 < 3.5
    right_eye = (y - (c - 3)) ** 2 + (x - (c + 4)) ** 2 < 3.5
    mouth = (radius > 5) & (radius < 7.5) & (y > c + 1)
    face = (radius < 11) & ~left_eye & ~right_eye & ~mouth
    return face.float().flatten()[:, None].to(graph.device)


def make_rgb_target(graph, image, background):
    """A colour picture as (nodes, 3), with red, green and blue in 0..1.

      image       numpy array (height, width, 3) for RGB or (height, width,
                  4) for RGBA, as `imread` gives for a png or a jpg.
                  Integers are read as 0..255, floats as 0..1.
      background  the (red, green, blue) colour that shows through
                  transparent pixels. It is also the target of those cells.

    The picture is first flattened onto the background and then resized to
    grid x grid, so the colour behind a transparent pixel never leaks into
    the edge of the shape."""
    picture = torch.as_tensor(image)
    if picture.ndim != 3 or picture.shape[-1] not in (3, 4):
        raise ValueError("image must have shape (height, width, 3 or 4), "
                         f"but has shape {tuple(picture.shape)}")
    colour = picture.float()
    if picture.dtype == torch.uint8:
        colour = colour / 255
    if colour.shape[-1] == 4:  # where alpha is 0 the background shows
        alpha = colour[..., 3:]
        colour = (alpha * colour[..., :3]
                  + (1 - alpha) * torch.tensor(background))
    colour = colour[..., :3]

    # F.interpolate wants (batch, channels, height, width).
    colour = F.interpolate(colour.permute(2, 0, 1)[None],
                           size=(graph.grid, graph.grid), mode="bilinear",
                           antialias=True, align_corners=False)
    colour = colour[0].permute(1, 2, 0).clamp(0, 1)
    return colour.reshape(graph.num_nodes, 3).to(graph.device)


def load_target(graph, name, image_path, background):
    """The target: "smiley" (nodes, 1) or "image" (nodes, 3), read from
    `image_path`."""
    if name == "smiley":
        return make_smiley(graph)
    if name == "image":
        return make_rgb_target(graph, imread(image_path), background)
    raise ValueError(f"target name must be 'smiley' or 'image', not {name!r}")


def make_seed(graph, channels, signal, points, batch):
    """The starting state, shape (batch, nodes, channels): every cell is
    zero except the seed points, and every cell has the signal `signal` (so
    edges start with that survival probability).

      points  a list of ((row offset, column offset), (red, green, blue)).
              The offsets are counted from the middle cell. A seed cell has
              its colour in the first three channels and 1 in its other
              channels. The colours let the cells tell the points apart.

    Keep `signal` a little below 1: at exactly 1 the sigmoid is flat, so
    the signal could not learn to drop."""
    middle = graph.grid // 2
    state = torch.zeros(batch, graph.num_nodes, channels,
                        device=graph.device)

    for (row_offset, col_offset), colour in points:
        cell = graph.index[(middle + row_offset, middle + col_offset)]
        state[:, cell, :-1] = 1.0
        state[:, cell, :3] = torch.tensor(colour, device=graph.device)

    state[:, :, -1] = signal
    return state
