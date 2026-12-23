"""
damage.py -- ways of hurting a grown picture.
"""

import torch

from common.graph import wrap


# ----------------------------------------------------------------------
# Damage and regeneration
# ----------------------------------------------------------------------

def damage(graph, state, min_radius, max_radius, centre=None):
    """Wipe a disc out of every sample: all channels of the cells in it are
    set to 0, except the signal, which is set to 1 so that a wiped cell is
    silent. Nothing is done to make it speak again: whatever the model does
    about it, it has to have learned.

    The radius of each disc is random between min_radius and max_radius
    (in cells), and so is its centre, unless `centre` = (i, j) is given.
    Distances wrap around the torus. Returns a damaged copy."""
    batch, grid = state.shape[0], graph.grid
    cells = torch.arange(graph.num_nodes, device=state.device)
    row, col = cells // grid, cells % grid
    if centre is None:
        centre_row = torch.randint(grid, (batch, 1), device=state.device)
        centre_col = torch.randint(grid, (batch, 1), device=state.device)
    else:
        centre_row = torch.full((batch, 1), centre[0], device=state.device)
        centre_col = torch.full((batch, 1), centre[1], device=state.device)
    radius = min_radius + (max_radius - min_radius) * torch.rand(
        batch, 1, device=state.device)
    distance_squared = (wrap(row[None] - centre_row, grid) ** 2
                        + wrap(col[None] - centre_col, grid) ** 2)  # (B, N)
    wiped = (distance_squared <= radius ** 2).float()
    hurt = state * (1 - wiped)[..., None]
    hurt[..., -1] = hurt[..., -1] + wiped  # 0 + 1 in wiped cells: silent
    return hurt
