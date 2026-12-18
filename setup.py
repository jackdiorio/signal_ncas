"""
setup.py -- the signal NCA and the functions around it. No parameter values
are set here: the sandbox script passes in every setting.

Every cell has a state of `channels` numbers:
    first 1 or 3   the picture (grey / smiley, or red, green, blue), graded
                   against the target
    last           the signal in [0, 1]: the probability that the cell's
                   outgoing messages survive
    the rest       free memory for the cells

One time step of the model
  1. Every message (sender -> receiver) rolls its own die and is removed
     with probability 1 - (the sender's signal).
  2. Every cell is picked to update with probability update_prob.
  3. Every updating cell feeds M its own state, concatenated with a
     Laplacian: the average state of the senders whose messages survived,
     minus the cell's own state (both without the signal channel). The
     Laplacian is zero if no message arrived. A cell cannot tell which way
     a neighbour lies, so orientation comes from the seed: three points of
     different colours that do not lie on a line. M returns a change that
     is added to the cell's state. The signal is changed in logit space,
     so that it stays in [0, 1].
  4. Only the updating cells take the new state. The others keep theirs,
     signal included, so their outgoing edges keep their old probability.

Contents
    Graph, make_lattice ... a networkx graph as tensors
    load_target, make_seed  the target picture and the starting state
    SignalNCA ............. the model
    picture_loss, validate  how a model is judged
    damage, validate_regeneration  wiping out part of a picture, and
                           how well the model heals it
    plot_history, plot_snapshots, plot_regeneration  figures
"""

import matplotlib
matplotlib.use("Agg")  # no window, figures are only saved
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.image import imread


# ----------------------------------------------------------------------
# The graph (a networkx graph, turned into tensors)
# ----------------------------------------------------------------------

def make_lattice(grid):
    """A torus: each node is linked to its 8 neighbours (wrapping around)."""
    graph = nx.Graph()
    for i in range(grid):
        for j in range(grid):
            for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):  # each edge once
                graph.add_edge((i, j), ((i + di) % grid, (j + dj) % grid))
    return graph


def wrap(distance, grid):
    """Shortest signed distance on a circle of `grid` positions."""
    return (distance + grid // 2) % grid - grid // 2


class Graph:
    """Any networkx graph with (i, j) nodes (row i, column j), as tensors.
    Every edge becomes two messages, one each way.

      src, dst  per message: index of the sending / receiving node
    """

    def __init__(self, nx_graph, grid, device):
        self.grid = grid
        self.device = device
        self.nodes = sorted(nx_graph.nodes)  # row-major, so reshape works
        self.index = {node: k for k, node in enumerate(self.nodes)}
        src, dst = [], []
        for u, v in nx_graph.edges:
            for sender, receiver in ((u, v), (v, u)):
                src.append(self.index[sender])
                dst.append(self.index[receiver])
        self.src = torch.tensor(src, device=device)
        self.dst = torch.tensor(dst, device=device)
        self.num_nodes = len(self.nodes)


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


# ----------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------

class SignalNCA(nn.Module):
    """M: (own state, Laplacian of the surviving messages) -> change
    in state. M never sees the signals of the edges, only the states that
    arrive.

    Arguments
      channels     numbers per cell (picture first, signal last)
      hidden       neurons in each of M's two hidden layers
      update_prob  chance that a cell updates at a given step
    """

    def __init__(self, channels, hidden, update_prob):
        super().__init__()
        self.update_prob = update_prob
        # Input: own state (channels) + Laplacian (channels - 1).
        self.M = nn.Sequential(
            nn.Linear(2 * channels - 1, hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, channels),
        )
        # Start by doing nothing: with a zero last layer a fresh model
        # leaves every state, and so every edge, unchanged.
        nn.init.zeros_(self.M[4].weight)
        nn.init.zeros_(self.M[4].bias)

    def perceive(self, graph, state, keep):
        """Each cell's own state, then the Laplacian: the average state
        (without the signal channel) of the neighbours whose messages
        survived, minus the cell's own state (also without its signal). A
        cell that receives nothing gets zeros, not minus its own state."""
        batch, nodes, channels = state.shape

        # What each sender says, zeroed if its message was removed
        sent = state[:, graph.src, :-1] * keep[..., None]     # (B, M, C-1)

        # Add up the messages arriving at each cell, and count them
        total = torch.zeros(batch, nodes, channels - 1, device=graph.device)
        total = total.index_add(1, graph.dst, sent)
        count = torch.zeros(batch, nodes, device=graph.device)
        count = count.index_add(1, graph.dst, keep)

        average = total / count.clamp(min=1)[..., None]

        # Laplacian: how the neighbours differ from this cell
        has_messages = (count > 0)[..., None]
        difference = (average - state[..., :-1]) * has_messages

        return torch.cat([state, difference], dim=-1)

    def step(self, graph, state):
        """One time step. Returns (state, used, possible), where used /
        possible are the delivered messages / the messages that would have
        been delivered with every edge alive, both counted for updating
        receivers only."""
        # 1. one die per message: it survives with its sender's signal.
        prob = state[:, graph.src, -1]                             # (B, M)
        hard = (torch.rand_like(prob) < prob).float()
        keep = hard + (prob - prob.detach())  # forward: 0/1, backward: d/dp

        # 2. which cells update.
        updating = (torch.rand_like(state[..., :1]) < self.update_prob
                    ).float()                                      # (B, N, 1)

        # 3. M gives a change. It is added to the state, except for the
        #    signal: that is added in logit space and sigmoided back, so it
        #    stays a probability (a change of 0 leaves it as it was).
        delta = self.M(self.perceive(graph, state, keep))
        signal_logit = torch.logit(state[..., -1:], eps=1e-6)
        new_state = torch.cat([
            state[..., :-1] + delta[..., :-1],
            torch.sigmoid(signal_logit + delta[..., -1:]),
        ], dim=-1)

        # 4. only updating cells take it.
        state = updating * new_state + (1 - updating) * state

        receiver_updates = updating[:, graph.dst, 0]               # (B, M)
        used = (receiver_updates * keep).sum(dim=1)
        return state, used, receiver_updates.sum(dim=1)

    def rollout(self, graph, state, steps, on_step=None):
        """Run `steps` steps. Returns (state, used, possible), summed over
        the rollout. on_step(state), if given, is called after every step."""
        used = possible = 0
        for _ in range(steps):
            state, u, p = self.step(graph, state)
            used, possible = used + u, possible + p
            if on_step is not None:
                on_step(state)
        return state, used, possible


# ----------------------------------------------------------------------
# Loss and validation
# ----------------------------------------------------------------------

def picture_loss(state, target):
    """Squared error of the picture channels (the first target.shape[-1]
    channels of the state) against the target, averaged over the cells and
    the channels: one number per sample."""
    graded = target.shape[-1]
    return ((state[..., :graded] - target) ** 2).mean(dim=(1, 2))


def fork_rng(device):
    """Run a block with fixed dice and leave the random state of training
    untouched afterwards."""
    return torch.random.fork_rng(devices=[device] if "cuda" in str(device)
                                 else [])


@torch.no_grad()
def validate(graph, model, target, make_seed, validation):
    """(loss, message share) from the seed after validation["steps"] steps,
    averaged over validation["batch"] rollouts. Same dice every call."""
    with fork_rng(graph.device):
        torch.manual_seed(validation["seed"])
        state, used, possible = model.rollout(
            graph, make_seed(validation["batch"]), validation["steps"])
    return (picture_loss(state, target).mean().item(),
            (used / possible.clamp(min=1)).mean().item())


# ----------------------------------------------------------------------
# Damage and regeneration
# ----------------------------------------------------------------------

def damage(graph, state, min_radius, max_radius, centre=None):
    """Wipe a disc out of every sample: all channels of the cells in it,
    the signal included, are set to 0. Nothing is done to make a wiped cell
    speak: whatever the model does about it, it has to have learned.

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
    return state * (1 - wiped)[..., None]


@torch.no_grad()
def validate_regeneration(graph, model, target, make_seed, validation):
    """How well the model heals: grow the picture for validation["steps"]
    steps, wipe a disc of validation["regen_radius"] cells out of it (at a
    random place, the same every call), run validation["regen_steps"] more
    steps and return the loss. Averaged over validation["batch"] rollouts."""
    radius = validation["regen_radius"]
    with fork_rng(graph.device):
        torch.manual_seed(validation["seed"])
        state, _, _ = model.rollout(
            graph, make_seed(validation["batch"]), validation["steps"])
        state = damage(graph, state, radius, radius)
        state, _, _ = model.rollout(graph, state, validation["regen_steps"])
    return picture_loss(state, target).mean().item()


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def plot_history(history, path):
    """Validation loss, regeneration loss and message share against
    training iteration."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    axes[0].plot(history["iteration"], history["loss"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("validation loss")
    axes[1].plot(history["iteration"], history["regen_loss"], c="C1")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("regeneration loss (after damage)")
    axes[2].plot(history["iteration"], history["share"], c="C2")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("messages used / possible")
    for ax in axes:
        ax.set_xlabel("training iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_states(graph, target, columns, path):
    """Top: the picture of each state. Bottom: every cell's signal, i.e. the
    probability that its messages get through (dark = removed). `columns`
    is a list of (title, state) with state of shape (1, nodes, channels)."""
    graded = target.shape[-1]

    def picture(values):  # (nodes, graded) -> something imshow can draw
        image = values.reshape(graph.grid, graph.grid, graded).clamp(0, 1)
        return (image[..., 0] if graded == 1 else image).cpu()

    count = len(columns) + 1
    fig, axes = plt.subplots(2, count, figsize=(2.4 * count, 5))
    axes[0, 0].imshow(picture(target), cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("target")
    axes[1, 0].axis("off")
    for col, (title, state) in enumerate(columns, start=1):
        output, signal = state[0, :, :graded], state[0, :, -1]
        loss = ((output - target) ** 2).mean().item()
        axes[0, col].imshow(picture(output), cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(f"{title}\nloss {loss:.4f}", fontsize=9)
        axes[1, col].imshow(signal.reshape(graph.grid, graph.grid).cpu(),
                            cmap="Blues_r", vmin=0, vmax=1)
        axes[1, col].set_title(f"mean signal {signal.mean():.2f}", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_snapshots(graph, model, target, make_seed, steps, seed, path):
    """One rollout from the seed, shown at the given steps."""
    state = make_seed(1)
    states = [state]
    with fork_rng(graph.device):
        torch.manual_seed(seed)
        model.rollout(graph, state, max(steps), states.append)
    draw_states(graph, target,
                [(f"step {step}", states[step]) for step in steps], path)


@torch.no_grad()
def plot_regeneration(graph, model, target, make_seed, grow_steps, radius,
                      steps, seed, path):
    """Grow the picture for `grow_steps` steps, wipe a disc of `radius`
    cells out of its middle, and show the healing at the given steps."""
    with fork_rng(graph.device):
        torch.manual_seed(seed)
        grown, _, _ = model.rollout(graph, make_seed(1), grow_steps)
        middle = (graph.grid // 2, graph.grid // 2)
        damaged = damage(graph, grown, radius, radius, centre=middle)
        healing = [damaged]
        model.rollout(graph, damaged, max(steps), healing.append)
    columns = ([("before damage", grown), ("damaged", damaged)]
               + [(f"{step} steps later", healing[step]) for step in steps])
    draw_states(graph, target, columns, path)
