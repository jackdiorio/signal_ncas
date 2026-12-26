"""
model.py -- the Growing Neural Cellular Automata model, as in the paper.

    Mordvintsev et al. 2020, https://distill.pub/2020/growing-ca/
    Original code: notebooks/growing_ca.ipynb in
    github.com/google-research/self-organising-systems

The state is an image of shape (batch, channels, height, width):
    channels 0-3   red, green, blue (premultiplied by alpha) and alpha
    the rest       hidden memory
    the last one   the sparsity channel, ONLY if `sparsity` is on

One time step, as in the paper
  1. Perceive: every cell sees its own state and the Sobel x and Sobel y
     gradients of every channel (depthwise 3x3 filters).
  2. A small network turns that into a change of state.
  3. Each cell takes its change with probability fire_rate.
  4. If `alive_mask` is on, cells with no living neighbour (alpha > 0.1
     within 3x3) are set to zero.

What the sparsity channel adds
  The last channel of a cell controls the messages it SENDS. It is an ordinary
  hidden channel (updated like the others, never clipped), and is turned into
  a probability of arriving only when the dice are rolled:

      channel 0 -> 98% arrive      1 -> 50%      2 -> 2%

  Every (receiver, neighbour) connection rolls its own die. When a message is
  lost, the receiver does not convolve over that neighbour: the filters see
  "neighbour - own value = 0" there. Sobel weights add up to zero, so with
  every message arriving this is exactly the ordinary filter. Beyond the
  border of the grid there is no sender, so those zeros are always read.

  A fresh cell (channel 0) talks, so an untrained model behaves like the
  paper's. An empty cell sends zeros, as in the paper. With `mute_empty` on, a
  lost message from an all-zero cell is read as "no difference" instead.

  With `sparsity` off this file is the paper's model and nothing else.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# The 8 neighbours as (row offset, column offset). The centre is left out:
# a cell always sees itself, and the Sobel filters are zero there.
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)]


def sobel_filters(angle=0.0):
    """The paper's two filters as (2, 3, 3). `angle` turns the cells' sense
    of direction (the paper's rotation experiment)."""
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0],
                            [-2.0, 0.0, 2.0],
                            [-1.0, 0.0, 1.0]]) / 8.0
    sobel_y = sobel_x.T
    c, s = math.cos(angle), math.sin(angle)
    return torch.stack([c * sobel_x - s * sobel_y,
                        s * sobel_x + c * sobel_y])


def neighbour_values(state):
    """For every cell, the state of its 8 neighbours:
    (batch, 8, channels, height, width). Beyond the border everything is 0,
    like the 'SAME' padding of the original."""
    height, width = state.shape[-2:]
    padded = F.pad(state, (1, 1, 1, 1))
    shifted = [padded[..., 1 + dr:1 + dr + height, 1 + dc:1 + dc + width]
               for dr, dc in NEIGHBOURS]
    return torch.stack(shifted, dim=1)


# Sets the three points of the read-out: 0 -> 98%, 1 -> 50%, 2 -> 2%. A cell
# can close a connection without leaving the -2..2 range that the overflow
# penalty (train.py) allows.
OPEN_LOGIT = 3.9


def arrival_probability(channel):
    """The chance that a message arrives, given its sender's last channel."""
    return torch.sigmoid(OPEN_LOGIT * (1.0 - channel))


def living_cells(state):
    """True where a cell, or one of its neighbours, has alpha > 0.1."""
    alpha = state[:, 3:4]
    return F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > 0.1


class SobelCA(nn.Module):
    """Arguments
      channels    numbers per cell (the paper uses 16)
      hidden      neurons in the hidden layer (128)
      fire_rate   chance that a cell updates at a given step (0.5)
      alive_mask  set cells far from any living cell to zero
      sparsity    use the last channel to switch messages off
      mute_empty  with sparsity: never read an all-zero (dead or damaged) cell
      dropped     what the filters see where a message was lost:
                    "center"  the receiver's own value (no difference)
                    "zero"    a zero, the same as an empty cell
    """

    def __init__(self, channels, hidden, fire_rate, alive_mask, sparsity,
                 dropped="center", mute_empty=False):
        super().__init__()
        if dropped not in ("center", "zero"):
            raise ValueError(f"dropped must be 'center' or 'zero', "
                             f"not {dropped!r}")
        self.channels = channels
        self.fire_rate = fire_rate
        self.alive_mask = alive_mask
        self.sparsity = sparsity
        self.dropped = dropped
        self.mute_empty = mute_empty

        # Input: own state, Sobel x and Sobel y of every channel
        self.hidden_layer = nn.Conv2d(3 * channels, hidden, 1)
        self.output_layer = nn.Conv2d(hidden, channels, 1)
        # Same starting weights as Keras: Glorot for the hidden layer, and
        # zeros for the output, so a fresh model changes nothing.
        nn.init.xavier_uniform_(self.hidden_layer.weight)
        nn.init.zeros_(self.hidden_layer.bias)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def roll_messages(self, state):
        """One die per (receiver, neighbour). Returns `keep` of shape
        (batch, 8, height, width): 1 if the message arrived, else 0. Forward
        it is exactly 0 or 1, backward the gradient goes to the sender's
        sparsity channel (straight-through)."""
        arrives = arrival_probability(state[:, -1:])   # per sender
        probability = neighbour_values(arrives)[:, :, 0]
        hard = (torch.rand_like(probability) < probability).float()
        keep = hard + (probability - probability.detach())
        if self.mute_empty:
            has_state = (state != 0).any(dim=1, keepdim=True).float()
            keep = keep * neighbour_values(has_state)[:, :, 0]

        # Beyond the border there is no sender: those zeros are always read,
        # like the 'SAME' padding of the paper
        inside_grid = torch.ones_like(state[:, :1])
        beyond_border = 1.0 - neighbour_values(inside_grid)[:, :, 0]
        return keep + beyond_border

    def perceive(self, state, keep=None, angle=0.0):
        """(batch, 3 * channels, height, width): own state, x gradient and
        y gradient. `keep` says which messages arrived (None: all of them)."""
        filters = sobel_filters(angle).to(state.device)

        if keep is None:  # the ordinary depthwise convolution
            gradients = [
                F.conv2d(state, f.expand(self.channels, 1, 3, 3), padding=1,
                         groups=self.channels)
                for f in filters]
        else:
            # The same filters written neighbour by neighbour, so that one
            # neighbour can be left out. weights: (2 filters, 8 neighbours)
            weights = torch.stack(
                [filters[:, dr + 1, dc + 1] for dr, dc in NEIGHBOURS], dim=1)
            neighbours = neighbour_values(state)            # (B, 8, C, H, W)
            arrived = keep[:, :, None]                      # (B, 8, 1, H, W)
            if self.dropped == "center":
                # A lost neighbour contributes (own - own) = 0
                seen = (neighbours - state[:, None]) * arrived
            else:
                seen = neighbours * arrived
            gradients = torch.einsum("fn,bnchw->fbchw", weights, seen)

        return torch.cat([state, gradients[0], gradients[1]], dim=1)

    def step(self, state, angle=0.0):
        """One time step. Returns (state, used, possible): per sample, the
        messages that arrived and the messages that could have. Only messages
        from a living cell to a living cell that updated are counted."""
        alive_before = living_cells(state)

        keep = self.roll_messages(state) if self.sparsity else None
        perception = self.perceive(state, keep, angle)
        change = self.output_layer(F.relu(self.hidden_layer(perception)))

        updating = (torch.rand_like(state[:, :1]) <= self.fire_rate).float()
        new_state = state + change * updating

        if self.alive_mask:
            life = alive_before & living_cells(new_state)
            new_state = new_state * life.float()

        # Count the messages between living cells only, so that the empty
        # space around the organism does not swamp the share. The same rule
        # is used whether alive_mask is on or off.
        senders = neighbour_values(alive_before.float())[:, :, 0]
        possible = senders * (updating * alive_before)       # (B, 8, H, W)
        used = possible if keep is None else possible * keep
        return new_state, used.sum(dim=(1, 2, 3)), possible.sum(dim=(1, 2, 3))

    def rollout(self, state, steps, angle=0.0, on_step=None):
        """Run `steps` steps. Returns (state, used, possible), summed over
        the rollout. on_step(state), if given, is called after every step."""
        used = possible = 0
        for _ in range(steps):
            state, u, p = self.step(state, angle)
            used, possible = used + u, possible + p
            if on_step is not None:
                on_step(state)
        return state, used, possible
