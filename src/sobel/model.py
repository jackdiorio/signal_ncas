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
  The last channel of a cell (its "signal") sets how likely its neighbours are
  to receive its messages. Every (receiver, neighbour) connection rolls its
  own die, and if the message is dropped, that entry of the Sobel filters is
  zero for all channels. This removes an outgoing edge of the graph.

  By default 0 = talking and 1 = silent, so every cell starts fully connected.
  `one_means_talking` turns this around.

  As in the paper's code, the state itself is never clipped. The signal is
  clipped to 0..1 only where it is read as a probability. Otherwise it is
  perceived and updated like every other channel.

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


def clip_to_probability(signal):
    """Clip to 0..1. The same as signal.clamp(0, 1), except that 0 and 1
    themselves count as inside. Some PyTorch versions give a value exactly on
    the edge no gradient, and every cell starts at exactly 0."""
    outside = (signal < 0) | (signal > 1)
    return torch.where(outside, signal.detach().clamp(0, 1), signal)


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
      one_means_talking  what the signal means:
                    False  0 = talking, 1 = silent
                    True   0 = silent, 1 = talking
    """

    def __init__(self, channels, hidden, fire_rate, alive_mask, sparsity,
                 one_means_talking=False):
        super().__init__()
        self.channels = channels
        self.fire_rate = fire_rate
        self.alive_mask = alive_mask
        self.sparsity = sparsity
        self.one_means_talking = one_means_talking

        # Input: own state, Sobel x and Sobel y of every channel
        self.hidden_layer = nn.Conv2d(3 * channels, hidden, 1)
        self.output_layer = nn.Conv2d(hidden, channels, 1)
        # Same starting weights as Keras: Glorot for the hidden layer, and
        # zeros for the output, so a fresh model changes nothing.
        nn.init.xavier_uniform_(self.hidden_layer.weight)
        nn.init.zeros_(self.hidden_layer.bias)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def talking_probability(self, state):
        """The chance that a neighbour receives a cell's message, for every
        cell: (batch, 1, height, width). Without sparsity it is always 1."""
        if not self.sparsity:
            return torch.ones_like(state[:, -1:])
        signal = clip_to_probability(state[:, -1:])
        return signal if self.one_means_talking else 1.0 - signal

    def roll_messages(self, state):
        """One die per (receiver, neighbour). Returns `keep` of shape
        (batch, 8, height, width): 1 if the message arrived, else 0."""
        # What counts is the signal of the SENDER, which is the neighbour
        probability = neighbour_values(self.talking_probability(state))[:, :, 0]
        hard = (torch.rand_like(probability) < probability).float()

        # A coin flip has no gradient. Going forward this is exactly 0 or 1;
        # going backward it acts as the probability (as in the graph model).
        return hard + (probability - probability.detach())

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
            # A dropped message leaves a zero in the filter
            seen = neighbours * keep[:, :, None]
            gradients = torch.einsum("fn,bnchw->fbchw", weights, seen)

        return torch.cat([state, gradients[0], gradients[1]], dim=1)

    def step(self, state, angle=0.0):
        """One time step. Returns (state, talking, living_talking), one number
        per sample for each of the last two:
          talking         mean chance of a message getting through, over all
                          cells. Training puts a price on this.
          living_talking  the same over living cells only. Just for the plots,
                          where empty space would swamp the average."""
        alive_before = living_cells(state)

        keep = self.roll_messages(state) if self.sparsity else None
        perception = self.perceive(state, keep, angle)
        change = self.output_layer(F.relu(self.hidden_layer(perception)))

        updating = (torch.rand_like(state[:, :1]) <= self.fire_rate).float()
        new_state = state + change * updating

        if self.alive_mask:
            life = alive_before & living_cells(new_state)
            new_state = new_state * life.float()

        probability = self.talking_probability(state)
        living = alive_before.float()
        talking = probability.mean(dim=(1, 2, 3))
        living_talking = ((probability * living).sum(dim=(1, 2, 3))
                          / living.sum(dim=(1, 2, 3)).clamp(min=1))
        return new_state, talking, living_talking

    def rollout(self, state, steps, angle=0.0, on_step=None):
        """Run `steps` steps. Returns (state, talking, living_talking), the
        last two averaged over the rollout (see step). on_step(state), if
        given, is called after every step."""
        talking = living_talking = 0
        for _ in range(steps):
            state, now, now_living = self.step(state, angle)
            talking = talking + now / steps
            living_talking = living_talking + now_living / steps
            if on_step is not None:
                on_step(state)
        return state, talking, living_talking
