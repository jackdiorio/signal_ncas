"""
model.py -- the isotropic graph NCA.

HOW IT IS USED
    Never run directly. train.py (next to this file) trains it, and the
    scripts in experiments/ load a trained one through common/runs.py.

Every cell has a state of `channels` numbers:
    first 1 or 3   the picture (grey / smiley, or red, green, blue), graded
                   against the target
    last           the signal in [0, 1]: the probability that the cell's
                   outgoing messages are removed (0 = open, 1 = silent)
    the rest       free memory for the cells

One time step of the model
  1. Every message (sender -> receiver) rolls its own die and is removed
     with probability equal to the sender's signal.
  2. Every cell is picked to update with probability update_prob.
  3. Every updating cell feeds M its own state, concatenated with a
     Laplacian: the average state of the senders whose messages survived,
     minus the cell's own state (both without the signal channel). If no
     message arrived the average is zero, so the Laplacian is minus the
     cell's own state. This is on purpose: silence is not the same as
     agreeing neighbours. A cell cannot tell which way a neighbour lies, so
     orientation comes from the seed: three points of different colours
     that do not lie on a line. M returns a change that is added to the
     cell's state. The signal is changed in logit space, so that it stays
     in [0, 1].
  4. Only the updating cells take the new state. The others keep theirs,
     signal included, so their outgoing edges keep their old probability.
"""

import torch
import torch.nn as nn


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
        survived, minus the cell's own state (also without its signal). For
        a cell that receives nothing the average is zero, so it sees minus
        its own state (on purpose: it can tell that it heard nothing)."""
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
        difference = average - state[..., :-1]

        return torch.cat([state, difference], dim=-1)

    def step(self, graph, state):
        """One time step. Returns (state, used, possible), where used /
        possible are the delivered messages / the messages that would have
        been delivered with every edge alive, both counted for updating
        receivers only."""
        # 1. one die per message: it is removed with its sender's signal.
        prob = 1 - state[:, graph.src, -1]      # chance to arrive (B, M)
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
