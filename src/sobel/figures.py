"""
figures.py -- the pictures drawn at the end of training.
"""

import matplotlib
matplotlib.use("Agg")  # no window, figures are only saved
import matplotlib.pyplot as plt
import torch

from sobel import data
from sobel.model import arrival_probability


def plot_history(history, path):
    """Loss and message share against training iteration."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(history["loss"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("training loss (picture)")
    axes[1].plot(history["share"], c="C2")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("messages used / possible")
    for ax in axes:
        ax.set_xlabel("training iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_growth_and_healing(model, target, seed, path, grow_steps=96):
    """Grow from the seed, cut off the lower half, and watch it heal. With
    the sparsity channel on, a second row shows it (dark = switched off)."""
    state = seed.clone()
    frames = []
    for steps, title in ((grow_steps // 3, "growing"),
                         (grow_steps - grow_steps // 3, "grown")):
        state, _, _ = model.rollout(state, steps)
        frames.append((f"{title}", state))

    state = state.clone()
    state[:, :, state.shape[2] // 2:] = 0
    frames.append(("damaged", state))
    for steps in (16, 48):
        state, _, _ = model.rollout(state, steps)
        frames.append((f"+{steps} steps", state))

    rows = 2 if model.sparsity else 1
    fig, axes = plt.subplots(rows, len(frames) + 1, squeeze=False,
                             figsize=(2.4 * (len(frames) + 1), 2.6 * rows))
    axes[0, 0].imshow(data.to_rgb(target[None])[0].permute(1, 2, 0).cpu())
    axes[0, 0].set_title("target")
    for column, (title, frame) in enumerate(frames, start=1):
        axes[0, column].imshow(data.to_rgb(frame)[0].permute(1, 2, 0).cpu())
        axes[0, column].set_title(title)
        if model.sparsity:
            closed = 1.0 - arrival_probability(frame[0, -1])
            axes[1, column].imshow(closed.cpu(), cmap="Blues",
                                   vmin=0, vmax=1)
            axes[1, column].set_title("sparsity channel", fontsize=9)
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
