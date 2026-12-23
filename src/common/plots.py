"""
plots.py -- the figures drawn when training has finished.

HOW IT IS USED
    Never run directly. train_run.py calls these three functions once after
    training and saves the pictures in the run folder (models/<start time>/):

        plot_history        training.png      validation loss, regeneration
                                              loss and message share
        plot_snapshots      snapshots.png     one growth from the seed
        plot_regeneration   regeneration.png  wipe a disc out of the grown
                                              picture and watch it heal

    Scripts in experiments/ can reuse as_image() to draw a picture the same
    way these figures do.
"""

import matplotlib
matplotlib.use("Agg")  # no window, figures are only saved
import matplotlib.pyplot as plt
import torch

from common.damage import damage
from common.evaluate import fork_rng


def as_image(graph, values):
    """Cell values of shape (nodes, channels) -> something imshow can draw:
    grey for one channel, colour for three. Values are clipped to 0..1."""
    graded = values.shape[-1]
    image = values.reshape(graph.grid, graph.grid, graded).clamp(0, 1)
    return (image[..., 0] if graded == 1 else image).cpu()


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

    count = len(columns) + 1  # one extra column for the target
    fig, axes = plt.subplots(2, count, figsize=(2.4 * count, 5))
    axes[0, 0].imshow(as_image(graph, target), cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("target")
    axes[1, 0].axis("off")
    for col, (title, state) in enumerate(columns, start=1):
        output, signal = state[0, :, :graded], state[0, :, -1]
        loss = ((output - target) ** 2).mean().item()
        axes[0, col].imshow(as_image(graph, output), cmap="gray", vmin=0,
                            vmax=1)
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
