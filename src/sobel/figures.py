"""
figures.py -- the pictures drawn at the end of training.
"""

import matplotlib
matplotlib.use("Agg")  # no window, figures are only saved
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from sobel import data


# Colour of cells that are all zeros in the picture of the signal. They have
# nothing to send, so they are neither talking nor silent.
EMPTY_GRAY = (0.75, 0.75, 0.75)
SIGNAL_LABEL = "dark = silent, gray = empty"


def draw_all(model, target, seed, history, folder):
    """Every picture that belongs to a run, saved in its folder."""
    plot_history(history, folder / "training.png")
    plot_growth_and_healing(model, target, seed, folder / "growth.png")
    save_growth_gif(model, seed, folder / "growth_and_stability.gif")


def plot_history(history, path):
    """Validation loss, healing loss and message share against training
    iteration. All three are measured on fresh rollouts from the seed, always
    with the same dice (see validate in train.py)."""
    checks = history["validation"]
    iterations = [check["iteration"] for check in checks]

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].plot(iterations, [check["loss"] for check in checks])
    axes[0].set_yscale("log")
    axes[0].set_title("Validation loss")
    axes[0].set_ylabel("picture error when grown")

    axes[1].plot(iterations, [check["healed_loss"] for check in checks],
                 c="C1")
    axes[1].set_yscale("log")
    axes[1].set_title("Healing loss")
    axes[1].set_ylabel("picture error after damage and healing")

    axes[2].plot(iterations, [check["share"] for check in checks], c="C2")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Message share, LIVING CELLS ONLY")
    axes[2].set_ylabel("share of living cells' messages\nthat get through")

    for ax in axes:
        ax.set_xlabel("training iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def signal_picture(model, state):
    """How silent each cell of the first sample is, as an RGB picture
    (height, width, 3): white = talking, dark blue = silent, gray = empty."""
    silent = 1 - model.talking_probability(state)[0, 0].cpu().numpy()
    picture = plt.get_cmap("Blues")(silent)[..., :3]
    empty = (state[0] == 0).all(dim=0).cpu().numpy()
    picture[empty] = EMPTY_GRAY
    return picture


@torch.no_grad()
def plot_growth_and_healing(model, target, seed, path, grow_steps=96):
    """Grow from the seed, cut off the lower half, and watch it heal. With
    the sparsity channel on, a second row shows it (see signal_picture)."""
    state = seed.clone()
    frames = []
    for steps, title in ((grow_steps // 3, "growing"),
                         (grow_steps - grow_steps // 3, "grown")):
        state, _, _ = model.rollout(state, steps)
        frames.append((f"{title}", state))

    state = state.clone()
    state[:, :, state.shape[2] // 2:] = 0
    frames.append(("damaged", state))
    for steps in (16, 64):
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
            axes[1, column].imshow(signal_picture(model, frame))
            axes[1, column].set_title(SIGNAL_LABEL, fontsize=9)
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_frame(model, state, step, zoom):
    """One frame of the gif as a PIL image: the organism and, with sparsity
    on, the signal to the right of it (see signal_picture)."""
    panels = [data.to_rgb(state)[0].permute(1, 2, 0).cpu().numpy()]
    if model.sparsity:
        panels.append(signal_picture(model, state))

    pixels = np.nan_to_num(np.concatenate(panels, axis=1)).clip(0, 1)
    frame = Image.fromarray((pixels * 255).astype(np.uint8))
    # NEAREST keeps the cells sharp squares
    frame = frame.resize((frame.width * zoom, frame.height * zoom),
                         Image.NEAREST)
    ImageDraw.Draw(frame).text((6, 4), f"step {step}", fill="black")
    return frame


@torch.no_grad()
def save_growth_gif(model, seed, path, steps=480, every=4, zoom=5):
    """Grow from the seed and keep going for `steps` steps, about five times
    as long as in training, to see whether the pattern stays stable. One
    frame is drawn every `every` steps."""
    state = seed.clone()
    frames = [draw_frame(model, state, 0, zoom)]
    for step in range(every, steps + 1, every):
        state, _, _ = model.rollout(state, every)
        frames.append(draw_frame(model, state, step, zoom))
    # duration is in milliseconds per frame, loop=0 repeats forever
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=60, loop=0)
