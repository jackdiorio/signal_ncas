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


def plot_history(history, path):
    """Loss and message share against training iteration."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(history["loss"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("training loss (picture)")
    axes[1].plot(history["share"], c="C2")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("chance a living cell's message arrives")
    for ax in axes:
        ax.set_xlabel("training iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_growth_and_healing(model, target, seed, path, grow_steps=96):
    """Grow from the seed, cut off the lower half, and watch it heal. With
    the sparsity channel on, a second row shows it (dark = silent)."""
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
            silent = 1 - model.talking_probability(frame)[0, 0]
            axes[1, column].imshow(silent.cpu(), cmap="Blues",
                                   vmin=0, vmax=1)
            axes[1, column].set_title("dark = silent", fontsize=9)
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_frame(model, state, step, zoom):
    """One frame of the gif as a PIL image: the organism and, with sparsity
    on, how silent each cell is (dark = silent) to the right of it."""
    panels = [data.to_rgb(state)[0].permute(1, 2, 0).cpu().numpy()]
    if model.sparsity:
        silent = 1 - model.talking_probability(state)[0, 0].cpu().numpy()
        panels.append(plt.get_cmap("Blues")(silent)[..., :3])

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
