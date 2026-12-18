"""
sandbox.py -- set every parameter here, then run

    python -u sandbox.py

The graph, target and model are built, trained and plotted.

    setup.py     the model, the graph, the target, validation, figures
    training.py  the training loop

Output goes to signal_nca_out/: model.pt, training.png, snapshots.png,
regeneration.png.
"""

from functools import partial
from pathlib import Path

import numpy as np
import torch

import setup
import training as tr

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "signal_nca_out"

# Target: "image" is an RGB picture read from IMAGE_PATH (graded on channels
# 0, 1, 2), e.g. a 128 x 128 emoji png. Transparent pixels become
# BACKGROUND. "smiley" is binary (graded on channel 0).
TARGET_NAME = "image"
IMAGE_PATH = ROOT / "lizard-target.png"
BACKGROUND = (1.0, 1.0, 1.0)  # (red, green, blue) between 0 and 1

# Graph and NCA
GRID = 32  # nodes sit at the GRID x GRID integer positions (i, j)
CHANNELS = 16  # state values per cell: picture first, signal last
HIDDEN = 128  # neurons in each of M's two hidden layers
UPDATE_PROB = 0.5  # chance that a cell updates at a given step
SEED_SIGNAL = 0.98  # starting signal of every cell: edges start 98% present
# The three seed points: ((row, column) offset from the middle cell, colour).
# They must not lie on a line, and their colours must differ.
SEED_POINTS = [
    ((-3, 0), (1.0, 0.0, 0.0)),  # top: red
    ((2, -3), (0.0, 1.0, 0.0)),  # lower left: green
    ((2, 3), (0.0, 0.0, 1.0)),  # lower right: blue
]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAINING = dict(
    iterations=12000,  # gradient updates
    batch=8,  # rollouts per iteration
    pool_size=1024,  # states kept between iterations
    min_steps=64,  # each rollout runs between min_steps and max_steps
    max_steps=96,
    learning_rate=2e-3,  # Adam, cosine schedule down to 0
    message_weight=0.01,  # loss cost of the share of messages used
    ramp_iterations=1500,  # the message cost grows from 0 over these
    # Damage: a disc is wiped out of the most finished states of each batch
    damage_count=3,  # states damaged per batch (0 = no damage)
    damage_radius=(3, 8),  # radius of the disc, in cells, random in between
    damage_start=1500,  # no damage before this iteration
    # Checkpoints are picked on validation loss + regen_weight * regeneration
    # loss + message_weight * message share (0 = ignore regeneration)
    regen_weight=1.0,
)

# Validation: full graph, from the seed state, with fixed randomness
VALIDATION = dict(
    every=100,  # validate every this many training iterations
    steps=128,  # rollout length that judges (and picks) checkpoints
    batch=16,  # rollouts averaged
    seed=999,
    # Regeneration: grow for `steps`, wipe a disc, heal for regen_steps
    regen_radius=6,  # radius of the wiped disc, in cells
    regen_steps=96,
)

SNAPSHOT_STEPS = (0, 8, 16, 32, 64, 127)  # steps shown in snapshots.png
REGEN_STEPS = (8, 16, 32, 64, 96)  # steps after damage shown in regeneration.png
RANDOM_SEED = 0

# ----------------------------------------------------------------------
# Set up
# ----------------------------------------------------------------------

OUT.mkdir(exist_ok=True)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

GRAPH = setup.Graph(setup.make_lattice(GRID), GRID, DEVICE)
TARGET = setup.load_target(GRAPH, TARGET_NAME, IMAGE_PATH, BACKGROUND)
MAKE_SEED = partial(setup.make_seed, GRAPH, CHANNELS, SEED_SIGNAL,
                    SEED_POINTS)  # call with (batch)
MODEL = setup.SignalNCA(CHANNELS, HIDDEN, UPDATE_PROB).to(DEVICE)

# The picture channels come first and the signal is last.
if CHANNELS < TARGET.shape[-1] + 1:
    raise ValueError(f"CHANNELS = {CHANNELS}, but the {TARGET_NAME} target "
                     f"needs {TARGET.shape[-1]} picture channels and one "
                     "signal channel")

print(f"device {DEVICE}: {GRAPH.num_nodes} cells, "
      f"{len(GRAPH.src)} messages", flush=True)

# ----------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------

HISTORY = tr.train(GRAPH, MODEL, TARGET, MAKE_SEED, TRAINING, VALIDATION,
                   OUT / "model.pt")

# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

setup.plot_history(HISTORY, OUT / "training.png")
setup.plot_snapshots(GRAPH, MODEL, TARGET, MAKE_SEED, SNAPSHOT_STEPS,
                     VALIDATION["seed"], OUT / "snapshots.png")
setup.plot_regeneration(GRAPH, MODEL, TARGET, MAKE_SEED, VALIDATION["steps"],
                        VALIDATION["regen_radius"], REGEN_STEPS,
                        VALIDATION["seed"], OUT / "regeneration.png")

print(f"Done. Output in {OUT}")
