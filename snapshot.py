"""
snapshot.py -- load a saved model, plot one rollout of it and how it
heals after damage.

    python snapshot.py

The settings in the first block must match the ones the model was trained
with in sandbox.py, otherwise the weights do not fit (or the picture is
wrong). The pictures are saved as snapshots_loaded.png and
regeneration_loaded.png next to the checkpoint.
"""

from functools import partial
from pathlib import Path

import torch

import setup

# ----------------------------------------------------------------------
# Copy these from sandbox.py
# ----------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
TARGET_NAME = "image"
IMAGE_PATH = ROOT / "lizard-target.png"
BACKGROUND = (1.0, 1.0, 1.0)
GRID = 32
CHANNELS = 16
HIDDEN = 128
UPDATE_PROB = 0.5
SEED_SIGNAL = 0.98
# The three seed points: ((row, column) offset from the middle cell, colour).
# They must not lie on a line, and their colours must differ.
SEED_POINTS = [
    ((-3, 0), (1.0, 0.0, 0.0)),  # top: red
    ((2, -3), (0.0, 1.0, 0.0)),  # lower left: green
    ((2, 3), (0.0, 0.0, 1.0)),  # lower right: blue
]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------------------------------------
# What to show
# ----------------------------------------------------------------------

CHECKPOINT = ROOT / "signal_nca_out" / "model.pt"
SNAPSHOT_STEPS = (0, 8, 16, 32, 64, 127)
DICE_SEED = 999  # the random draws of the rollout: change it for another one
GROW_STEPS = 128  # regeneration: steps of growth before the damage
DAMAGE_RADIUS = 6  # regeneration: radius of the wiped disc, in cells
REGEN_STEPS = (8, 16, 32, 64, 96)  # regeneration: steps after damage shown

# ----------------------------------------------------------------------
# Load and plot
# ----------------------------------------------------------------------

GRAPH = setup.Graph(setup.make_lattice(GRID), GRID, DEVICE)
TARGET = setup.load_target(GRAPH, TARGET_NAME, IMAGE_PATH, BACKGROUND)
MAKE_SEED = partial(setup.make_seed, GRAPH, CHANNELS, SEED_SIGNAL,
                    SEED_POINTS)

MODEL = setup.SignalNCA(CHANNELS, HIDDEN, UPDATE_PROB).to(DEVICE)
MODEL.load_state_dict(
    torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True))

OUTPUT = CHECKPOINT.with_name("snapshots_loaded.png")
setup.plot_snapshots(GRAPH, MODEL, TARGET, MAKE_SEED, SNAPSHOT_STEPS,
                     DICE_SEED, OUTPUT)

REGEN_OUTPUT = CHECKPOINT.with_name("regeneration_loaded.png")
setup.plot_regeneration(GRAPH, MODEL, TARGET, MAKE_SEED, GROW_STEPS,
                        DAMAGE_RADIUS, REGEN_STEPS, DICE_SEED, REGEN_OUTPUT)
print(f"loaded {CHECKPOINT}\nsnapshot saved to {OUTPUT}\n"
      f"regeneration saved to {REGEN_OUTPUT}")
