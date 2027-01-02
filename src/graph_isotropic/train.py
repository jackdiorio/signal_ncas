"""
train.py -- STEP 1 of the workflow: choose the settings, then train the
isotropic graph NCA.

HOW IT IS USED
    Edit the settings below, then run this from the repository folder:

        python -u src/graph_isotropic/train.py

    The settings of this model are chosen here and nowhere else. The result
    is saved in a new folder:

        models/<YYYY-MM-DD_HH-MM-SS>_graph_isotropic/
            params.json  model.pt  target.png
            training.png  snapshots.png  regeneration.png

    Nothing is ever overwritten: every run gets its own folder.

WHAT TO DO NEXT (STEP 2)
    Run a script from experiments/ on that folder, for example

        python experiments/demo.py models/<run folder>
"""

import sys
from pathlib import Path

# The shared code is in src/, one folder up from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import runs
from common.train_run import train_and_save

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

ROOT = runs.ROOT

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

TRAINING = dict(
    iterations=12000,  # gradient updates
    batch=32,  # rollouts per iteration
    pool_size=4096,  # states kept between iterations
    # Each batch has its seed_count worst states swapped for a fresh seed.
    # If you change batch, change pool_size, seed_count and damage_count in
    # proportion: batch 8 -> 32 goes with 1024 -> 4096, 1 -> 4 and 3 -> 12.
    seed_count=4,
    min_steps=64,  # each rollout runs between min_steps and max_steps
    max_steps=96,
    learning_rate=2e-3,  # Adam, cosine schedule down to 0
    message_weight=0.01,  # loss cost of the share of messages used
    ramp_iterations=1500,  # the message cost grows from 0 over these
    # Damage: a disc is wiped out of the most finished states of each batch
    damage_count=12,  # states damaged per batch (0 = no damage)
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

# Where to compute. This is not saved with the run, so a model trained on a
# GPU can be opened on a CPU later.
DEVICE = runs.default_device()

# ----------------------------------------------------------------------
# Train: everything above goes into params.json, then the run is started
# ----------------------------------------------------------------------

PARAMS = dict(
    architecture="graph_isotropic",  # which class to build, see registry.py
    target=dict(name=TARGET_NAME, background=BACKGROUND),
    graph=dict(grid=GRID),
    model=dict(channels=CHANNELS, hidden=HIDDEN, update_prob=UPDATE_PROB),
    seed=dict(signal=SEED_SIGNAL, points=SEED_POINTS),
    training=TRAINING,
    validation=VALIDATION,
    figures=dict(snapshot_steps=SNAPSHOT_STEPS, regen_steps=REGEN_STEPS),
    random_seed=RANDOM_SEED,
)

if __name__ == "__main__":
    train_and_save(PARAMS, IMAGE_PATH, DEVICE)
