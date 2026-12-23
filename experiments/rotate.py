"""
rotate.py -- EXPERIMENT: does the grown picture turn when the seed turns?

HOW IT IS USED
    STEP 2 of the workflow, after a model has been trained. Pass the
    run folder it made:

        python experiments/rotate.py models/<YYYY-MM-DD_HH-MM-SS>

    The settings come from the run's params.json. Options: --steps, --batch,
    --dice-seed. The figure is saved in the run folder as
    experiments/rotations.png.

WHAT IT TESTS
    The model was trained from one seed orientation only. The update rule has
    no sense of direction, so the only thing that tells it which way is "up"
    is the seed: three points of different colours. If we rotate (or mirror)
    the three points around the middle cell, the lizard should grow rotated
    (or mirrored) in the same way.

    For each of the 8 symmetries of the square grid (4 rotations, 4 mirrors)
    this script
      1. moves the seed points (their colours move with them),
      2. grows the picture from that seed,
      3. moves the target picture the same way, and measures the error
         against it, and also against all 7 other orientations of the target.

    If everything works, every grown picture is closest to its own
    orientation of the target, and its loss is about as low as for the
    unmoved seed. This needs a target that is not itself symmetric, like the
    lizard (a smiley would pass trivially).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

# The shared code is in src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import plots  # also switches matplotlib to saving files
from common import runs
from common.evaluate import fork_rng, picture_loss
from common.target import make_seed

# ----------------------------------------------------------------------
# The command line, and the model it points to
# ----------------------------------------------------------------------

PARSER = runs.argument_parser(
    "Rotate and mirror the seed, and check the picture follows.")
PARSER.add_argument("--steps", type=int, default=None,
                    help="growth steps (default: the run's validation steps)")
PARSER.add_argument("--batch", type=int, default=16,
                    help="rollouts per orientation, each with its own dice")
PARSER.add_argument("--dice-seed", type=int, default=None,
                    help="the random draws (default: the run's validation "
                         "seed)")
ARGS = PARSER.parse_args()

RUN = runs.load_run(ARGS.run)
PARAMS = RUN.params
GRID = PARAMS["graph"]["grid"]
MIDDLE = GRID // 2
GROW_STEPS = ARGS.steps or PARAMS["validation"]["steps"]
DICE_SEED = (ARGS.dice_seed if ARGS.dice_seed is not None
             else PARAMS["validation"]["seed"])

# The 8 symmetries of the square grid. Each one maps a position, given as
# (rows down, columns right) from the middle cell, to its new position.
# The functions only negate and swap, so they work on numbers and on tensors.
SYMMETRIES = {
    "unmoved": lambda a, b: (a, b),
    "turn 90 clockwise": lambda a, b: (b, -a),
    "turn 180": lambda a, b: (-a, -b),
    "turn 90 anticlockwise": lambda a, b: (-b, a),
    "mirror left-right": lambda a, b: (a, -b),
    "mirror up-down": lambda a, b: (-a, b),
    "mirror along diagonal": lambda a, b: (b, a),
    "mirror along other diagonal": lambda a, b: (-b, -a),
}


def move_points(points, symmetry):
    """The seed points after the symmetry. Colours stay with their point."""
    return [(symmetry(row, col), colour) for (row, col), colour in points]


def move_picture(picture, symmetry):
    """A picture of shape (nodes, channels) after the same symmetry, turned
    around the middle cell. The grid is a torus, so a position that leaves
    one side comes back on the other."""
    cells = torch.arange(GRID, device=picture.device)
    rows = (cells[:, None] - MIDDLE).expand(GRID, GRID)  # row offset of cells
    cols = (cells[None, :] - MIDDLE).expand(GRID, GRID)  # column offset
    new_rows, new_cols = symmetry(rows, cols)
    new_cell = ((MIDDLE + new_rows) % GRID) * GRID + (MIDDLE + new_cols) % GRID

    moved = torch.empty_like(picture)
    moved[new_cell.flatten()] = picture  # cell k goes to position new_cell[k]
    return moved


# ----------------------------------------------------------------------
# Grow from every orientation of the seed
# ----------------------------------------------------------------------

names = list(SYMMETRIES)
targets = {name: move_picture(RUN.target, SYMMETRIES[name]) for name in names}
grown = {}  # name -> state of every rollout, shape (batch, nodes, channels)

with torch.no_grad():
    for name in names:
        points = move_points(PARAMS["seed"]["points"], SYMMETRIES[name])
        seed = make_seed(RUN.graph, PARAMS["model"]["channels"],
                               PARAMS["seed"]["signal"], points, ARGS.batch)
        with fork_rng(RUN.graph.device):
            torch.manual_seed(DICE_SEED)  # same dice for every orientation
            state, _, _ = RUN.model.rollout(RUN.graph, seed, GROW_STEPS)
        grown[name] = state

# ----------------------------------------------------------------------
# Compare
# ----------------------------------------------------------------------

print(f"run {RUN.folder}")
print(f"{ARGS.batch} rollouts of {GROW_STEPS} steps per orientation\n")
print(f"{'seed':<28}{'loss vs its own':>16}{'loss vs upright':>17}"
      f"   closest target")

all_correct = True
for name in names:
    # Loss of this grown picture against each orientation of the target
    losses = {other: picture_loss(grown[name], targets[other]
                                        ).mean().item() for other in names}
    closest = min(losses, key=losses.get)
    all_correct = all_correct and closest == name
    print(f"{name:<28}{losses[name]:>16.4f}{losses['unmoved']:>17.4f}"
          f"   {closest}{'' if closest == name else '   <-- WRONG'}")

print("\nEvery seed grew its own orientation." if all_correct else
      "\nSome seeds did NOT grow their own orientation.")

# ----------------------------------------------------------------------
# Figure: top = the target moved, bottom = what grew (first rollout)
# ----------------------------------------------------------------------

fig, axes = plt.subplots(2, len(names), figsize=(2.2 * len(names), 5))
for col, name in enumerate(names):
    axes[0, col].imshow(plots.as_image(RUN.graph, targets[name]),
                        cmap="gray", vmin=0, vmax=1)
    axes[0, col].set_title(name, fontsize=8)
    axes[1, col].imshow(
        plots.as_image(RUN.graph, grown[name][0, :, :RUN.graded]),
        cmap="gray", vmin=0, vmax=1)
axes[0, 0].set_ylabel("target, moved")
axes[1, 0].set_ylabel("grown")
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()

OUTPUT_DIR = RUN.folder / "experiments"
OUTPUT_DIR.mkdir(exist_ok=True)
fig.savefig(OUTPUT_DIR / "rotations.png", dpi=150)
print(f"figure saved to {OUTPUT_DIR / 'rotations.png'}")
