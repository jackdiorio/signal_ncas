"""
message_cost_sweep.py -- EXPERIMENT: what does a trained model look like when
messages get more expensive?

HOW IT IS USED (from the repository folder)

    Both models:
        python -u experiments/message_cost_sweep.py

    Only one of them, for example to split the work over two jobs:
        python -u experiments/message_cost_sweep.py sobel
        python -u experiments/message_cost_sweep.py graph

It trains one model per message weight, with every other setting taken from
the model's own train.py. Then it grows each model from the seed until it has
converged, and draws the pictures side by side:

    figures/message_cost_sobel.png   one column per message weight,
                                     top row alive mask on, bottom row off
    figures/message_cost_graph.png   one column per message weight

Training takes long, but it can be stopped at any time. Every finished model
stays in models/, and when the script is started again it only trains the
ones that are still missing.
"""

import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window, figures are only saved
import matplotlib.pyplot as plt
import torch

# The shared code is in src/, one folder up from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import runs
from common.evaluate import picture_loss as graph_picture_loss
from common.plots import as_image
from common.train_run import train_and_save
from graph_isotropic import train as graph_train
from sobel import data, saving
from sobel import train as sobel_train

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

MESSAGE_WEIGHTS = [0.001, 0.003, 0.005, 0.007, 0.009]

# A model is trained on rollouts of up to 96 steps that start from its own
# earlier results. After this many steps from the seed it has settled.
CONVERGED_STEPS = 256
MEASURE_STEPS = 32  # messages are measured over this many steps after that
SAMPLES = 16  # the numbers are averages over this many rollouts
TEST_SEED = 2027  # other dice than training and validation used

FIGURES = runs.ROOT / "figures"


# ----------------------------------------------------------------------
# Training, or finding a model that was trained before
# ----------------------------------------------------------------------

def find_finished_run(params, last_file):
    """The folder of a finished run with exactly these settings, or None.
    `last_file` is the file that training writes last."""
    wanted = json.loads(json.dumps(params))  # a tuple becomes a list
    for folder in sorted(runs.MODELS.glob("*")):
        if not (folder / runs.PARAMS_FILE).is_file() \
                or not (folder / last_file).is_file():
            continue
        found = json.loads((folder / runs.PARAMS_FILE).read_text())
        # Graph runs also note the name of their copy of the picture
        found["target"].pop("image", None)
        if found == wanted:
            return folder
    return None


def sobel_run(message_weight, alive_mask):
    """The run folder of a Sobel model with these settings."""
    params = copy.deepcopy(sobel_train.PARAMS)
    params["model"].update(alive_mask=alive_mask, sparsity=True)
    params["training"]["message_weight"] = message_weight

    folder = find_finished_run(params, "growth_and_stability.gif")
    if folder is None:
        print(f"training sobel, message weight {message_weight}, "
              f"alive mask {alive_mask}", flush=True)
        folder = sobel_train.train(params, sobel_train.IMAGE_PATH,
                                   sobel_train.DEVICE)
    return folder


def graph_run(message_weight):
    """The run folder of a graph model with these settings."""
    params = copy.deepcopy(graph_train.PARAMS)
    params["training"]["message_weight"] = message_weight

    folder = find_finished_run(params, "regeneration.png")
    if folder is None:
        print(f"training graph, message weight {message_weight}", flush=True)
        folder = train_and_save(params, graph_train.IMAGE_PATH,
                                graph_train.DEVICE).folder
    return folder


# ----------------------------------------------------------------------
# Growing a trained model until it has converged
# ----------------------------------------------------------------------

@torch.no_grad()
def converged_sobel(folder):
    """Returns (picture of the first sample, loss, message share). The share
    counts the messages of living cells only."""
    model, target, _ = saving.load(folder)
    height, width = target.shape[1:]
    seed = data.make_seed(SAMPLES, height, width, target.device, model)

    torch.manual_seed(TEST_SEED)
    state, _, _ = model.rollout(seed, CONVERGED_STEPS)
    _, _, share = model.rollout(state, MEASURE_STEPS)

    picture = data.to_rgb(state)[0].permute(1, 2, 0).cpu()
    loss = data.picture_loss(state, target).mean().item()
    return picture, loss, share.mean().item()


@torch.no_grad()
def converged_graph(folder):
    """Returns (picture of the first sample, loss, message share). The share
    counts the messages of all cells."""
    run = runs.load_run(folder)

    torch.manual_seed(TEST_SEED)
    state, _, _ = run.model.rollout(run.graph, run.make_seed(SAMPLES),
                                    CONVERGED_STEPS)
    _, used, possible = run.model.rollout(run.graph, state, MEASURE_STEPS)

    picture = as_image(run.graph, state[0, :, :run.graded])
    loss = graph_picture_loss(state, run.target).mean().item()
    return picture, loss, (used / possible).mean().item()


# ----------------------------------------------------------------------
# The figures
# ----------------------------------------------------------------------

def draw_grid(rows, row_labels, title, path):
    """One panel per model. `rows` is a list of rows, and each row holds one
    (picture, loss, message share) per message weight."""
    columns = len(MESSAGE_WEIGHTS)
    fig, axes = plt.subplots(len(rows), columns, squeeze=False,
                             figsize=(2.6 * columns, 3.2 * len(rows) + 0.7),
                             layout="constrained")
    for row, row_axes, label in zip(rows, axes, row_labels):
        row_axes[0].set_ylabel(label, fontsize=12)
        for ax, weight, (picture, loss, share) in zip(row_axes,
                                                      MESSAGE_WEIGHTS, row):
            ax.imshow(picture.nan_to_num())
            ax.set_title(f"message weight {weight:g}\n"
                         f"loss {loss:.4f}\nmessages {share:.0%}",
                         fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=12)

    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}", flush=True)


def sweep_sobel():
    rows = [[converged_sobel(sobel_run(weight, alive_mask))
             for weight in MESSAGE_WEIGHTS]
            for alive_mask in (True, False)]
    draw_grid(rows, ["alive mask on", "alive mask off"],
              f"Sobel model after {CONVERGED_STEPS} steps from the seed\n"
              "(messages = share of living cells' messages that get through)",
              FIGURES / "message_cost_sobel.png")


def sweep_graph():
    row = [converged_graph(graph_run(weight)) for weight in MESSAGE_WEIGHTS]
    draw_grid([row], [""],
              f"Graph model after {CONVERGED_STEPS} steps from the seed\n"
              "(messages = share of all cells' messages that get through)",
              FIGURES / "message_cost_graph.png")


if __name__ == "__main__":
    chosen = sys.argv[1:] or ["sobel", "graph"]
    for name in chosen:
        if name not in ("sobel", "graph"):
            sys.exit(f"unknown model {name!r}: use 'sobel', 'graph' or both")
    if "sobel" in chosen:
        sweep_sobel()
    if "graph" in chosen:
        sweep_graph()
