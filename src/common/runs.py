"""
runs.py -- where a trained model lives on disk, and how to get it back.

HOW IT IS USED
    Never run directly. It is the glue between the two steps of the workflow:

    1. A model's train.py (src/<model>/) trains it. It calls start_run(), which makes a new
       folder and writes the settings into it, trains, and saves the figures.
    2. Every script in experiments/ takes one of those folders on the command
       line and calls load_run() to rebuild the graph, the target and the
       trained model from the settings in it. No setting is ever typed twice.

A RUN FOLDER
    models/<YYYY-MM-DD_HH-MM-SS>_<architecture>/

        params.json        every setting the run was built with (see below)
        target.png         a copy of the target picture, so the run stays
                           complete even if the original file changes
        model.pt           the best weights found, saved while training
        training.png       figures from the end of training
        snapshots.png
        regeneration.png
        experiments/       whatever the scripts in experiments/ write

PARAMS.JSON
    architecture which model, see src/registry.py
    target       name ("image" or "smiley"), image (file in the run folder,
                 or null), background
    graph        grid
    model        channels, hidden, update_prob
    seed         signal, points
    signal_means only in runs trained while the signal was flipped
                 ("removed": 1 meant silent). Such runs are converted
                 while loading (see load_run)
    training     the training settings (see the model's train.py)
    validation   the validation settings (see the model's train.py)
    figures      snapshot_steps, regen_steps
    random_seed

    The device (cpu or cuda) is not saved: it belongs to the machine, not to
    the model. A model trained on a GPU loads fine on a CPU.
"""

import argparse
import json
import shutil
from datetime import datetime
from functools import partial
from pathlib import Path

import torch

import registry
from common.graph import Graph, make_lattice
from common.target import load_target, make_seed

# The repository folder: this file is in src/common/.
ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"  # every run folder lives in here
PARAMS_FILE = "params.json"
MODEL_FILE = "model.pt"


def default_device():
    """The GPU if there is one, otherwise the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


class Run:
    """A run folder, opened: the settings and everything built from them.

      folder      the run folder (a Path)
      params      the settings, as a dictionary (the contents of params.json)
      device      where the tensors live
      graph       the lattice of cells and messages
      target      the picture to grow, shape (nodes, graded channels)
      graded      how many picture channels are graded (3 colour, 1 smiley)
      make_seed   make_seed(batch) gives the starting states
      model       the NCA. Freshly initialised after start_run(), trained
                  after load_run()
    """

    def __init__(self, folder, params, device):
        self.folder = Path(folder)
        self.params = params
        self.device = device

        grid = params["graph"]["grid"]
        self.graph = Graph(make_lattice(grid), grid, device)

        # The target is always read from the copy inside the run folder, so
        # a new run and a reloaded run are built in exactly the same way.
        target = params["target"]
        image = target["image"]
        self.target = load_target(
            self.graph, target["name"],
            self.folder / image if image else None, target["background"])
        self.graded = self.target.shape[-1]

        # The picture channels come first and the signal is last.
        channels = params["model"]["channels"]
        if channels < self.graded + 1:
            raise ValueError(
                f"channels = {channels}, but the {target['name']} target "
                f"needs {self.graded} picture channels and one signal channel")

        seed = params["seed"]
        self.make_seed = partial(make_seed, self.graph, channels,
                                 seed["signal"], seed["points"])

        # Runs made before there was more than one model have no name.
        architecture = params.get("architecture", "graph_isotropic")
        model_class = registry.ARCHITECTURES[architecture]
        self.model = model_class(**params["model"]).to(device)


def start_run(params, image_path, device, models=MODELS):
    """Begin a new run: make its folder, save the settings and the target
    picture in it, and return the Run, ready to be trained.

    `params` is a dictionary like the one described at the top of this file,
    except that target["image"] is left out: `image_path` is the picture to
    copy in (ignored for the "smiley" target). The folder is named after the
    time this is called."""
    folder = _new_folder(models, params["architecture"])

    # Go through JSON once, so that what is trained now is exactly what a
    # later load_run() will read back (a tuple comes back as a list, say).
    params = json.loads(json.dumps(params))

    if params["target"]["name"] == "image":
        copy = "target" + Path(image_path).suffix
        shutil.copy(image_path, folder / copy)
        params["target"]["image"] = copy
    else:
        params["target"]["image"] = None

    (folder / PARAMS_FILE).write_text(_to_json(params) + "\n")
    return Run(folder, params, device)


def load_run(path, device=None):
    """Open a finished run: rebuild everything from params.json and load the
    trained weights into the model.

    `path` is a run folder, or just its name if it is inside models/."""
    folder = find_run_folder(path)
    params = json.loads((folder / PARAMS_FILE).read_text())

    # For a short while 1 meant "silent". Turn the settings of those runs
    # back round, so that 1 means "talking" again.
    flipped = params.get("signal_means") == "removed"
    if flipped:
        del params["signal_means"]
        params["seed"]["signal"] = 1 - params["seed"]["signal"]

    run = Run(folder, params, device or default_device())

    weights = torch.load(folder / MODEL_FILE, map_location=run.device,
                         weights_only=True)
    if flipped:
        _flip_signal(weights, params["model"]["channels"])
        print("note: this run was trained with the signal flipped; "
              "converted while loading (its files are unchanged)")
    run.model.load_state_dict(weights)
    run.model.eval()
    return run


def _flip_signal(weights, channels):
    """Rewrite the weights of a model trained with signal = chance to be
    REMOVED, so that it behaves the same with signal = chance to ARRIVE."""
    # Input side. The old network multiplied its own signal s by a column w.
    # Now s = 1 - new_signal, and w * s = w - w * new_signal.
    own_signal = channels - 1
    column = weights["M.0.weight"][:, own_signal]
    weights["M.0.bias"] += column
    column *= -1
    # Output side. The signal's change is added in logit space, and
    # logit(1 - p) = -logit(p), so the change flips its sign.
    weights["M.4.weight"][-1] *= -1
    weights["M.4.bias"][-1] *= -1


def find_run_folder(path, models=MODELS):
    """The run folder a user means by `path`. Either the folder itself, or a
    name inside models/. If neither is a run, say what runs there are."""
    for folder in (Path(path), models / path):
        if (folder / PARAMS_FILE).is_file():
            return folder

    found = sorted(p.name for p in models.glob("*") if p.is_dir()) \
        if models.is_dir() else []
    raise FileNotFoundError(
        f"{path} is not a run folder (no {PARAMS_FILE} in it). "
        f"Runs in {models}: {', '.join(found) if found else 'none yet'}")


def argument_parser(description):
    """The command line every script in experiments/ starts from: one
    argument, the run folder. A script adds its own options to the parser
    it gets back, then calls parser.parse_args()."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "run", help="a run folder, for example models/2026-12-18_13-30-00 "
                    "(or just the name of the folder inside models/)")
    return parser


def _new_folder(models, architecture):
    """Make models/<now>_<architecture>/ and return it. If one was already
    started in the same second, add -2, -3, ... so that nothing is ever
    overwritten."""
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    stamp = f"{now}_{architecture}"
    folder, count = models / stamp, 1
    while folder.exists():
        count += 1
        folder = models / f"{stamp}-{count}"
    folder.mkdir(parents=True)
    return folder


def _to_json(value, indent=0):
    """The settings as JSON text that is easy to read: every dictionary key
    on its own line, but a short list (like a seed point) kept on one line.
    json.dumps(indent=2) would put each number of every list on its own
    line. Reading the text back with json.loads gives the same settings."""
    line = json.dumps(value)
    if not value or (not isinstance(value, dict)
                     and len(line) + indent <= 78):
        return line  # empty, or a list short enough to stay on one line

    inner = " " * (indent + 2)
    if isinstance(value, dict):
        items = [f"{inner}{json.dumps(key)}: {_to_json(item, indent + 2)}"
                 for key, item in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    items = [inner + _to_json(item, indent + 2) for item in value]
    return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"
