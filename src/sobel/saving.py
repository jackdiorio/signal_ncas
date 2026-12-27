"""
saving.py -- write a sobel run into models/ and load it back.

A RUN FOLDER
    models/<YYYY-MM-DD_HH-MM-SS>_sobel/
        params.json   every setting
        target.png    a copy of the target picture
        model.pt      the latest weights
        history.json  training loss at every iteration, and validation
        *.png, *.gif  figures

To use a trained model, for example in an experiment:
    model, target, params = load("models/<run folder>")
"""

import json
import shutil

import torch

from common import runs
from sobel import data
from sobel.model import SobelCA


def new_run_folder(params, image_path, models=runs.MODELS):
    """Make the folder and put the settings and the target picture in it."""
    folder = runs._new_folder(models, params["architecture"])
    shutil.copy(image_path, folder / "target.png")
    (folder / runs.PARAMS_FILE).write_text(runs._to_json(params) + "\n")
    return folder


def load(path, device=None):
    """Rebuild a trained model and its target from a run folder (or just its
    name inside models/). Returns (model, target, params)."""
    folder = runs.find_run_folder(path)
    params = json.loads((folder / runs.PARAMS_FILE).read_text())
    if params["architecture"] != "sobel":
        raise ValueError(f"{folder} holds a {params['architecture']} model")
    device = device or runs.default_device()

    model = SobelCA(**params["model"]).to(device)
    model.load_state_dict(torch.load(folder / runs.MODEL_FILE,
                                     map_location=device, weights_only=True))
    model.eval()

    target = data.load_target(folder / "target.png", **params["target"])
    return model, target.to(device), params
