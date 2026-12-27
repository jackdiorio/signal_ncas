"""Train several Sobel models, one after another."""
import copy
import sys

sys.path.insert(0, "src")

from sobel import train as sobel_train

# Each entry lists only the model and training settings that differ from train.py
RUNS = [
    dict(model=dict(alive_mask=True, sparsity=True),
         training=dict(message_weight=0.01)),
    dict(model=dict(alive_mask=True, sparsity=True),
        training=dict(message_weight=0.03)),
    dict(model=dict(alive_mask=False, sparsity=True),
        training=dict(message_weight=0.01)),
    dict(model=dict(alive_mask=False, sparsity=True),
        training=dict(message_weight=0.03)),
]

for changes in RUNS:
    # Start from a fresh copy of the settings every time
    settings = copy.deepcopy(sobel_train.PARAMS)
    settings["model"].update(changes["model"])
    settings["training"].update(changes["training"])

    print("starting run with", changes, flush=True)
    sobel_train.train(settings, sobel_train.IMAGE_PATH, sobel_train.DEVICE)
