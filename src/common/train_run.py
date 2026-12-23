"""
train_run.py -- everything that happens after the settings are chosen: start
a run folder, train, and draw the figures. Every model's train.py ends here.
"""

import numpy as np
import torch

from common import plots, runs, training


def train_and_save(params, image_path, device):
    """Train one model with the settings in `params` and save it in a new
    folder inside models/. Returns the Run."""
    # Fix the randomness before the model is built, so its starting weights
    # are the same every time the random seed is the same.
    torch.manual_seed(params["random_seed"])
    np.random.seed(params["random_seed"])

    run = runs.start_run(params, image_path, device)
    print(f"run folder {run.folder}")
    print(f"device {device}: {run.graph.num_nodes} cells, "
          f"{len(run.graph.src)} messages", flush=True)

    # The settings are read back from the run, so what is trained is exactly
    # what params.json says. The best weights are saved while training.
    history = training.train(run.graph, run.model, run.target, run.make_seed,
                             run.params["training"], run.params["validation"],
                             run.folder / runs.MODEL_FILE)

    validation = run.params["validation"]
    figures = run.params["figures"]
    plots.plot_history(history, run.folder / "training.png")
    plots.plot_snapshots(run.graph, run.model, run.target, run.make_seed,
                         figures["snapshot_steps"], validation["seed"],
                         run.folder / "snapshots.png")
    plots.plot_regeneration(run.graph, run.model, run.target, run.make_seed,
                            validation["steps"], validation["regen_radius"],
                            figures["regen_steps"], validation["seed"],
                            run.folder / "regeneration.png")

    print(f"Done. Run saved in {run.folder}")
    print(f"Next: python experiments/demo.py {run.folder}")
    return run
