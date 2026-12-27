"""
redraw_sobel.py -- draw the figures of finished sobel runs again, without
training. Use it after the plotting code in src/sobel/figures.py has changed.

HOW IT IS USED (from the repository folder)

    Every sobel run in models/:
        python experiments/redraw_sobel.py

    Only some runs:
        python experiments/redraw_sobel.py models/<run> models/<other run>

It replaces training.png, growth.png and growth_and_stability.gif in each run
folder. The trained weights and the saved numbers are only read. Runs that
cannot be drawn (unfinished, or made by an older version of the model) are
skipped, and the reason is printed.
"""

import json
import sys
from pathlib import Path

import torch

# The shared code is in src/, one folder up from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import runs
from sobel import data, figures, saving


def redraw(folder):
    """Load one run and draw all of its figures again."""
    history = json.loads((folder / "history.json").read_text())
    model, target, params = saving.load(folder)

    height, width = target.shape[1:]
    seed = data.make_seed(1, height, width, target.device, model)

    # Fixed dice, so that drawing twice gives the same pictures
    torch.manual_seed(params["random_seed"])
    figures.draw_all(model, target, seed, history, folder)


def main():
    if len(sys.argv) > 1:
        folders = [runs.find_run_folder(name) for name in sys.argv[1:]]
    else:
        folders = sorted(runs.MODELS.glob("*_sobel*"))
    if not folders:
        print(f"no sobel runs found in {runs.MODELS}")

    for folder in folders:
        try:
            redraw(folder)
            print(f"redrawn  {folder.name}", flush=True)
        except Exception as problem:  # one bad run should not stop the rest
            print(f"SKIPPED  {folder.name}: {problem}", flush=True)


if __name__ == "__main__":
    main()
