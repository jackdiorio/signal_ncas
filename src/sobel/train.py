"""
train.py -- train the canonical Growing NCA.

HOW IT IS USED
    Edit the settings below, then run this from the repository folder:

        python -u src/sobel/train.py

    Every run gets its own folder, models/<time>_sobel/ (see saving.py).

The defaults are the paper's "Regenerating" experiment. The two switches
that are ours to study are ALIVE_MASK and SPARSITY.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

# The shared code is in src/, one folder up from here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import runs
from sobel import data, figures, saving
from sobel.model import SobelCA

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

# Switches
ALIVE_MASK = True  # the paper's living-cell mask
SPARSITY = True  # the last channel switches neighbour connections off
DROPPED = "center"  # or "zero", see model.py. Only matters with SPARSITY
MUTE_EMPTY = True  # dead and damaged cells are silent (needs SPARSITY)
# Loss cost of the share of messages used (ours). In small test runs 0.001
# trained, while 0.01 blew up.
MESSAGE_WEIGHT = 0.001
RAMP_ITERATIONS = 2000  # the message cost grows from 0 over these

# "growing", "persistent" or "regenerating", as in the paper
EXPERIMENT = "regenerating"

# Everything below is as in the paper
IMAGE_PATH = runs.ROOT / "lizard-target.png"
TARGET_SIZE = 40
TARGET_PADDING = 16
CHANNELS = 16
HIDDEN = 128
FIRE_RATE = 0.5
ITERATIONS = 8000
BATCH_SIZE = 8
POOL_SIZE = 1024
DAMAGE_COUNT = 3  # samples damaged per batch ("regenerating" only)
MIN_STEPS, MAX_STEPS = 64, 96
LEARNING_RATE = 2e-3  # divided by 10 at iteration 2000
RANDOM_SEED = 0
SAVE_EVERY = 100
DEVICE = runs.default_device()


def train(params, image_path, device, models=runs.MODELS):
    """Train one model with the settings in `params` and save it in a new
    folder. Returns that folder."""
    settings = params["training"]
    torch.manual_seed(params["random_seed"])
    np.random.seed(params["random_seed"])

    folder = saving.new_run_folder(params, image_path, models)
    model = SobelCA(**params["model"]).to(device)
    target = data.load_target(image_path, **params["target"]).to(device)
    height, width = target.shape[1:]
    seed = data.make_seed(1, model.channels, height, width, device,
                          model.sparsity)

    use_pool = settings["experiment"] != "growing"
    damage_count = (settings["damage_count"]
                    if settings["experiment"] == "regenerating" else 0)
    # Without the sparsity channel there are no messages to save
    message_weight = settings["message_weight"] if model.sparsity else 0.0

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=settings["learning_rate"], eps=1e-7)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [2000], 0.1)
    pool = seed.repeat(settings["pool_size"], 1, 1, 1)
    history = {"loss": [], "share": []}
    print(f"run folder {folder}\ndevice {device}", flush=True)

    for it in range(settings["iterations"]):
        # 1. Take a batch from the pool, worst first. The worst is replaced
        #    by a fresh seed and the best ones are damaged.
        if use_pool:
            picked = np.random.choice(len(pool), settings["batch_size"],
                                      replace=False)
            state = pool[picked].clone()
            order = data.picture_loss(state, target).argsort(descending=True)
            state = state[order]
            state[:1] = seed
            if damage_count > 0:
                state[-damage_count:] = data.damage(state[-damage_count:])
        else:
            state = seed.repeat(settings["batch_size"], 1, 1, 1)

        # 2. Run the automaton for a random number of steps
        steps = int(np.random.randint(settings["min_steps"],
                                      settings["max_steps"]))
        state, used, possible = model.rollout(state, steps)

        # 3. Picture error, plus the price of the messages
        picture = data.picture_loss(state, target).mean()
        share = (used / possible.clamp(min=1)).mean()
        ramp = min(1.0, it / max(settings["ramp_iterations"], 1))
        loss = picture + message_weight * ramp * share

        # 4. Update, with each parameter's gradient scaled to length 1
        optimizer.zero_grad()
        loss.backward()
        # Never let NaN or infinity reach the weights: if a rollout blew up,
        # throw it away and put fresh seeds back into the pool.
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()) \
                or not torch.isfinite(loss):
            print(f"iteration {it + 1}: blew up, update skipped", flush=True)
            if use_pool:
                pool[picked] = seed
            scheduler.step()
            continue
        for p in model.parameters():
            p.grad /= p.grad.norm() + 1e-8
        optimizer.step()
        scheduler.step()

        # 5. The results go back into the pool
        if use_pool:
            pool[picked] = state.detach()

        history["loss"].append(picture.item())
        history["share"].append(share.item())
        if (it + 1) % settings["save_every"] == 0 \
                or it + 1 == settings["iterations"]:
            torch.save(model.state_dict(), folder / runs.MODEL_FILE)
            (folder / "history.json").write_text(json.dumps(history))
            print(f"iteration {it + 1}: loss {picture.item():.5f}, "
                  f"message share {share.item():.3f}", flush=True)

    figures.plot_history(history, folder / "training.png")
    figures.plot_growth_and_healing(model, target, seed, folder / "growth.png")
    print(f"Done. Run saved in {folder}")
    return folder


PARAMS = dict(
    architecture="sobel",
    target=dict(size=TARGET_SIZE, padding=TARGET_PADDING),
    model=dict(channels=CHANNELS, hidden=HIDDEN, fire_rate=FIRE_RATE,
               alive_mask=ALIVE_MASK, sparsity=SPARSITY, dropped=DROPPED,
               mute_empty=MUTE_EMPTY),
    training=dict(experiment=EXPERIMENT, iterations=ITERATIONS,
                  batch_size=BATCH_SIZE, pool_size=POOL_SIZE,
                  damage_count=DAMAGE_COUNT, min_steps=MIN_STEPS,
                  max_steps=MAX_STEPS, learning_rate=LEARNING_RATE,
                  message_weight=MESSAGE_WEIGHT,
                  ramp_iterations=RAMP_ITERATIONS, save_every=SAVE_EVERY),
    random_seed=RANDOM_SEED,
)

if __name__ == "__main__":
    train(PARAMS, IMAGE_PATH, DEVICE)
