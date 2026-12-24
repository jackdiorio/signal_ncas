"""
train.py -- train the canonical Growing NCA.

HOW IT IS USED
    Edit the settings below, then run this from the repository folder:

        python -u src/sobel/train.py

    Every run gets its own folder, models/<time>_sobel/ (see saving.py).

The model is the paper's. The training regime follows the graph model's
(larger batch and pool, cosine schedule, late damage, best checkpoint kept),
on top of the paper's "Regenerating" experiment. The two switches that are
ours to study are ALIVE_MASK and SPARSITY.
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
# trained, while 0.003 and 0.01 often blew up.
MESSAGE_WEIGHT = 0.001
RAMP_ITERATIONS = 1500  # the message cost grows from 0 over these
# Loss cost of values straying outside -2..2 (ours). It only acts in
# training, and makes blow-ups rarer. 0 = off.
OVERFLOW_WEIGHT = 1.0

# "growing", "persistent" or "regenerating", as in the paper
EXPERIMENT = "regenerating"

# Training regime (as for the graph model)
# The batch is twice the paper's 8, not the graph model's 32: this grid has
# five times as many cells, so 32 would cost far more time and memory.
ITERATIONS = 8000
BATCH_SIZE = 16  # rollouts per update
# The batch is pushed through in pieces of this size, and their gradients
# are added up. Same update, half the memory. Lower it if the GPU runs out
# of memory (8 needs about 6 GB).
CHUNK_SIZE = 8
POOL_SIZE = 2048
SEED_COUNT = 2  # worst samples of each batch replaced by the seed
DAMAGE_COUNT = 6  # best samples damaged per batch ("regenerating" only)
DAMAGE_START = 1500  # no damage before this iteration
LEARNING_RATE = 2e-3  # Adam, cosine schedule down to 0
MIN_STEPS, MAX_STEPS = 64, 96
SAVE_EVERY = 100  # validate (and maybe save) this often
MAX_BLOW_UPS = 50  # give up after this many skipped updates in a row

# Validation: always with the same dice, so that checkpoints can be compared
VALIDATION_BATCH = 8
VALIDATION_STEPS = 96
HEALING_STEPS = 96
VALIDATION_SEED = 999

# As in the paper
IMAGE_PATH = runs.ROOT / "lizard-target.png"
TARGET_SIZE = 40
TARGET_PADDING = 16
CHANNELS = 16
HIDDEN = 128
FIRE_RATE = 0.5
RANDOM_SEED = 0
DEVICE = runs.default_device()


@torch.no_grad()
def validate(model, target, seed, settings):
    """Grow from the seed, then damage and heal. Returns (loss when grown,
    loss after healing, share of messages used while growing)."""
    # fork_rng: the fixed dice used here leave training's dice untouched
    with torch.random.fork_rng():
        torch.manual_seed(VALIDATION_SEED)
        state = seed.repeat(VALIDATION_BATCH, 1, 1, 1)
        state, used, possible = model.rollout(state, VALIDATION_STEPS)
        grown = data.picture_loss(state, target).mean().item()
        share = (used.sum() / possible.sum().clamp(min=1)).item()

        state = data.damage(state)
        state, _, _ = model.rollout(state, HEALING_STEPS)
        healed = data.picture_loss(state, target).mean().item()
    return grown, healed, share


def backward_in_chunks(model, target, state, steps, message_cost, settings):
    """Run the batch a piece at a time and add up the gradients.

    Returns (final states, picture error, message share), or None as soon
    as a piece blows up."""
    finals, picture_total, share_total = [], 0.0, 0.0

    for chunk in state.split(settings["chunk_size"]):
        # How much of the whole batch this piece is
        portion = len(chunk) / len(state)

        # Note how far outside -2..2 the values stray, after every step
        overflows = []

        def measure_overflow(now):
            overflows.append((now - now.clamp(-2, 2)).abs().mean())

        chunk, used, possible = model.rollout(chunk, steps,
                                              on_step=measure_overflow)

        picture = data.picture_loss(chunk, target).mean()
        share = (used / possible.clamp(min=1)).mean()
        loss = (picture + message_cost * share
                + settings["overflow_weight"] * torch.stack(overflows).mean())
        if not torch.isfinite(loss):
            return None

        (loss * portion).backward()
        finals.append(chunk.detach())
        picture_total += picture.item() * portion
        share_total += share.item() * portion

    return torch.cat(finals), picture_total, share_total


def train(params, image_path, device, models=runs.MODELS):
    """Train one model with the settings in `params` and save it in a new
    folder. Returns that folder. The saved model is the best checkpoint."""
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, settings["iterations"])
    pool = seed.repeat(settings["pool_size"], 1, 1, 1)
    history = {"loss": [], "share": [], "validation": []}
    best_score = float("inf")
    blow_ups_in_a_row = 0
    print(f"run folder {folder}\ndevice {device}", flush=True)

    for it in range(settings["iterations"]):
        # 1. Take a batch from the pool, worst first. The worst are replaced
        #    by fresh seeds and, later in training, the best are damaged.
        if use_pool:
            picked = np.random.choice(len(pool), settings["batch_size"],
                                      replace=False)
            state = pool[picked].clone()
            order = data.picture_loss(state, target).argsort(descending=True)
            state = state[order]
            state[:settings["seed_count"]] = seed
            if damage_count > 0 and it >= settings["damage_start"]:
                state[-damage_count:] = data.damage(state[-damage_count:])
        else:
            state = seed.repeat(settings["batch_size"], 1, 1, 1)

        # 2. Run the automaton for a random number of steps, and collect the
        #    gradient of: picture error + price of the messages + overflow
        steps = int(np.random.randint(settings["min_steps"],
                                      settings["max_steps"] + 1))
        ramp = min(1.0, it / max(settings["ramp_iterations"], 1))
        optimizer.zero_grad()
        result = backward_in_chunks(model, target, state, steps,
                                    message_weight * ramp, settings)

        # Never let NaN or infinity reach the weights: if a rollout blew up,
        # throw it away and put fresh seeds back into the pool.
        if result is None or not all(torch.isfinite(p.grad).all()
                                     for p in model.parameters()):
            print(f"iteration {it + 1}: blew up, update skipped", flush=True)
            if use_pool:
                pool[picked] = seed
            scheduler.step()
            blow_ups_in_a_row += 1
            if blow_ups_in_a_row == settings["max_blow_ups"]:
                print("giving up: this run will not recover", flush=True)
                break
            continue
        blow_ups_in_a_row = 0
        state, picture, share = result

        # 3. Update, with each parameter's gradient scaled to length 1
        for p in model.parameters():
            p.grad /= p.grad.norm() + 1e-8
        optimizer.step()
        scheduler.step()

        # 4. The results go back into the pool
        if use_pool:
            pool[picked] = state

        history["loss"].append(picture)
        history["share"].append(share)

        # 5. Validate, and keep the best weights
        if (it + 1) % settings["save_every"] != 0 \
                and it + 1 != settings["iterations"]:
            continue
        grown, healed, val_share = validate(model, target, seed, settings)
        score = grown + healed + message_weight * val_share
        history["validation"].append(dict(iteration=it + 1, loss=grown,
                                          healed_loss=healed,
                                          share=val_share))
        print(f"iteration {it + 1}: loss {grown:.5f}, healed loss "
              f"{healed:.5f}, message share {val_share:.3f}", flush=True)
        # A checkpoint only counts once damage and the full message cost are
        # both part of training (or at the very end of a short run)
        settled = it + 1 >= max(settings["damage_start"],
                                settings["ramp_iterations"])
        nothing_saved = not (folder / runs.MODEL_FILE).exists()
        if (settled and score < best_score) or nothing_saved:
            if settled:
                best_score = score
            torch.save(model.state_dict(), folder / runs.MODEL_FILE)
        (folder / "history.json").write_text(json.dumps(history))

    # Draw the figures with the saved (best) weights
    (folder / "history.json").write_text(json.dumps(history))
    if (folder / runs.MODEL_FILE).exists():
        model.load_state_dict(torch.load(folder / runs.MODEL_FILE,
                                         map_location=device,
                                         weights_only=True))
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
                  batch_size=BATCH_SIZE, chunk_size=CHUNK_SIZE,
                  pool_size=POOL_SIZE, seed_count=SEED_COUNT,
                  damage_count=DAMAGE_COUNT, damage_start=DAMAGE_START,
                  overflow_weight=OVERFLOW_WEIGHT,
                  max_blow_ups=MAX_BLOW_UPS, min_steps=MIN_STEPS,
                  max_steps=MAX_STEPS, learning_rate=LEARNING_RATE,
                  message_weight=MESSAGE_WEIGHT,
                  ramp_iterations=RAMP_ITERATIONS, save_every=SAVE_EVERY),
    random_seed=RANDOM_SEED,
)

if __name__ == "__main__":
    train(PARAMS, IMAGE_PATH, DEVICE)
