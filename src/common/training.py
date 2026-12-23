"""
training.py -- the training loop.

HOW IT IS USED
    Never run directly. train_run.py calls train() once, right after it has
    started a run (see runs.py). No setting is chosen here: the two
    dictionaries below come from the settings in the model's train.py, and the best
    weights are saved into the run folder as model.pt while training goes on.

    training    iterations, batch, pool_size, seed_count, min_steps,
                max_steps, learning_rate, message_weight, ramp_iterations,
                damage_count, damage_radius, damage_start, regen_weight
    validation  every, steps, batch, seed, regen_radius, regen_steps
"""

import numpy as np
import torch

from common.damage import damage
from common.evaluate import picture_loss, validate, validate_regeneration


def train(graph, model, target, make_seed, training, validation, checkpoint):
    """Train `model`, then load the best weights back into it.

    loss = picture error after the last step
           + message_weight * ramp * (messages used / messages possible)

    The ramp grows from 0 to 1 over training["ramp_iterations"], so the
    picture is learned first.

    Seeds: in every batch the training["seed_count"] states with the worst
    picture are swapped for a fresh seed, so the model keeps practising
    growth from the start and does not forget it. Keep seed_count in step
    with batch (for example 1 in 8, or 4 in 32).

    Damage: from iteration training["damage_start"] on, a disc is wiped out
    of the training["damage_count"] most finished states of every batch
    (see damage.py), and the model has to heal them. They go back into
    the pool, so it fills with healed states too.

    The best weights are the ones with the lowest validation
        loss + regen_weight * regeneration loss + message_weight * share;
    they are saved to `checkpoint`. Set regen_weight to 0 to pick on the
    plain validation loss. Returns the history {iteration, loss,
    regen_loss, share}."""
    if training["seed_count"] > training["batch"]:
        raise ValueError(f"seed_count ({training['seed_count']}) cannot be "
                         f"more than batch ({training['batch']})")
    weight = training["message_weight"]
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=training["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, training["iterations"])
    pool = make_seed(training["pool_size"])
    history = {"iteration": [], "loss": [], "regen_loss": [], "share": []}
    best_value, best_weights = float("inf"), None

    for it in range(training["iterations"]):
        # 1. A batch from the pool; its worst states are swapped for seeds.
        pick = torch.randperm(training["pool_size"],
                              device=graph.device)[:training["batch"]]
        state = pool[pick].clone()
        worst = picture_loss(state, target).argsort(descending=True)[
            :training["seed_count"]]
        state[worst] = make_seed(len(worst))

        # 1b. Damage the most finished states of the batch.
        if it >= training["damage_start"] and training["damage_count"] > 0:
            finished = picture_loss(state, target).argsort()[
                :training["damage_count"]]
            state[finished] = damage(graph, state[finished],
                                     *training["damage_radius"])

        # 2. Roll out for a random number of steps.
        steps = int(np.random.randint(training["min_steps"],
                                      training["max_steps"] + 1))
        state, used, possible = model.rollout(graph, state, steps)

        # 3. Picture error plus the (ramped) cost of the messages.
        ramp = min(1.0, it / max(training["ramp_iterations"], 1))
        share = used / possible.clamp(min=1)
        loss = (picture_loss(state, target) + weight * ramp * share).mean()

        if not torch.isfinite(loss):  # never let NaN reach the weights
            pool[pick] = make_seed(len(pick))
            scheduler.step()
            continue

        # 4. Update (each parameter's gradient gets length 1).
        optimizer.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.grad /= p.grad.norm() + 1e-8
        optimizer.step()
        scheduler.step()

        # 5. The outputs go back into the pool.
        pool[pick] = state.detach()

        # 6. Validate, and keep the best weights.
        if (it + 1) % validation["every"] != 0:
            continue
        val_loss, val_share = validate(graph, model, target, make_seed,
                                       validation)
        regen_loss = validate_regeneration(graph, model, target, make_seed,
                                           validation)
        values = (it + 1, val_loss, regen_loss, val_share)
        for key, value in zip(history, values):
            history[key].append(value)
        print(f"iteration {it + 1}: validation loss {val_loss:.4f}, "
              f"regeneration loss {regen_loss:.4f}, "
              f"message share {val_share:.3f}", flush=True)
        objective = (val_loss + training["regen_weight"] * regen_loss
                     + weight * val_share)
        if objective < best_value:
            best_value = objective
            best_weights = {k: v.clone() for k, v in
                            model.state_dict().items()}
            torch.save(best_weights, checkpoint)

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return history
