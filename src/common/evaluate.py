"""
evaluate.py -- how a model is judged. It works with any model that has a
rollout(graph, state, steps) method.
"""

import torch

from common.damage import damage


# ----------------------------------------------------------------------
# Loss and validation
# ----------------------------------------------------------------------

def picture_loss(state, target):
    """Squared error of the picture channels (the first target.shape[-1]
    channels of the state) against the target, averaged over the cells and
    the channels: one number per sample."""
    graded = target.shape[-1]
    return ((state[..., :graded] - target) ** 2).mean(dim=(1, 2))


def fork_rng(device):
    """Run a block with fixed dice and leave the random state of training
    untouched afterwards."""
    return torch.random.fork_rng(devices=[device] if "cuda" in str(device)
                                 else [])


@torch.no_grad()
def validate(graph, model, target, make_seed, validation):
    """(loss, message share) from the seed after validation["steps"] steps,
    averaged over validation["batch"] rollouts. Same dice every call."""
    with fork_rng(graph.device):
        torch.manual_seed(validation["seed"])
        state, used, possible = model.rollout(
            graph, make_seed(validation["batch"]), validation["steps"])
    return (picture_loss(state, target).mean().item(),
            (used / possible.clamp(min=1)).mean().item())


@torch.no_grad()
def validate_regeneration(graph, model, target, make_seed, validation):
    """How well the model heals: grow the picture for validation["steps"]
    steps, wipe a disc of validation["regen_radius"] cells out of it (at a
    random place, the same every call), run validation["regen_steps"] more
    steps and return the loss. Averaged over validation["batch"] rollouts."""
    radius = validation["regen_radius"]
    with fork_rng(graph.device):
        torch.manual_seed(validation["seed"])
        state, _, _ = model.rollout(
            graph, make_seed(validation["batch"]), validation["steps"])
        state = damage(graph, state, radius, radius)
        state, _, _ = model.rollout(graph, state, validation["regen_steps"])
    return picture_loss(state, target).mean().item()
