"""
registry.py -- every kind of model, by name.

A run folder stores the name in params.json ("architecture"), which is how
the experiments know which class to rebuild. To add a model:
    1. make src/<name>/ with model.py and train.py,
    2. add one line below.

A model class is built from the "model" settings in params.json, and needs
step(graph, state) and rollout(graph, state, steps, on_step), both returning
(state, messages used, messages possible).
"""

from graph_isotropic.model import SignalNCA

ARCHITECTURES = {
    "graph_isotropic": SignalNCA,
}
