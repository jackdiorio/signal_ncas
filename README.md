# Signal NCA

For explanation and demonstration, visit jackdiorio.com/research/signal-nca

## Workflow

1. Install dependencies via `uv` or `venv`, sorry, no requirements.txt file yet

2. Edit the settings in a model's `train.py` and run it, for example
   `python -u src/graph_isotropic/train.py`. It will create a timestamped
   output in `models/`

3. Run an experiment on some model dir by picking a script within
   `experiments/`, for example `python experiments/demo.py models/<run>`

## Layout

- `src/<model>/` one folder per model: `model.py` and `train.py` (settings)
  - `graph_isotropic/` the graph NCA with a signal channel
  - `sobel/` the canonical Growing NCA (lattice, Sobel filters), with
    `ALIVE_MASK`, `SPARSITY` and `ONE_MEANS_TALKING` switches in its
    `train.py`. Its runs are loaded with `sobel/saving.py`. In
    `experiments/`, `redraw_sobel.py` is for this model, and
    `message_cost_sweep.py` is for both
- `src/registry.py` the list of models, so a saved run can be rebuilt
- `src/common/` shared by all models
  - `graph.py`, `target.py`, `damage.py`, `evaluate.py`
  - `training.py` the training loop
  - `train_run.py` start a run folder, train, draw the figures
  - `runs.py` saves and reloads run folders
  - `plots.py` all plotting code
  - `infotheory.py` PID and Phi-ID information theory math
- `experiments/` scripts that load a saved run and test it
- `models/` saved runs (not committed)
- `lizard-target.png` is a target RGB image. To train on a different image,
  put it next to it and edit the settings in the model's `train.py`
