# Signal NCA

For explanation and demonstration, visit jackdiorio.com/research/signal-nca

## Workflow

1. Install dependencies via `uv` or `venv`, sorry, no requirements.txt file yet

2. Edit settings in `sandbox.py` and run with `python -u sandbox.py`. It will create a timestamped output in `models/`

3. Run an experiment on some timestamped model dir by picking a script within `experiments/`

## Files

- `Sandbox.py` is the main driver file to be run
- `setup.py` holds important model definitions
- `training.py` is the training loop
- `runs.py` is a utility to be called by an experiment file
- `plots.py` is a utility files which holds all plotting code
- `infotheory.py` holds PID and Phi-ID information theory math. Used by some experiments
- `lizard-target.png` is a target RGB image. To train the NCA on a different image, put it next to `sandbox.py` and edit the settings within `sandbox.py`
