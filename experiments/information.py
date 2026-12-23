"""
information.py -- EXPERIMENT: how much of what a cell does is redundant,
unique or synergistic information?

HOW IT IS USED
    STEP 2 of the workflow, after a model has been trained. Pass the
    run folder it made:

        python experiments/information.py models/<YYYY-MM-DD_HH-MM-SS>

    The model and its settings come from the run's params.json. It writes
    information.json (every number) and information.png (the figure) into
    the run folder, in experiments/. It does not change the run.

    It takes under a minute on a CPU with the default options. It does not
    need a GPU. Run `python src/common/infotheory.py` once if you have changed the
    maths; that checks the estimators against cases with known answers.

    Options (all optional; --help lists them)
      --phase steady|regen   look at the finished picture, or at the steps
                             right after a disc has been wiped out of it
      --redundancy imin|mmi  how redundancy is measured in the PID
      --bins 8               symbols per variable
      --updated-only         only count steps in which the cell updated
      and --steps --batch --burn-in --dice-seed --neighbours --region
      --baselines --alive-threshold --flat-tol --stats-seed

WHAT IT MEASURES
    Following Masumori et al. 2026 ("Structured Fluctuations and the
    Information Dynamics of Self-Maintenance in Growing Neural Cellular
    Automata"), two decompositions, both in bits. The maths and its
    guarantees are in src/common/infotheory.py; the short version of each is here.

    1. PID: where does a cell's next change come from?
       For each picture / hidden channel c of a cell, two sources
           S1 = the cell's own value of c at time t
           S2 = what its neighbours said about c at time t: the average of
                the surviving messages (--neighbours average), or the
                Laplacian the model actually receives (--neighbours
                laplacian, the average minus the cell's own value)
       and one target
           T  = the change of c in the step, c(t+1) - c(t).
       Partial Information Decomposition splits I(S1,S2 ; T) into
           redundancy   own state and neighbours both say the same thing
           unique_self  only the cell's own state says it
           unique_neighbours  only the neighbours say it: information that
                        really did arrive through the messages
           synergy      only the two TOGETHER say it (the cell needs to
                        compare itself with its surroundings)
       The signal channel is left out: it has no neighbour average.
       This is the paper's "spatial computation" analysis, with the cell's
       own state and its neighbours instead of the centre cell and two Sobel
       gradients, because that is what this model sees.

    2. PhiID: how does information survive a step, between pairs of
       channels?
       For every pair of channels (X, Y) of the same cell (the signal channel
       included, so you can see how the signal relates to the picture), look
       at the four numbers X(t), Y(t), X(t+1), Y(t+1). Integrated
       Information Decomposition splits I(X_t,Y_t ; X_t+1,Y_t+1) into 16
       parts. As in the paper only three are reported:
           redundancy (rtr)        both channels kept the same information
           unique ((xtx+yty)/2)    each channel keeps its own information
           synergy (sts)           information only the two together hold,
                                   before and after
       The full 16 are saved in information.json. See infotheory.py for
       what the names mean.

HOW THE NUMBERS ARE MADE
    1. The picture is grown from the seed for --burn-in steps (default: the
       run's validation steps, so a finished picture). With --phase regen a
       disc of the run's regen_radius is then wiped out.
    2. The next --steps steps are recorded for --batch rollouts, each with
       its own dice. For the PID the model's own perceive() is observed
       while it runs, so S2 is exactly what the cells received, whichever
       messages survived.
    3. Only cells of the organism are used (--region organism): those whose
       picture, when burn-in ends, is not the background colour. The
       background colour is the colour most cells of the target have.
    4. Every series (one channel of one cell in one rollout, all its time
       steps) is cut into --bins pieces of equal size ("quantile symbols",
       as in the paper), and every value is replaced by the number of its
       piece. A value and its successor are cut with the same edges.
    5. The symbols of all organism cells, steps and rollouts are pooled into
       one distribution, and the information is computed from it.

HOW THE NUMBERS ARE CORRECTED, AND HOW TO READ THEM
    A table of counts is only an estimate of the real distribution, and the
    information computed from it is biased upwards: noise looks like
    information. The paper does not correct this and neither does the
    maths in infotheory.py, so this script measures the bias instead. It
    repeats every calculation --baselines times on data in which the link
    under study is cut, and reports
           excess = raw - the mean of those baselines.
    The baselines are made by shifting one variable in TIME, which keeps its
    own dynamics and its own distribution and destroys only the link:
      * PID: the target (the change) is shifted against the two sources.
      * PhiID: channel Y (its value at t and at t+1 together) is shifted
        against channel X. This matters more than it looks: MMI redundancy
        makes channels that are completely independent of each other, but
        each remembering itself, show positive "synergy" and "redundancy"
        (see infotheory.py). The decoupled baseline contains exactly that
        artefact, so the excess is the part due to the channels really being
        linked.
    Read "excess" as "information beyond what the same channels would show
    if they had no link". Raw values are in the json for comparison. A
    negative excess is possible (the parts can be negative in MMI PhiID, and
    estimates are noisy) and is not clipped.

WHAT IT CANNOT TELL YOU
    * The samples (cells, steps) are not independent, so the real error is
      larger than a count of N suggests. The baselines catch part of this.
      Compare runs with the same options, and repeat with another
      --dice-seed before believing a small difference.
    * Numbers depend on --bins and on the redundancy measure (as the paper
      says too). A 4, 8 and 16 bin check is a good habit.
    * Shifting in time is a conservative baseline when the picture is still
      changing (--phase regen): slow trends are shared between the real and
      the shifted data, so the excess is then an underestimate.
    * Pooling all cells assumes they follow the same rule given the symbols,
      which is true of the model (one network for every cell). The paper
      averages a separate estimate per cell instead; that needs far more
      time steps per cell than this script records.
    * Information is a statistical measure, not a causal one. The messages
      are not tested directly; "unique_neighbours" says that the neighbours'
      average carries information about the next change that the cell's own
      state does not.
"""

import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window, figures are only saved
import matplotlib.pyplot as plt
import numpy as np
import torch

# The shared code is in src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import infotheory, runs
from common.damage import damage
from common.evaluate import fork_rng

# ----------------------------------------------------------------------
# The command line, and the model it points to
# ----------------------------------------------------------------------

PARSER = runs.argument_parser(
    "Split the information flowing in the cells into redundant, unique "
    "and synergistic parts (PID and PhiID).")
PARSER.add_argument("--phase", choices=["steady", "regen"], default="steady",
                    help="steady: the grown picture. regen: the steps right "
                         "after a disc is wiped out of it")
PARSER.add_argument("--redundancy", choices=["imin", "mmi"], default="imin",
                    help="redundancy measure of the PID (the paper uses "
                         "Williams-Beer, imin). PhiID always uses mmi")
PARSER.add_argument("--neighbours", choices=["average", "laplacian"],
                    default="average",
                    help="what the neighbours' source is: the average of "
                         "the messages, or the Laplacian the model receives")
PARSER.add_argument("--bins", type=int, default=8,
                    help="symbols per variable (the paper uses 8)")
PARSER.add_argument("--steps", type=int, default=100,
                    help="steps recorded per rollout")
PARSER.add_argument("--batch", type=int, default=16,
                    help="rollouts, each with its own dice")
PARSER.add_argument("--burn-in", type=int, default=None,
                    help="steps grown before recording (default: the run's "
                         "validation steps)")
PARSER.add_argument("--dice-seed", type=int, default=None,
                    help="the random draws (default: the run's validation "
                         "seed)")
PARSER.add_argument("--region", choices=["organism", "all"],
                    default="organism",
                    help="which cells to use")
PARSER.add_argument("--updated-only", action="store_true",
                    help="only use steps in which the cell updated. The "
                         "update coin is noise the model does not control; "
                         "this leaves it out. Off by default, as in the paper")
PARSER.add_argument("--baselines", type=int, default=4,
                    help="how many time shifts to average the baseline over")
PARSER.add_argument("--alive-threshold", type=float, default=0.1,
                    help="a cell is part of the organism if a picture "
                         "channel is further than this from the background")
PARSER.add_argument("--flat-tol", type=float, default=1e-6,
                    help="a series that moves by less than this counts as "
                         "constant")
PARSER.add_argument("--stats-seed", type=int, default=0,
                    help="random numbers for the baseline shifts")
ARGS = PARSER.parse_args()

RUN = runs.load_run(ARGS.run)
PARAMS = RUN.params
GRAPH, MODEL = RUN.graph, RUN.model
CHANNELS = PARAMS["model"]["channels"]
SIGNAL = CHANNELS - 1  # the signal is the last channel
BURN_IN = (ARGS.burn_in if ARGS.burn_in is not None
           else PARAMS["validation"]["steps"])
DICE_SEED = (ARGS.dice_seed if ARGS.dice_seed is not None
             else PARAMS["validation"]["seed"])

if ARGS.steps < 8:
    sys.exit("--steps must be at least 8 to have time to shift in")
if ARGS.baselines < 1:
    sys.exit("--baselines must be at least 1: without a baseline the "
             "numbers cannot be corrected for estimation bias")

# Names for the channels, for the tables and the figure
if RUN.graded == 3:
    PICTURE_NAMES = ["red", "green", "blue"]
else:
    PICTURE_NAMES = [f"pic{c}" for c in range(RUN.graded)]
NAMES = (PICTURE_NAMES
         + [f"h{c}" for c in range(RUN.graded, SIGNAL)] + ["signal"])


def kind_of(channel):
    """'picture', 'hidden' or 'signal'."""
    if channel < RUN.graded:
        return "picture"
    return "signal" if channel == SIGNAL else "hidden"


# ----------------------------------------------------------------------
# Step 1: grow, then record what every cell had, heard and did
# ----------------------------------------------------------------------

print(f"run {RUN.folder}")
heard = []   # per step: what the neighbours said, (batch, nodes, channels-1)
states = []  # per step: the state of every cell, (batch, nodes, channels)


def make_spy(perceive):
    """Wrap model.perceive so that every call also stores what the cells
    heard from their neighbours. The model itself is not changed: the spy
    hands back exactly what perceive() returned.

    perceive() returns [own state | Laplacian]. The Laplacian is the average
    of the surviving messages minus the cell's own value, so adding the
    own value back gives the average. Where no message arrived the average
    is taken as 0, the sum of no messages."""
    def spy(graph, state, keep):
        perception = perceive(graph, state, keep)
        laplacian = perception[..., CHANNELS:]
        if ARGS.neighbours == "laplacian":
            said = laplacian
        else:
            arrived = torch.zeros(state.shape[:2], device=state.device)
            arrived = arrived.index_add(1, graph.dst, keep.detach())
            said = torch.where(arrived[..., None] > 0,
                               laplacian + state[..., :-1],
                               torch.zeros_like(laplacian))
        heard.append(said.detach().cpu())
        return perception
    return spy


with torch.no_grad(), fork_rng(GRAPH.device):
    torch.manual_seed(DICE_SEED)

    # Grow the picture.
    state, _, _ = MODEL.rollout(GRAPH, RUN.make_seed(ARGS.batch), BURN_IN)

    # The organism: cells whose picture is not the background. The
    # background is the colour most cells of the target have.
    background = RUN.target.median(dim=0).values
    gap = (state[..., :RUN.graded] - background).abs().amax(dim=-1)
    organism = (gap > ARGS.alive_threshold).cpu().numpy()      # (batch, nodes)
    if ARGS.region == "all":
        organism[:] = True

    if ARGS.phase == "regen":
        radius = PARAMS["validation"]["regen_radius"]
        state = damage(GRAPH, state, radius, radius)

    # Record. The spy is only fitted for these steps and always removed.
    states.append(state.cpu())
    MODEL.perceive = make_spy(MODEL.perceive)
    try:
        MODEL.rollout(GRAPH, state, ARGS.steps,
                      on_step=lambda s: states.append(s.detach().cpu()))
    finally:
        del MODEL.perceive  # back to the class's own method

STATES = torch.stack(states).numpy()   # (steps + 1, batch, nodes, channels)
HEARD = torch.stack(heard).numpy()     # (steps, batch, nodes, channels - 1)
STEPS = ARGS.steps

# Which (step, rollout, cell) triples are used as samples.
USE = np.broadcast_to(organism[None], (STEPS,) + organism.shape).copy()
if ARGS.updated_only:
    USE &= (STATES[1:] != STATES[:-1]).any(axis=-1)
SAMPLES = int(USE.sum())
if SAMPLES == 0:
    sys.exit("no samples: no cell belongs to the organism (see "
             "--alive-threshold and --region)")
print(f"{ARGS.batch} rollouts x {STEPS} steps ({ARGS.phase}), "
      f"{int(organism.sum(axis=1).mean())} organism cells per rollout, "
      f"{SAMPLES:,} samples")

# ----------------------------------------------------------------------
# Step 2: discretise
# ----------------------------------------------------------------------


def symbols(series):
    """Quantile symbols of a (time, rollout, cell) array."""
    return infotheory.quantile_symbols(series, ARGS.bins, ARGS.flat_tol)


# own value of every channel at every time, (channels, steps + 1, B, N)
OWN = np.stack([symbols(STATES[..., c]) for c in range(CHANNELS)])
PAST, FUTURE = OWN[:, :-1], OWN[:, 1:]
# what the neighbours said, and the change made, for the non-signal channels
HEARD_SYM = np.stack([symbols(HEARD[..., c]) for c in range(SIGNAL)])
CHANGE_SYM = np.stack([symbols(STATES[1:, ..., c] - STATES[:-1, ..., c])
                       for c in range(SIGNAL)])

# A channel that never moves in the organism carries no information. Say so.
still = [NAMES[c] for c in range(CHANNELS) if OWN[c][:-1][USE].max() == 0]
if still:
    print(f"channels that never fluctuate here (their numbers are 0): "
          f"{', '.join(still)}")

# Table sizes against sample counts: a table with more cells than samples
# cannot be estimated.
for what, variables in (("PID", 3), ("PhiID", 4)):
    per_cell = SAMPLES / ARGS.bins ** variables
    note = ("   <-- too few samples for this many bins, the numbers will be "
            "mostly bias" if per_cell < 10 else "")
    print(f"{what}: {ARGS.bins}^{variables} table cells, "
          f"{per_cell:.1f} samples per cell{note}")

# The time shifts for the baselines: far enough that the shifted data is
# unrelated, not so far that it wraps back.
rng = np.random.default_rng(ARGS.stats_seed)
low, high = max(1, STEPS // 4), max(2, 3 * STEPS // 4)
SHIFTS = rng.choice(np.arange(low, high + 1),
                    size=min(ARGS.baselines, high - low + 1), replace=False)

# ----------------------------------------------------------------------
# Step 3: PID of every channel
# ----------------------------------------------------------------------

PID_PARTS = ["redundancy", "unique_self", "unique_neighbours", "synergy",
             "total", "info_self", "info_neighbours"]


def pid_vector(own, said, change):
    """The PID numbers (PID_PARTS) of three symbol arrays. The last two are
    the plain mutual informations I(own ; change) and I(neighbours ; change)
    that the first four are built from."""
    r = infotheory.pid_from_samples(own, said, change, ARGS.bins,
                                    ARGS.redundancy)
    return np.array([r["redundancy"], r["unique_1"], r["unique_2"],
                     r["synergy"], r["total"], r["info_1"], r["info_2"]])


pid = {}  # channel -> {"raw": vector, "baseline": (shifts, 5) array}
for c in range(SIGNAL):
    own, said = PAST[c][USE], HEARD_SYM[c][USE]
    raw = pid_vector(own, said, CHANGE_SYM[c][USE])
    # baseline: the change shifted in time against the two sources
    baseline = np.array([pid_vector(
        own, said, np.roll(CHANGE_SYM[c], k, axis=0)[USE]) for k in SHIFTS])
    pid[c] = dict(raw=raw, baseline=baseline)

# ----------------------------------------------------------------------
# Step 4: PhiID of every pair of channels
# ----------------------------------------------------------------------

ATOMS = infotheory.ATOM_NAMES + ["total"]
ATOM_AT = {name: k for k, name in enumerate(ATOMS)}


def phid_vector(x_past, y_past, x_future, y_future):
    """The 16 PhiID parts and the total, as an array in ATOMS order."""
    atoms = infotheory.phid_from_samples(x_past, y_past, x_future, y_future,
                                         ARGS.bins)
    return np.array([atoms[name] for name in ATOMS])


def headline(vector):
    """The paper's three numbers from a vector in ATOMS order (or from a
    stack of them, one per row): redundancy rtr, unique (xtx + yty) / 2 and
    synergy sts."""
    v = np.asarray(vector)
    return np.stack([v[..., ATOM_AT["rtr"]],
                     (v[..., ATOM_AT["xtx"]] + v[..., ATOM_AT["yty"]]) / 2,
                     v[..., ATOM_AT["sts"]]], axis=-1)


# Samples of every channel, for the real data and for each time shift
past_used, future_used = PAST[:, USE], FUTURE[:, USE]          # (C, samples)
past_shifted = [np.roll(PAST, k, axis=1)[:, USE] for k in SHIFTS]
future_shifted = [np.roll(FUTURE, k, axis=1)[:, USE] for k in SHIFTS]

pairs = list(itertools.combinations(range(CHANNELS), 2))
phid = {}  # (i, j) -> {"raw": vector, "baseline": (shifts, 17) array}
print(f"PhiID of {len(pairs)} channel pairs ...")
for number, (i, j) in enumerate(pairs, start=1):
    raw = phid_vector(past_used[i], past_used[j],
                      future_used[i], future_used[j])
    # baseline: channel j (its t and t+1 together) from another time
    baseline = np.array([phid_vector(
        past_used[i], past_shifted[m][j],
        future_used[i], future_shifted[m][j]) for m in range(len(SHIFTS))])
    phid[i, j] = dict(raw=raw, baseline=baseline)
    if number % 30 == 0:
        print(f"  {number} / {len(pairs)}")

# ----------------------------------------------------------------------
# Step 5: summaries
# ----------------------------------------------------------------------


def pair_kind(i, j):
    """The kind of a channel pair, e.g. 'picture-hidden'. The signal is
    'signal-picture' or 'signal-hidden' whichever way round."""
    a, b = sorted((kind_of(i), kind_of(j)),
                  key=["picture", "hidden", "signal"].index)
    return f"{b}-{a}" if b == "signal" else f"{a}-{b}"


HEADLINES = ["redundancy", "unique", "synergy"]
groups = {"all pairs": list(pairs)}
for i, j in pairs:
    groups.setdefault(pair_kind(i, j), []).append((i, j))

summary = {}  # group -> {measure: dict(raw, baseline, excess)}
for group, members in groups.items():
    raw = np.mean([headline(phid[p]["raw"]) for p in members], axis=0)
    # one baseline average per shift, so the spread over shifts is known
    base = np.mean([[headline(phid[p]["baseline"][m]) for p in members]
                    for m in range(len(SHIFTS))], axis=1)       # (shifts, 3)
    summary[group] = {
        name: dict(raw=raw[k], baseline=base[:, k].mean(),
                   baseline_spread=base[:, k].std(),
                   excess=raw[k] - base[:, k].mean())
        for k, name in enumerate(HEADLINES)}

# ----------------------------------------------------------------------
# Step 6: print
# ----------------------------------------------------------------------

print(f"\nPID: excess information in bits about each channel's next change "
      f"({ARGS.redundancy} redundancy,\nsources: own state and the "
      f"neighbours' {ARGS.neighbours}; excess = raw - time-shifted baseline)")
print(f"{'channel':<9}{'redundant':>11}{'own only':>10}{'neighbours':>12}"
      f"{'synergy':>10}{'total':>9}   raw: {'I(own)':>8}{'I(nbrs)':>9}"
      f"{'I(both)':>9}")
for c in range(SIGNAL):
    excess = pid[c]["raw"] - pid[c]["baseline"].mean(axis=0)
    raw = pid[c]["raw"]
    print(f"{NAMES[c]:<9}{excess[0]:>11.4f}{excess[1]:>10.4f}"
          f"{excess[2]:>12.4f}{excess[3]:>10.4f}{excess[4]:>9.4f}"
          f"        {raw[5]:>8.4f}{raw[6]:>9.4f}{raw[4]:>9.4f}")

print("\nPhiID: mean over channel pairs, in bits (MMI redundancy)")
print(f"{'pairs':<18}{'measure':<12}{'raw':>9}{'baseline':>10}{'excess':>9}")
for group, measures in summary.items():
    for name, values in measures.items():
        print(f"{group if name == 'redundancy' else '':<18}{name:<12}"
              f"{values['raw']:>9.4f}{values['baseline']:>10.4f}"
              f"{values['excess']:>9.4f}")

# ----------------------------------------------------------------------
# Step 7: save the numbers
# ----------------------------------------------------------------------

OUTPUT_DIR = RUN.folder / "experiments"
OUTPUT_DIR.mkdir(exist_ok=True)


def as_numbers(vector, names):
    return {name: float(value) for name, value in zip(names, vector)}


record = dict(
    settings={k: v for k, v in vars(ARGS).items() if k != "run"},
    samples=SAMPLES,
    shifts=[int(k) for k in SHIFTS],
    channels=NAMES,
    never_fluctuate=still,
    pid={NAMES[c]: dict(
        raw=as_numbers(d["raw"], PID_PARTS),
        baseline=as_numbers(d["baseline"].mean(axis=0), PID_PARTS),
        baseline_spread=as_numbers(d["baseline"].std(axis=0), PID_PARTS),
        excess=as_numbers(d["raw"] - d["baseline"].mean(axis=0), PID_PARTS))
        for c, d in pid.items()},
    phid_summary={group: {name: {k: float(v) for k, v in values.items()}
                          for name, values in measures.items()}
                  for group, measures in summary.items()},
    phid_pairs={f"{NAMES[i]}|{NAMES[j]}": dict(
        kind=pair_kind(i, j),
        raw=as_numbers(d["raw"], ATOMS),
        baseline=as_numbers(d["baseline"].mean(axis=0), ATOMS),
        excess=as_numbers(d["raw"] - d["baseline"].mean(axis=0), ATOMS))
        for (i, j), d in phid.items()},
)
(OUTPUT_DIR / "information.json").write_text(json.dumps(record, indent=1))

# ----------------------------------------------------------------------
# Step 8: figure
# ----------------------------------------------------------------------

fig = plt.figure(figsize=(14, 9))
grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])

# Top: PID of every channel (excess)
ax = fig.add_subplot(grid[0, :])
width = 0.2
labels = ["redundant", "own state only", "neighbours only", "synergy"]
for k, label in enumerate(labels):
    values = [pid[c]["raw"][k] - pid[c]["baseline"][:, k].mean()
              for c in range(SIGNAL)]
    ax.bar(np.arange(SIGNAL) + (k - 1.5) * width, values, width,
           label=label)
ax.set_xticks(range(SIGNAL))
ax.set_xticklabels(NAMES[:SIGNAL], fontsize=8)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylabel("excess bits about the next change")
ax.set_title(f"PID of each channel's next change: own state vs the "
             f"neighbours' {ARGS.neighbours} ({ARGS.redundancy} redundancy, "
             f"{ARGS.phase})")
ax.legend(fontsize=8)

# Bottom: the three PhiID numbers for every pair of channels (excess)
names3 = [("redundancy  rtr", 0), ("unique  (xtx+yty)/2", 1),
          ("synergy  sts", 2)]
matrices = np.full((3, CHANNELS, CHANNELS), np.nan)
for (i, j), d in phid.items():
    excess = headline(d["raw"]) - headline(d["baseline"]).mean(axis=0)
    matrices[:, i, j] = matrices[:, j, i] = excess
limit = np.nanmax(np.abs(matrices)) or 1.0
for column, (title, k) in enumerate(names3):
    ax = fig.add_subplot(grid[1, column])
    image = ax.imshow(matrices[k], cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(CHANNELS))
    ax.set_yticks(range(CHANNELS))
    ax.set_xticklabels(NAMES, rotation=90, fontsize=6)
    ax.set_yticklabels(NAMES, fontsize=6)
    ax.set_title(f"PhiID {title}", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, label="excess bits")
fig.suptitle(f"{RUN.folder.name}: information in the cells "
             f"({SAMPLES:,} samples, {ARGS.bins} bins)", fontsize=11)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "information.png", dpi=150)

print(f"\nnumbers saved to {OUTPUT_DIR / 'information.json'}")
print(f"figure saved to {OUTPUT_DIR / 'information.png'}")
