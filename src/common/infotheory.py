"""
infotheory.py -- the information-theory maths behind experiments/information.py.

HOW IT IS USED
    A library. experiments/information.py imports it; nothing else does.
    It needs no model and no run folder, only numpy.

    You can also run it directly to check the maths (about a second):

        python src/common/infotheory.py

    That tests every function against cases whose answer is known on paper
    (XOR, copy, AND, ...) and against random distributions, and it is the
    first thing to run if you ever change this file.

WHAT IT CALCULATES
    Everything is in bits and works on DISCRETE variables, i.e. on integer
    symbols 0, 1, 2, ... Turning real numbers into symbols is done by
    quantile_symbols(); the rest takes symbols only.

    1. Partial Information Decomposition (PID), two sources.
       Two sources S1, S2 tell us something about a target T. PID splits the
       total I(S1,S2 ; T) into four parts that add up exactly:

           I(S1,S2 ; T) = redundancy + unique_1 + unique_2 + synergy

           redundancy  what S1 and S2 both tell us about T
           unique_1    what only S1 tells us
           unique_2    what only S2 tells us
           synergy     what we only learn by having S1 and S2 TOGETHER

       Ordinary mutual information fixes two equations,
           I(S1;T) = redundancy + unique_1
           I(S2;T) = redundancy + unique_2
       and the total gives a third, but there are four unknowns. One more
       choice is needed: how to measure redundancy. Two are offered:

         "mmi"   Minimum Mutual Information (Barrett 2015):
                     redundancy = min( I(S1;T), I(S2;T) )
                 Simple, always gives non-negative parts, but it says the
                 weaker source is always completely redundant with the
                 stronger one.
         "imin"  Williams & Beer (2010), the measure the paper uses for its
                 spatial PID: the average, over the values t of T, of the
                 smaller of the two "specific informations"
                     redundancy = sum_t p(t) * min( I(t;S1), I(t;S2) )
                 where I(t;S) = sum_s p(s|t) log2[ p(s,t) / (p(s) p(t)) ].
                 It can tell apart "S1 and S2 both inform about the SAME
                 values of T" from "they inform about different values".

       Both give the four parts of the same exact total; only the split of
       it differs. Neither is "the" right one: it is a definition.

    2. Integrated Information Decomposition (PhiID), Mediano et al. 2021.
       PID asks how two sources inform one target. PhiID does the same for a
       whole step in time: two variables X, Y at time t and at time t+1.
       The total I(X_t,Y_t ; X_t+1,Y_t+1) is split into 16 parts, one for
       every pair (how the information was held at t, how it is held at t+1).
       "Held" is one of four ways:

           r  redundantly   in both X and Y
           x  only in X
           y  only in Y
           s  synergistically, only in X and Y together

       The 16 parts are named "<past>t<future>" (the names the `phyid`
       package uses), e.g.
           rtr  redundant now, redundant next: information that both X and Y
                kept, so it survives the loss of either
           xtx  only X had it, only X has it next: X's own storage
           yty  the same for Y
           sts  synergistic now, synergistic next: information held only by
                the two together, and again only by the two together
           stx  held by the two together, afterwards only in X: "transfer"
                into X that needed both variables, and so on.
       The paper reports three of them (all on the diagonal): redundancy
       rtr, unique (xtx + yty) / 2, and synergy sts. summary() gives these.

       The redundancy function used is MMI, as in the paper: the redundancy
       between a collection of past groups and a collection of future groups
       is the smallest mutual information between any past group and any
       future group. The 16 parts then follow by Mobius inversion over the
       product of the two lattices (see phid_mmi). For the double-redundancy
       part this is Definition 2 of Mediano et al. 2021; for the others it
       is the same thing as the MMI PID of the marginal problem, which the
       framework requires.

       A WARNING ABOUT MMI. It calls two sources redundant whenever they
       carry the same AMOUNT of information about the target, even when it
       is different information. Two independent bits X, Y that are simply
       copied (X' = X, Y' = Y) are the clearest case. Intuition says: 1 bit
       of storage in X, 1 bit in Y, nothing else. MMI says: xtx = yty = 1,
       but also rts = str = 1, xts = yts = stx = sty = -1 and sts = 2. The
       parts still add up to the 2 bits, but a part can be negative, and
       "synergy" (sts) is positive for a system whose halves do not talk to
       each other at all. So sts is NOT, on its own, evidence that the parts
       work together. information.py therefore also computes every part on a
       "decoupled" copy of the data (X and Y from different times, which
       keeps each one's own dynamics and removes only the link between them)
       and reports the excess over that.

THE MATHS THAT IS GUARANTEED, AND WHAT IS NOT
    Everything below is exact for the distribution you give it.
      * the parts add up to the total          (checked by self-test)
      * PID parts are >= 0 for both measures   (checked by self-test)
      * PhiID parts add up to every marginal   (checked by self-test), for
        example I(X_t ; X_t+1) = rtr + rtx + xtr + xtx
    NOT guaranteed: a PhiID part is not proven to be >= 0 for every
    distribution. The self-test reports how often a part comes out negative.

    The distribution you give it is usually an ESTIMATE from samples
    (joint_distribution), and then the numbers are biased: the "plug-in"
    estimate of mutual information is always too big, by about
    (cells in the joint table - 1) / (2 N ln 2) bits for N samples, and
    larger still for samples that are not independent (a time series). The
    parts built from min() and differences inherit that bias in ways that are
    hard to write down. This file therefore does not claim a bias correction
    of its own. Use surrogate data, as information.py does: run the SAME
    estimator on data where the link under study is destroyed (one variable
    shifted in time) and subtract.
"""

import numpy as np

# ----------------------------------------------------------------------
# Turning numbers into symbols, and symbols into a distribution
# ----------------------------------------------------------------------


def quantile_symbols(values, bins, flat_tol=1e-6):
    """Cut every series into `bins` pieces holding about the same number of
    points each, and replace each value by the number of its piece.

    `values` has shape (time, ...). Every series (every index of the other
    axes) gets its own cut points, computed from ALL of its time points. This
    matters for a value and its successor: they must be cut with the SAME
    edges, so that "stayed in the same piece" means "stayed". Pass the whole
    series, then slice [:-1] and [1:] afterwards.

    Returns an int8 array of the same shape, with values 0 .. bins-1.

    Details that matter:
      * Values equal to a cut point go to the lower piece. When many values
        are tied (a series that is mostly constant), several cut points
        coincide and the pieces are then NOT equally full; that is fine,
        the result is still a valid, fixed, deterministic discretisation.
      * A series whose largest and smallest value differ by less than
        `flat_tol` is treated as constant and gets symbol 0 everywhere. This
        stops rounding error of the computer (1e-8 jitter) from being blown
        up into eight full-size symbols by the quantile cut.
      * The cut points are data-dependent and the symbols of different series
        do not mean the same size of change. That is intended: it measures
        the SHAPE of each series' fluctuation, not its size.
    """
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("values contain NaN or infinity")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if bins > 127:
        raise ValueError("bins must be at most 127 (symbols are int8)")

    fractions = np.arange(1, bins) / bins                  # 1/bins .. (b-1)/bins
    edges = np.quantile(values, fractions, axis=0)         # (bins-1, ...)

    # symbol = how many cut points lie strictly below the value
    symbols = (values[None] > edges[:, None]).sum(axis=0)

    flat = (values.max(axis=0) - values.min(axis=0)) < flat_tol
    symbols[:, flat] = 0
    return symbols.astype(np.int8)


def joint_distribution(symbols, levels):
    """The distribution of the rows of `symbols`, counted: an array with one
    axis per column.

      symbols  integer array (samples, variables), values 0 .. levels-1
      levels   how many different symbols each variable can take (an int for
               all of them, or one int per variable)

    The result p has p[a, b, ...] = the fraction of samples whose first
    column is a, second b, ... and sums to 1."""
    symbols = np.asarray(symbols)
    samples, variables = symbols.shape
    if samples == 0:
        raise ValueError("no samples")
    shape = (tuple(levels) if np.ndim(levels) else (int(levels),) * variables)
    if symbols.min() < 0 or np.any(symbols.max(axis=0) >= np.array(shape)):
        raise ValueError("a symbol is outside 0 .. levels-1")
    flat = np.ravel_multi_index(tuple(symbols.T.astype(np.intp)), shape)
    counts = np.bincount(flat, minlength=int(np.prod(shape)))
    return (counts / samples).reshape(shape)


# ----------------------------------------------------------------------
# Entropy and mutual information of a distribution
# ----------------------------------------------------------------------

def entropy(p):
    """Shannon entropy in bits of a probability array of any shape
    (0 * log 0 is taken as 0)."""
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def marginal(p, keep):
    """Sum a joint distribution over every axis not listed in `keep`."""
    drop = tuple(axis for axis in range(p.ndim) if axis not in keep)
    return p.sum(axis=drop) if drop else p


def mutual_information(p, a, b):
    """I(A ; B) in bits, where A and B are groups of axes of the joint
    distribution p (tuples of axis numbers; the groups must not overlap).
    A group of several axes means those variables taken together."""
    a, b = tuple(a), tuple(b)
    if set(a) & set(b):
        raise ValueError("the two groups share an axis")
    return (entropy(marginal(p, a)) + entropy(marginal(p, b))
            - entropy(marginal(p, a + b)))


def specific_information(p, source, target):
    """The Williams-Beer specific information I(t ; S) for every value t of
    the target axis: how much, on average, learning S tells us about that one
    outcome t of T.

        I(t ; S) = sum_s p(s | t) * log2[ p(s, t) / ( p(s) p(t) ) ]

    `source` is a tuple of axes, `target` a single axis. Returns an array
    with one entry per value of the target (0 where p(t) = 0). Averaging it
    with weights p(t) gives the ordinary I(S;T)."""
    kept = sorted(tuple(source) + (target,))
    joint = marginal(p, kept)
    joint = np.moveaxis(joint, kept.index(target), -1)      # target last
    joint = joint.reshape(-1, joint.shape[-1])              # (s, t)

    p_s = joint.sum(axis=1, keepdims=True)
    p_t = joint.sum(axis=0, keepdims=True)
    ratio = np.ones_like(joint)  # log2(1) = 0 where p(s,t) = 0
    np.divide(joint, p_s * p_t, out=ratio, where=joint > 0)
    numerator = (joint * np.log2(ratio)).sum(axis=0)        # sum_s p(s,t) log
    result = np.zeros(joint.shape[1])
    seen = p_t[0] > 0
    result[seen] = numerator[seen] / p_t[0][seen]
    return result


# ----------------------------------------------------------------------
# Partial information decomposition, two sources
# ----------------------------------------------------------------------

def pid(p, redundancy="mmi"):
    """PID of a distribution p over three axes: (source 1, source 2, target).

    redundancy is "mmi" or "imin" (see the top of this file). Returns a
    dictionary of bits:
        redundancy, unique_1, unique_2, synergy   (add up to total)
        total      I(S1,S2 ; T)
        info_1     I(S1 ; T)
        info_2     I(S2 ; T)
    """
    if p.ndim != 3:
        raise ValueError("p needs exactly three axes: S1, S2, T")
    info_1 = mutual_information(p, (0,), (2,))
    info_2 = mutual_information(p, (1,), (2,))
    total = mutual_information(p, (0, 1), (2,))

    if redundancy == "mmi":
        shared = min(info_1, info_2)
    elif redundancy == "imin":
        p_t = marginal(p, (2,))
        smaller = np.minimum(specific_information(p, (0,), 2),
                             specific_information(p, (1,), 2))
        shared = float((p_t * smaller).sum())
    else:
        raise ValueError(f"redundancy must be 'mmi' or 'imin', "
                         f"not {redundancy!r}")

    return dict(redundancy=shared, unique_1=info_1 - shared,
                unique_2=info_2 - shared,
                synergy=total - info_1 - info_2 + shared,
                total=total, info_1=info_1, info_2=info_2)


def pid_from_samples(source_1, source_2, target, levels, redundancy="mmi"):
    """pid() on the distribution counted from three equally long arrays of
    symbols."""
    samples = np.stack([source_1, source_2, target], axis=1)
    return pid(joint_distribution(samples, levels), redundancy)


# ----------------------------------------------------------------------
# Integrated information decomposition (PhiID) with MMI redundancy
# ----------------------------------------------------------------------

# The four ways information can be held by two variables, as collections of
# "groups" of variables: (0,) is variable 0 alone, (0, 1) is both together.
# "r" is the collection {0}{1}: held by 0 AND (redundantly) by 1.
HOLDING = {"r": ((0,), (1,)), "x": ((0,),), "y": ((1,),), "s": ((0, 1),)}

# How far up the lattice each way of holding sits, and which is below which.
LEVEL = {"r": 0, "x": 1, "y": 1, "s": 2}
BELOW = {("r", "r"), ("r", "x"), ("r", "y"), ("r", "s"), ("x", "x"),
         ("x", "s"), ("y", "y"), ("y", "s"), ("s", "s")}  # (lower, higher)

ATOM_NAMES = [a + "t" + b for a in "rxys" for b in "rxys"]


def phid_mmi(p):
    """PhiID of a distribution p over four axes (X_t, Y_t, X_t+1, Y_t+1).

    Step 1. For every pair (how held at t, how held at t+1) the MMI
    redundancy is the smallest mutual information between any past group of
    the first collection and any future group of the second. This is the
    CUMULATIVE information of that pair: everything at or below it.

    Step 2. The part belonging to the pair alone is what is left after
    taking away the parts of every pair strictly below it in both the past
    and the future lattice (Mobius inversion). Pairs are handled from the
    bottom up, so the parts needed are always ready.

    Returns a dictionary with the 16 parts (ATOM_NAMES) and 'total', all in
    bits."""
    if p.ndim != 4:
        raise ValueError("p needs exactly four axes: X_t, Y_t, X_t+1, Y_t+1")

    # Mutual information between every past group and every future group.
    groups = [(0,), (1,), (0, 1)]
    mutual = {(a, b): mutual_information(p, a, tuple(2 + v for v in b))
              for a in groups for b in groups}

    def cumulative(past, future):
        return min(mutual[a, b] for a in HOLDING[past]
                   for b in HOLDING[future])

    # Bottom-up: the lower the pair sits, the earlier it is done.
    pairs = sorted(((a, b) for a in "rxys" for b in "rxys"),
                   key=lambda ab: LEVEL[ab[0]] + LEVEL[ab[1]])
    atoms = {}
    for past, future in pairs:
        below = sum(atoms[a + "t" + b] for a, b in pairs
                    if (a, past) in BELOW and (b, future) in BELOW
                    and (a, b) != (past, future))
        atoms[past + "t" + future] = cumulative(past, future) - below

    atoms["total"] = mutual[(0, 1), (0, 1)]
    return {name: atoms[name] for name in ATOM_NAMES + ["total"]}


def phid_from_samples(x_past, y_past, x_future, y_future, levels):
    """phid_mmi() on the distribution counted from four equally long arrays
    of symbols."""
    samples = np.stack([x_past, y_past, x_future, y_future], axis=1)
    return phid_mmi(joint_distribution(samples, levels))


def summary(atoms):
    """The three numbers the paper reports from a PhiID: redundancy (rtr),
    unique ((xtx + yty) / 2) and synergy (sts)."""
    return dict(redundancy=atoms["rtr"],
                unique=(atoms["xtx"] + atoms["yty"]) / 2,
                synergy=atoms["sts"])


# ----------------------------------------------------------------------
# Self-test: python src/common/infotheory.py
# ----------------------------------------------------------------------

def _check(condition, message):
    print(f"  {'ok  ' if condition else 'FAIL'} {message}")
    if not condition:
        raise AssertionError(message)


def _near(value, target, tolerance=1e-9):
    return abs(value - target) < tolerance


def _table(function, *levels):
    """A joint distribution built by listing the outcomes. `function` takes
    one tuple of values per axis (one for each of `levels`) and returns the
    probability."""
    p = np.zeros(levels)
    for outcome in np.ndindex(*levels):
        p[outcome] = function(*outcome)
    return p / p.sum()


def _self_test():
    print("PID with known answers (both measures)")
    for measure in ("mmi", "imin"):
        xor = pid(_table(lambda a, b, t: float(t == a ^ b), 2, 2, 2), measure)
        _check(_near(xor["synergy"], 1) and _near(xor["redundancy"], 0)
               and _near(xor["unique_1"], 0), f"{measure}: XOR is pure synergy")

        copy = pid(_table(lambda a, b, t: float(a == b == t), 2, 2, 2),
                   measure)
        _check(_near(copy["redundancy"], 1) and _near(copy["synergy"], 0),
               f"{measure}: copying one bit is pure redundancy")

        unique = pid(_table(lambda a, b, t: float(t == a), 2, 2, 2), measure)
        _check(_near(unique["unique_1"], 1) and _near(unique["unique_2"], 0)
               and _near(unique["redundancy"], 0),
               f"{measure}: T = S1 is pure unique information of S1")

        both = pid(_table(lambda a, b, t: float(t == a & b), 2, 2, 2),
                   measure)
        _check(_near(both["redundancy"], 0.3112781244591328)
               and _near(both["synergy"], 0.5)
               and _near(both["unique_1"], 0), f"{measure}: AND = 0.311 "
               "redundant + 0.5 synergistic (Williams & Beer 2010)")

        none = pid(_table(lambda a, b, t: 1.0, 2, 2, 2), measure)
        _check(all(_near(none[k], 0) for k in
                   ("redundancy", "unique_1", "unique_2", "synergy")),
               f"{measure}: independent variables share nothing")

    print("PID identities on 300 random distributions")
    rng = np.random.default_rng(1)
    worst = 1.0
    for _ in range(300):
        shape = tuple(rng.integers(2, 5, size=3))
        p = rng.dirichlet(np.full(int(np.prod(shape)), 0.3)).reshape(shape)
        for measure in ("mmi", "imin"):
            r = pid(p, measure)
            parts = [r["redundancy"], r["unique_1"], r["unique_2"],
                     r["synergy"]]
            worst = min(worst, *parts)
            assert _near(sum(parts), r["total"], 1e-9), "parts do not add up"
            assert _near(r["redundancy"] + r["unique_1"], r["info_1"], 1e-9)
            assert _near(r["redundancy"] + r["unique_2"], r["info_2"], 1e-9)
    _check(worst > -1e-9, f"parts add up, match I(S;T), and never go below "
           f"zero (smallest part seen {worst:.1e})")

    print("PhiID with known answers")

    def atoms_of(function):
        atoms = phid_mmi(_table(function, 2, 2, 2, 2))
        return atoms, {k: round(v, 9) for k, v in atoms.items()
                       if abs(v) > 1e-9}

    # The MMI quirk described at the top of this file, written down so that
    # nobody is surprised by it: independent copies are NOT just xtx + yty.
    atoms, nonzero = atoms_of(lambda a, b, c, d: float(c == a and d == b))
    _check(nonzero == {"rts": 1.0, "xtx": 1.0, "xts": -1.0, "yty": 1.0,
                       "yts": -1.0, "str": 1.0, "stx": -1.0, "sty": -1.0,
                       "sts": 2.0, "total": 2.0},
           "two independent copied bits: MMI gives xtx = yty = 1 but also "
           "sts = 2 and negative parts (known behaviour of MMI)")

    atoms, nonzero = atoms_of(lambda a, b, c, d: float(a == b == c == d))
    _check(nonzero == {"rtr": 1.0, "total": 1.0},
           "one bit held identically by X and Y and copied: pure rtr")

    atoms, nonzero = atoms_of(lambda a, b, c, d: float(c == a ^ b))
    _check(nonzero == {"stx": 1.0, "total": 1.0},
           "X' = X xor Y: synergistic past, lands in X' only (stx)")

    # X' random, Y' = X' xor X xor Y: nothing in either future variable alone,
    # but the pair reveals X xor Y, which is also only in the past pair.
    atoms, nonzero = atoms_of(lambda a, b, c, d: float(d == c ^ a ^ b))
    _check(nonzero == {"sts": 1.0, "total": 1.0},
           "future pair reveals X xor Y: pure sts")

    print("PhiID identities on 300 random distributions")
    negative = 0
    lowest = 0.0
    for _ in range(300):
        shape = tuple(rng.integers(2, 4, size=4))
        p = rng.dirichlet(np.full(int(np.prod(shape)), 0.5)).reshape(shape)
        atoms = phid_mmi(p)
        values = [atoms[name] for name in ATOM_NAMES]
        assert _near(sum(values), atoms["total"], 1e-9), "does not add up"
        # every marginal is the sum of the parts at or below it
        i_xx = mutual_information(p, (0,), (2,))
        assert _near(atoms["rtr"] + atoms["rtx"] + atoms["xtr"]
                     + atoms["xtx"], i_xx, 1e-9), "I(X;X') mismatch"
        i_yy = mutual_information(p, (1,), (3,))
        assert _near(atoms["rtr"] + atoms["rty"] + atoms["ytr"]
                     + atoms["yty"], i_yy, 1e-9), "I(Y;Y') mismatch"
        i_xy = mutual_information(p, (0,), (3,))
        assert _near(atoms["rtr"] + atoms["rty"] + atoms["xtr"]
                     + atoms["xty"], i_xy, 1e-9), "I(X;Y') mismatch"
        if min(values) < -1e-9:
            negative += 1
            lowest = min(lowest, min(values))
    _check(True, "the 16 parts add up to the total and to I(X;X'), I(Y;Y'), "
           "I(X;Y')")
    print(f"  info {negative} of 300 random distributions gave a negative "
          f"part (lowest {lowest:.3f} bits)")

    print("Estimation from samples")
    rng = np.random.default_rng(2)
    n = 200_000
    s1 = rng.integers(0, 4, n)
    s2 = rng.integers(0, 4, n)
    t = (s1 + s2) % 4                           # a 4-level XOR-like rule
    r = pid_from_samples(s1, s2, t, 4)
    _check(_near(r["synergy"], 2, 0.02) and abs(r["redundancy"]) < 0.02,
           f"mod-4 sum is 2 bits of synergy (got {r['synergy']:.3f})")

    small = 2000
    independent = [rng.integers(0, 8, small) for _ in range(3)]
    r = pid_from_samples(*independent, 8)
    expected = (8 ** 3 - 1) / (2 * small * np.log(2))
    print(f"  info independent data, N={small}, 8 levels: plug-in total = "
          f"{r['total']:.3f} bits (true value 0; the bias formula predicts "
          f"about {expected:.3f})")
    _check(r["total"] > 0.05, "the plug-in estimate is biased upwards, which "
           "is why information.py subtracts a shuffled baseline")

    print("Symbols")
    ramp = np.arange(80, dtype=float)
    sym = quantile_symbols(ramp, 8)
    _check(sorted(set(sym.tolist())) == list(range(8))
           and np.bincount(sym).min() >= 9, "a ramp fills 8 pieces evenly")
    _check(set(quantile_symbols(np.full(50, 3.0), 8).tolist()) == {0},
           "a constant series gets one symbol")
    _check(set(quantile_symbols(1 + 1e-9 * rng.random(50), 8).tolist())
           == {0}, "rounding-size jitter is treated as constant")

    print("\nall checks passed")


if __name__ == "__main__":
    _self_test()
