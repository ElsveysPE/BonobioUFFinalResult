"""Shrinkage of the submitted log2 predictions towards the positive-set mean.

**Why.** Block 3 is a linear ramp on the RMSE of the positives in log2 space
(`common/scoring.py`, `src/evaluation/score.py`): `5 * clip01((R_hi_c - rmse) /
(R_hi_c - R_lo))` per channel. The ramp hits zero exactly when `var(p) > 2*cov(p,
y)` on the positives, i.e. when the prediction is spread wider than twice the
optimal `rho * R_hi`. This ensemble's raw spread on the positives is several
times that, so block 3 reads 0.00 of 15 (`wiki/findings/pipeline-bakeoff.md`,
`wiki/findings/block3-reach.md` section 3). The fix is the textbook estimator
under squared error: predict the conditional mean, which means scaling the
deviation from the mean by the slope the measured correlation supports. It is
not a metric trick; an over-dispersed prediction is simply a worse estimator.

**The map.** Per channel, with one slope shared by the three channels:

    yhat_c = TARGET_MEAN[c] + SHRINK_SLOPE * (p_c - PRED_MEAN[c])

- `TARGET_MEAN[c]` is the mean log2 response of the training positives in that
  channel; `PRED_MEAN[c]` is the mean out-of-fold prediction over those same
  rows; `SHRINK_SLOPE` is the mean of the three per-channel OLS slopes
  `cov(p, y) / var(p)` measured on the positives.
- **One shared, strictly positive slope is what makes this safe.** Blocks 1 and
  2 read a per-channel ranking and a shared positive scale with any per-channel
  shift leaves every ranking untouched. Block 4 reads the ranking of channel
  differences, and `(m_c - m_d) + s*(p_c - p_d)` has the same ordering as
  `p_c - p_d` for any `s > 0`. So only block 3 can move. Free per-channel slopes
  do not have that property: three small unequal slopes collapse block 4 to 0.00
  for a weak model (`common/calibrate.py: calibrate_once`, measured there).

**Where the numbers come from.** `experiments/submitgpu_shrink.py`, on this
arm's own out-of-fold predictions under `common/cv.py: grouped_oof`, 5 folds x 3
repeats, cluster groups, seed 0. They are NOT copied from any other lane: the
`src/pipeline` tree is a different model with a different dispersion, and a
slope measured there would be the wrong slope here.

**Which arm.** Measured on the CPU arm (`kmer_6_4099`, no language model), which
is the arm the 38.81-of-75 headline came from and the arm that ships when CUDA
is absent. The GPU arm adds 18 language-model columns and has not been measured
off a GPU box; `shrink_log2` therefore takes the constants it is given and the
caller states the arm.
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------- constants
# Re-derive with: python3 experiments/submitgpu_oof.py && python3 experiments/submitgpu_shrink.py
#
# Measured 2026-12-20 on 1686 rows / 1522 clusters, positives 207 / 300 / 895,
# one repeat, which is the protocol that matches the submitted prediction (see the
# note under the GPU constants). Base 38.81 of 75 (14.22 / 6.76 / 0.00 / 17.84):
#
#     channel   n_pos   pearson   sd(p)/R_hi   optimal slope
#     mtubes      207     0.077        2.02          0.051
#     tcell       300     0.379        1.22          0.342
#     hepa        895     0.450        1.26          0.403
#
# Off-fold margin +0.398 +- 0.310 over five folds, 4 of 5 positive, none negative;
# on 1000 draws from folds mapped off-fold, +0.480 +- 0.404, 75.4% wins, 24.6% ties,
# 0.0% losses. Analytic block 3 at this slope: 0.00 + 0.45 + 0.74 = 1.18 of 15.
#
# **A second fold partition (fold seed 1) was measured, because a +- taken across
# folds within one partition says nothing about the partition itself.** The base
# moves with the draw: 38.81 at fold seed 0 against 39.30 at fold seed 1, and block
# 2 alone goes 6.76 to 7.00. The margin does not: +0.398 +- 0.310 against +0.439 +-
# 0.299, with 0 of 5 folds negative in both. That is the expected asymmetry -- the
# margin is a paired difference on identical rows, so the draw cancels out of it and
# does not cancel out of the base. The slope itself moves 0.2656 to 0.2816, worth
# about 0.09 of 15 analytically. Seed 0 is kept because it is the project's canonical
# fold seed, not because it is the better of the two.
#
# TARGET_MEAN reproduces the published kappa (0.8518, 1.0658, 0.6422) exactly,
# which is a check on the loader, not a coincidence: kappa IS the mean log2
# response of the training positives.
#
# **The slope is the unweighted mean of the three, not a tuned value.** Scanning
# the shared slope against the closed-form block 3 picks about 0.345 and is worth
# +0.06 of 15 analytically and +0.04 +- 0.06 of 75 on paired benchmark draws, i.e.
# inside noise. The mean of the measured slopes is the plain estimator and needs no
# assumption about the benchmark's spread; the scanned value only beats it under
# sigma_bench = R_hi. The cheaper assumption wins a tie this size.
#
# mtubes contributes nothing either way: at Pearson 0.077 its optimal slope is
# 0.051, so the shared slope leaves it five times over-dispersed and its block 3
# term stays at 0.00. Fixing that needs a per-channel slope, which costs block 4
# its 21 points. The shared slope is bought for the other two channels.
SHRINK_SLOPE: float = 0.2656
PRED_MEAN: tuple[float, float, float] = (-0.5548, 0.3650, 0.3554)
TARGET_MEAN: tuple[float, float, float] = (0.8518, 1.0658, 0.6422)

# Provenance of the three numbers above, printed by `predict` so a submission
# can be traced back to the run that set them.
DERIVED_FROM = "submit_gpu CPU arm, grouped_oof 5x1 fold seed 0, 1686 rows / 1522 clusters"

# ------------------------------------------------------------- the GPU arm
# The GPU arm is a different predictor -- 18 projected language-model columns and a
# three-head blend in `predict_gpu_log2` -- so its dispersion on the positives, which
# is the only thing the slope is a function of, is a different number. Measured on a
# GPU box by `experiments/submitgpu_shrink_gpu_arm.py` (vast3, 22.4 min, exit 0):
#
#     channel   n_pos   pearson   spearman   sd(p)/R_hi   optimal slope
#     mtubes      207     0.132      0.197        1.60          0.111
#     tcell       300     0.393      0.490        1.10          0.395
#     hepa        895     0.453      0.506        1.26          0.406
#
# Base 39.31 of 75 (s1 14.20, s2 7.16, s3 0.00, s4 17.95), and the invariance guard
# passed: s1, s2 and s4 identical raw against shrunk, so the whole margin is block 3.
# Off-fold margin +0.428 +- 0.329 over five folds, 4 of 5 positive, none negative,
# fold slopes 0.2896 to 0.3178 -- a spread of 0.028 on a mean of 0.304, so it does
# not rest on one fold. Consistent with the CPU arm's +0.417 +- 0.304.
GPU_SHRINK_SLOPE: float = 0.3042
GPU_PRED_MEAN: tuple[float, float, float] = (-0.4266, 0.4306, 0.3486)
GPU_TARGET_MEAN: tuple[float, float, float] = (0.8518, 1.0658, 0.6422)
GPU_DERIVED_FROM = "submit_gpu GPU arm, grouped_oof 5x1 seed 0, 1686 rows / 1522 clusters"

# **Both arms are on one protocol, and the protocol was worth checking.** The CPU
# constants were first measured on a 5x3 matrix, which gave 0.2733. `grouped_oof`
# averages its repeats, and averaging narrows the spread the slope is measured from,
# so it biases the slope upward: cov roughly preserved, var falls. Re-measured at
# 5x1, the CPU slope is 0.2656. So the protocol was worth 0.008 and the arm is worth
# 0.039: the gap between 0.2656 and 0.3042 is the language-model columns, not the
# measurement. Both numbers above are 5x1, which is the faithful protocol because the
# submitted prediction comes from ONE full-fit model.


# ------------------------------------------------------- the gated predictions
# A gate (detection times magnitude) changes the dispersion on the positives as
# surely as the language-model columns do, so a gated vector needs its own slope.
# The lane that owns the gate measures about 0.638 for it, against 0.2656 and
# 0.3042 here -- more than a factor of two, so selecting by arm alone and ignoring
# the gate would shrink a gated vector by less than half the right factor and give
# back most of what this map earns. It stays bounded to block 3 and cannot go
# negative, because the shared positive slope leaves blocks 1, 2 and 4 alone
# whatever its value, but it is still most of the margin.
#
# **These four entries are the interface.** Fill the gated rows with constants
# measured on the gated arm's own out-of-fold matrix, by the same procedure as the
# ungated ones (`experiments/submitgpu_shrink.py: fit_shrink`). A `None` means "not
# measured on that combination", and `for_arm` then falls back to the same arm
# ungated and says so loudly rather than silently using the wrong number. Do not
# copy the gate lane's 0.638 in here without re-deriving it on this tree's own
# matrix: their base is their build, not ours.
SHRINK_TABLE: dict[tuple[str, bool], tuple | None] = {
    ("cpu", False): (SHRINK_SLOPE, PRED_MEAN, TARGET_MEAN, DERIVED_FROM),
    ("gpu", False): (GPU_SHRINK_SLOPE, GPU_PRED_MEAN, GPU_TARGET_MEAN, GPU_DERIVED_FROM),
    ("cpu", True): None,
    ("gpu", True): None,
}


def for_arm(used_gpu: bool, gated: bool = False):
    """(slope, pred_mean, target_mean, provenance) for the prediction actually made.

    Keyed on both the arm and whether the gate ran, because both change the
    dispersion the slope is measured against. `gated` defaults to False so every
    existing caller keeps its behaviour exactly.

    An unmeasured combination falls back to the same arm's ungated constants and
    warns, naming what is missing. Falling back is the lesser error: the wrong
    positive slope still leaves blocks 1, 2 and 4 untouched and still cannot make
    block 3 negative, whereas raising here would abort a submission at 11:00 over a
    1.2-point block.
    """
    arm = "gpu" if used_gpu else "cpu"
    entry = SHRINK_TABLE.get((arm, bool(gated)))
    if entry is None:
        fallback = SHRINK_TABLE[(arm, False)]
        if gated:
            import warnings
            warnings.warn(
                f"no shrink constants measured for the gated {arm} arm, so the UNGATED "
                f"{arm} slope {fallback[0]} is being used. A gate changes the dispersion "
                f"on the positives, the gate lane measures about 0.638 against this "
                f"{fallback[0]}, and the mismatch gives back most of block 3's margin. "
                f"It cannot make any block worse than raw. Re-derive with "
                f"experiments/submitgpu_shrink.py and fill SHRINK_TABLE.", stacklevel=2)
        return fallback
    return entry

# What it buys, and what it does not.
#
# Block 3 cannot be read off our own rows, and the quantity that decides it is one
# ratio: how spread the SCORED rows' actives are against R_hi.
#
#     scored rows        sd(actives)/R_hi          fold margin of 75
#     all 1686 rows      1.347 / 1.100 / 1.126           0.00
#     fold 0 held out    1.624 / 1.376 / 1.164          +0.00
#     fold 4 held out    1.371 / 1.102 / 1.116          +0.13
#     fold 1 held out    1.288 / 1.007 / 1.049          +0.58
#     fold 2 held out    1.306 / 0.997 / 1.209          +0.61
#     fold 3 held out    1.066 / 0.957 / 1.083          +0.67
#
# That ordering is mechanical and is NOT evidence for anything: block 3 is
# 5*clip((R_hi - RMSE)/(R_hi - R_lo)) with R_hi fixed and RMSE ~ sd(scored)*
# sqrt(1 - r^2), so a wider scored set mechanically pays less. The table is here to
# locate the benchmark on the axis, not to confirm the model.
#
# **Where the benchmark sits.** R_hi is the constant predictor kappa_c's error over
# the benchmark's actives, and the RMSE about a set's own mean IS its standard
# deviation, so if kappa is the mean of the very actives R_hi was computed over,
# the benchmark's ratio is exactly 1.0 -- not "at most". That assumption has to be
# said aloud every time, because it is the whole bridge: published kappa must be the
# mean of the same actives as published R_hi. Granting it, our folds sit at or above
# 1.0 in seven of nine channel cells (the exceptions are tcell at 0.997 and 0.957 and
# nothing else), so the fold margin is close to a FLOOR on what the benchmark pays,
# not an estimate of it.
#
# At ratio 1.0 the closed form gives, for the CPU arm:
#
#     raw (no map)             0.00 of 15
#     this map                 1.18 of 15   (0.00 + 0.45 + 0.74 per channel)
#     best shared slope        1.28 of 15
#     per-channel optimum      1.31 of 15   <- unavailable, it moves block 4
#
# and 1.23 for the GPU arm. So the two numbers to quote together are the closed form
# with its assumption named, and +0.398 +- 0.310 (CPU) / +0.428 +- 0.329 (GPU) as the
# measured floor. Blocks 1, 2 and 4 are identical to the last digit in every one of
# those measurements, as the shared slope guarantees.
#
# This is NOT the 1.44 or 1.78 of 15 quoted elsewhere in the project. Both of those
# are correct arithmetic at the correlations of the dedicated magnitude head
# (Spearman 0.28 / 0.50 / 0.53, wiki/findings/block3-reach.md), which is not what
# ships. At this ensemble's own measured Pearson of 0.082 / 0.387 / 0.455 the same
# closed form gives 1.31 as the ceiling and 1.22 for a single shared slope.


def shrink_log2(y_log2, slope: float = None, pred_mean=None, target_mean=None):
    """Apply the shrinkage map to an (n, 3) matrix of log2 predictions.

    Defaults to the frozen constants above. A non-positive slope is refused
    rather than clamped: a zero slope writes the constant predictor, which scores
    zero on every block, and a negative one reverses every ranking the model
    earned. Either means the derivation went wrong and must not reach a file.
    """
    s = SHRINK_SLOPE if slope is None else float(slope)
    pm = np.asarray(PRED_MEAN if pred_mean is None else pred_mean, dtype=float)
    tm = np.asarray(TARGET_MEAN if target_mean is None else target_mean, dtype=float)
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(
            f"shrink slope {s} is not strictly positive; a zero slope is the constant "
            f"predictor (zero on every block) and a negative one reverses the ranking. "
            f"Re-derive with experiments/submitgpu_shrink.py.")
    p = np.asarray(y_log2, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"expected an (n, 3) log2 matrix, got {p.shape}")
    return tm[None, :] + s * (p - pm[None, :])
