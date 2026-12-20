"""Frozen constants for the submission pipeline.

Everything that would otherwise be inferred from whichever file happens to be in
front of the code lives here instead. The reason is narrow and specific: the
feature width of `common.features.ires_lowdim_matrix` is a function of the
SHORTEST sequence in the batch (see `anchored_window_count`). Train on 1686 rows
whose minimum is 300 nt and you get 29 anchored windows; hand the same function a
benchmark whose shortest sequence is 250 nt and you get 24, a 379-column matrix
where the model expects 499, and either a loud shape error or -- if a stale model
is reloaded -- silently misaligned columns. So the window count is pinned, not
probed, and the model refuses to predict on a matrix of the wrong width.

task_spec.md section 1 guarantees 300 <= |s| <= 1000, so 29 is also what the
benchmark should produce on its own. Pinning costs nothing and removes the class.
"""
from __future__ import annotations

SEED = 0

# ---------------------------------------------------------------- features
# anchored_window_count(300, window=20, step=10) == 29, which is also the cap.
N_WINDOWS = 29
WINDOW = 20
STEP = 10
# 29 windows * 16 dinucleotides + 35-column composition core
EXPECTED_WIDTH = 499
# A sequence shorter than this cannot fill 29 windows. task_spec.md forbids it;
# if the benchmark contains one anyway the pipeline pads rather than reshapes,
# and says so.
MIN_LEN = WINDOW + STEP * (N_WINDOWS - 1)  # 300

# ---------------------------------------------------------------- columns
# Channel order is pinned by the kappa reproduction in RESULTS.md section 1(c):
# ch1 = mtubes, ch2 = tcell, ch3 = hepa. Do not reorder.
REL_COLS = ["rel_mtubes", "rel_tcell", "rel_hepa"]
ACTIVE_COLS = ["active_mtubes", "active_tcell", "active_hepa"]
# SETTLED 2026-12-19 by the organisers' own files. Their
# Submission/submission_template.csv header is exactly
#   guid,sequence,rel_mtubes,rel_tcell,rel_hepa
# and Submission/scoring_leaflet.pdf tabulates the same three under "submission
# column", with R_hi and kappa matching task_spec.md to four decimals.
# `ch1`/`ch2`/`ch3` appears NOWHERE in the organisers' material: it is our own
# task_spec.md's paraphrase. So rel_* is the real contract and the spec's
# spelling is the fallback, not the other way round. Both are still accepted on
# read and the template's own header still wins on write (see `writer.py`),
# because the template could change before Sunday and a file that matches
# whatever arrives is worth more than a file that matches what we expected.
SUBMISSION_ALIASES = {
    "ch1": "rel_mtubes",
    "ch2": "rel_tcell",
    "ch3": "rel_hepa",
}

# ---------------------------------------------------------------- model
# common/models.py:lgbm defaults, restated here so the submission does not move
# when somebody retunes the library. experiments/lgbm_confirm.py measured these
# at 32.38 +- 0.77 of 75 under cluster-grouped 5-fold, 3 repeats.
LGBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=15,
    min_child=20,
    colsample=0.3,
    seed=SEED,
)

# ------------------------------------------------- the two-stage second arm
# The submitted prediction is a blend of the single regressor above with a
# detection-times-magnitude arm, in log2 space:
#
#     BLEND_ALPHA * direct + (1 - BLEND_ALPHA) * (p * m)
#
# The scorer asks two questions per channel and the single regressor answers
# neither of them directly: block 1 is AUPRC over every item, a detection
# problem, and blocks 2 and 3 are a rank and an RMSE over the positives only,
# where the inactive rows never enter. So `p` is a classifier on `y > 0` over
# every observed row, and `m` a regressor on the positives alone.
#
# Measured over ten seeds, both arms computed inside each seed so the comparison
# is paired (experiments/seed_bank.py, RESULTS.md section 11):
#
#     cluster folds   direct 32.39 +- 0.44   blend 34.08 +- 0.45   +1.69
#                     SE 0.113, 95% CI [+1.47, +1.91], same sign 10/10
#     hom20 folds     direct 29.75 +- 0.36   blend 30.48 +- 0.28   +0.73
#                     SE 0.082, 95% CI [+0.57, +0.89], same sign 10/10
#
# The gain is under this benchmark's 2.4-point resolution floor and is taken
# anyway: the floor is the spread of the score over *which* rows we are handed,
# not evidence the change is neutral, and a move with that interval raises the
# expected score with no realistic chance of lowering it. It is not a result to
# claim, only the better of two arms.
#
# BLEND_ALPHA = 0.25 was the best of 0.25 / 0.50 / 0.75 on three seeds
# (experiments/rank_transfer.py); the weight moves the ordering partway, which
# is the only thing block 4 responds to, while keeping most of what the aligned
# objectives buy on block 2. Setting it to 1.0 restores the single-regressor
# submission exactly, which is the fallback if anything here misbehaves.
BLEND_ALPHA = 0.25

# Both stages use the direct head's hyper-parameters. They were not retuned:
# tuning the two stages separately is a settled negative over seven seeds,
# -1.88 of 75 with the same sign every time (RESULTS.md section 11.1).
TWO_STAGE_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=15,
    min_child=20,
    colsample=0.3,
    seed=SEED,
)

# Below this many positives (or negatives) in a channel, that stage is not
# fitted and a constant is used instead. The training file has 207, 300 and 895
# positives, so this is a guard for a re-fit on a subset, not a live path.
TWO_STAGE_MIN_POS = 12

# ------------------------------------------------- the detector gate (off)
# A third shape for the same two stages, measured on this branch and NOT in the
# submission. `wiki/findings/approach-magnitude.md` has the numbers.
#
# The blend above multiplies a magnitude by a probability, which cannot preserve
# the magnitude's scale: on the actives -- the only rows block 3 looks at -- it
# shrinks every prediction towards zero by a factor that has nothing to do with
# the response. The gate replaces the product with a choice. Where a row looks
# active it follows a magnitude head fitted on the actives alone; where it does
# not it follows the blend above, which is what ranks the inactive rows and
# carries the cross-channel differentials:
#
#     g   = sigmoid((logit p_c - GATE_T) / GATE_TAU)
#     out = blend + g * (m_gate - blend)
#
# `m_gate` is a SECOND magnitude head, not the blend's `m`: a Huber objective at
# a fifth of the trees and half the leaves, which ranks the actives better than
# the squared-error head at every capacity tried (Spearman among actives
# 0.28 / 0.50 / 0.53 against 0.21 / 0.47 / 0.49).
#
# Measured over 8 seeds of cluster-grouped 5-fold, every arm fitted on identical
# folds so the comparison is paired, with no recalibration applied:
#
#     blend 34.08 +- 0.09   gated 35.09 +- 0.08   +1.004 +- 0.075, 8/8 seeds
#
# That figure is from experiments/magnitude_bank.py's own loop at 5 folds x ONE
# repeat, recombining cached components, base 34.08. Measured again on this very
# class through experiments/gate_pipeline.py at 5 folds x THREE repeats, the
# repository's usual protocol, base 34.78, it is +1.180 +- 0.077, also 8/8 and
# also at t = -3.0, tau = 1.5. Both are real and the difference is the repeat
# count; the three-repeat number is the comparable one and the table in
# wiki/findings/approach-magnitude.md section 6 is the run behind it.
#     block 1 13.26 -> 13.01, block 2 6.34 -> 7.45,
#     block 3  0.00 ->  0.15, block 4 14.48 -> 14.48
#
# The gain is block 2, the rank over the positives, which was the weakest scored
# block. It is NOT a block 3 result: block 3 has a ceiling of roughly 0.6 of 15
# at our rank correlation among the actives, and the myotube channel would need
# a correlation of 0.67 against our 0.28.
#
# Off by default. The absolute level above was measured in this branch's own loop
# at one repeat and does not compare to the numbers measured through
# `common.cv.grouped_oof` at three; turning this on changes the submission and
# needs its own measurement on the shipping path first.
GATE_ENABLED = False
GATE_T = -2.0          # gate centre, on the logit of the detector probability
GATE_TAU = 1.5         # gate width; larger is softer
GATE_MAG_PARAMS = dict(
    n_estimators=150,
    learning_rate=0.05,
    num_leaves=7,
    min_child=10,
    colsample=0.3,
    objective="huber",
    alpha=0.5,
    seed=SEED,
)

# ------------------------------------- shrinking to the benchmark's spread
# The published constants come from two different row sets, and the scoring
# leaflet says so in as many words (Submission/scoring_leaflet.pdf, page 2):
#
#   "R_hi is the log2 RMSE, ON THE TRUE ACTIVES OF THE BENCHMARK, of the
#    constant predictor y_hat = kappa_c, where kappa_c is the mean log2
#    activity of the TRAINING actives."
#
# That is checkable and it checks out. kappa reproduces from the training
# actives to four decimals. R_hi does not: the constant-kappa predictor's RMSE
# on the training actives is 0.6614 / 0.7677 / 0.4345 against the published
# 0.4911 / 0.6976 / 0.3858, so it is 35 / 10 / 13 percent too large. Since
# R_hi^2 = Var_bench(y | active) + (mean_bench - kappa)^2, the benchmark's
# active-set spread is AT MOST R_hi, and ours is a tenth to a third wider.
#
# The consequence: the spread our predictions should be shrunk to is set by
# R_hi, not by our own actives. With prediction kappa_c + a * (v_c - mu_c) and
# within-active correlation r_c, the error on the benchmark minimises at
# a_c = r_c * R_hi_c / sd(v_c | active), giving RMSE = R_hi_c * sqrt(1 - r_c^2).
# Under one SHARED slope -- which is what blocks 1, 2 and 4 permit -- the
# expected block 3 is:
#
#     blend alone        a = 0.522   1.44 of 15   (0.00 / 0.49 / 0.95)   <- pinned
#     blend + the gate   a = 0.786   1.80 of 15   (0.00 / 0.70 / 1.11)
#
# This gain CANNOT BE SEEN IN CROSS-VALIDATION, because our own actives are the
# set it does not apply to. What cross-validation does show is that blocks 1, 2
# and 4 are bit-identical under it -- the transform is a shared slope with
# per-channel offsets, the only family those three blocks are blind to -- and
# block 3 clips at zero. So against shipping unshrunk the downside is nothing
# and the upside is unverifiable. That asymmetry is the whole case; it is not
# evidence, and it is recorded here as a bet rather than as a measurement.
#
# If kappa is off the benchmark's active mean by 0.1 / 0.2 / 0.3 in log2 the
# expected gain falls to 1.72 / 1.43 / 0.90 and stays positive.
#
# Off by default: it changes the submitted numbers.
SHRINK_ENABLED = False
# MATCHED TO GATE_ENABLED. The slope is r_c * R_hi_c / s_c collapsed to one
# shared value and s_c is the predicted spread, so it belongs to the arm it was
# measured on. The gate is off, so what is pinned here is the UNGATED blend's
# value. If the gate is ever switched on, both this and SHRINK_OFFSETS must move
# to the gated arm's numbers or the transform is simply wrong:
#
#     ungated blend   slope 0.522   offsets (0.8290, 0.7048, 0.4058)   1.44
#     gated, -3.0/1.5 slope 0.786   offsets (0.4485, 0.3177, 0.1760)   1.80
#
# `model.recommend_shrink_slope(r, s, mean_active=...)` recomputes both for any
# other arm and refuses when the result cannot pay.
SHRINK_SLOPE = 0.522
# Published, from the leaflet's own table, in the pinned channel order.
KAPPA = (0.8518, 1.0658, 0.6422)
# Which rows stand in for "the benchmark's actives" when the offset is set. The
# true set is unknown at prediction time, so something has to select a stand-in.
#
#   "value"     the top `SHRINK_PI[c] * n` rows by the submitted value itself.
#               Needs nothing but the predictions and three prevalence numbers.
#   "detector"  rows the classifier puts above SHRINK_P_CUT. Slightly better and
#               NOT PORTABLE: submit_gpu/ has no classifier, and building one
#               into the path that writes the submission is a worse trade than
#               the 0.14 points it is worth.
#
# Measured over 8 seeds, including the bias each rule actually incurs against the
# mean of our predictions over the true actives:
#
#   detector, p >= 0.5                     block 3 = 1.75
#   top pi by the submitted value          block 3 = 1.61
#   all rows                               block 3 = 0.88
#
# The last is the one to avoid: centring on every row puts the offset 1.07 and
# 1.27 in log2 too high on myotube and T-cell, wiping both out, and the surviving
# 0.88 is carried entirely by hepatocyte, whose prevalence is 56% so its mean
# over all rows happens not to be far off. "value" works because the submitted
# number already ranks the actives well -- that is what block 1 measures.
#   "pinned"    the offsets are constants, measured once from this arm's
#               out-of-fold predictions: b_c = kappa_c - a * mean of the
#               prediction over the TRUE training actives. No selection at
#               prediction time, no prevalence, no classifier, and the whole
#               transform is four numbers somebody can check by hand. This is
#               the default.
#
# Sensitivity, because each rule fails in its own way and both failures are
# invisible until the benchmark is scored:
#
#   "pinned"  1.44 ungated (1.81 gated), and it needs the mean of our prediction over the benchmark's
#             actives to match the training one. A drift of 0.1 / 0.2 / 0.3 in
#             log2 takes it to 1.58 / 0.95 / 0.32. That is the same same-pool
#             assumption the cluster folds already rest on, no weaker.
#   "value"   1.61 at the training prevalence, and it needs that prevalence to be
#             roughly right. At half it gives 0.41, at a quarter nothing; at 1.25
#             and 1.5 times it gives 1.79 and 1.71, so the dangerous direction is
#             UNDER-estimating pi, which selects too few rows and puts the centre
#             too high. Another lane measured detection alone swinging 4.4 points
#             across plausible benchmark prevalences, so pi is not a safe input.
SHRINK_SELECT = "pinned"
# For "pinned". Measured over 8 seeds. On the UNGATED blend -- which is what is
# pinned, to match GATE_ENABLED -- the mean of the out-of-fold prediction over
# the true training actives is 0.0437 / 0.6916 / 0.4528, so with a = 0.522 the
# offsets are kappa_c - a * that. On the gated arm at -3.0 / 1.5 the mean is
# 0.5131 / 0.9518 / 0.5931 and the offsets would be (0.4485, 0.3177, 0.1760).
# Like the slope, these belong to the arm they were measured on, and the two must
# be changed together: a gated slope with ungated offsets is neither transform.
SHRINK_OFFSETS = (0.8290, 0.7048, 0.4058)
# Class prevalence per channel, from the training file: 207/1686, 300/1686,
# 895/1598. The leaflet says pi is computed from the benchmark at scoring time,
# so these are an estimate of a quantity we do not have, which is why the rule
# takes a fraction of the rows rather than a threshold on the value.
SHRINK_PI = (0.1228, 0.1779, 0.5601)
SHRINK_P_CUT = 0.5
SHRINK_MIN_ROWS = 10

# ---------------------------------------------------------------- CV
N_SPLITS = 5
N_REPEATS = 3

ARTIFACT_PATH = "artifacts/model.joblib"
