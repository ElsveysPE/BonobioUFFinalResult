"""The fitted estimator: a blend of three LightGBM regressors with a two-stage arm.

One model per channel, rows with an unobserved channel dropped for that channel
only (task_spec.md section 2). Fitting happens in log2 space and the exponential
is applied at write time, per section 5.

Why LightGBM rather than the reference pipeline: experiments/lgbm_confirm.py
measured 32.38 +- 0.77 of 75 against the reference pipeline's 17.24 on identical
columns and identical folds, over 3 repeats of cluster-grouped 5-fold. Both arms
passed the leak check and the gain was present in every family above 30 rows, not
only in Picornaviridae.

Why a blend rather than that regressor alone: the scorer asks two questions per
channel and one regression fitted to every row by squared error answers neither
directly. Block 1 is an AUPRC over all items, a detection problem; blocks 2 and 3
are a rank and an RMSE over the positives only. The second arm answers them
separately -- `p` a classifier on `y > 0`, `m` a regressor on the positives alone
-- and the submission is `BLEND_ALPHA * direct + (1 - BLEND_ALPHA) * (p * m)` in
log2 space. Ten paired seeds put it at +1.69 of 75 on cluster folds and +0.73 on
homology-disjoint ones, same sign in every seed; see src/pipeline/config.py for
the numbers and for why a gain under the resolution floor is still taken.

Setting BLEND_ALPHA to 1.0 reduces this to the single-regressor submission
exactly, including the artifact contract, which is the fallback if the second
arm ever misbehaves.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.pipeline import config  # noqa: E402


def _make(seed: int):
    import lightgbm as lgb
    p = config.LGBM_PARAMS
    return lgb.LGBMRegressor(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"],
        min_child_samples=p["min_child"],
        colsample_bytree=p["colsample"],
        subsample=0.8,
        subsample_freq=1,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    )


def _make_detector(seed: int):
    """Stage A: is this item active at all. Serves block 1."""
    import lightgbm as lgb
    p = config.TWO_STAGE_PARAMS
    return lgb.LGBMClassifier(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"], min_child_samples=p["min_child"],
        colsample_bytree=p["colsample"], subsample=0.8, subsample_freq=1,
        random_state=seed, verbose=-1, n_jobs=4,
    )


def _make_magnitude(seed: int):
    """Stage B: how large among the actives. Serves blocks 2 and 3."""
    import lightgbm as lgb
    p = config.TWO_STAGE_PARAMS
    return lgb.LGBMRegressor(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"], min_child_samples=p["min_child"],
        colsample_bytree=p["colsample"], subsample=0.8, subsample_freq=1,
        random_state=seed, verbose=-1, n_jobs=4,
    )


def _make_gate_magnitude(seed: int):
    """The gate's own magnitude head: Huber, low capacity, actives only.

    A separate estimator from `_make_magnitude` on purpose. The blend's `m` is
    multiplied by a probability and is never asked to carry a scale; the gate's
    `m` is asked for nothing else, and the objective and capacity that serve the
    two are not the same. See src/pipeline/config.py GATE_* for the measurement.
    """
    import lightgbm as lgb
    p = config.GATE_MAG_PARAMS
    return lgb.LGBMRegressor(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"], min_child_samples=p["min_child"],
        colsample_bytree=p["colsample"], objective=p["objective"], alpha=p["alpha"],
        subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=4,
    )


@dataclass
class IresModel:
    """Three per-channel regressors plus the provenance needed to trust them."""

    estimators: list = field(default_factory=list)
    width: int = config.EXPECTED_WIDTH
    n_windows: int = config.N_WINDOWS
    seed: int = config.SEED
    n_train_rows: int = 0
    n_train_groups: int = 0
    # The hyper-parameters this instance was actually fitted with, recorded at
    # fit time. `width` alone does not identify a model: an artifact fitted with
    # a different learning rate, tree count or seed has the right width and the
    # wrong predictions, and loading it would submit a plausible file from a
    # model nobody chose. See `check_matches_config`.
    params: dict = field(default_factory=dict)
    # Fallback level per channel, used only if a channel has no training rows at
    # all. Never reached on the organisers' file; present so predict() cannot
    # emit a NaN.
    fallback: tuple = (0.0, 0.0, 0.0)
    # The second arm. One classifier and one positives-only regressor per
    # channel, plus the constants used when a channel cannot support a stage.
    detectors: list = field(default_factory=list)
    magnitudes: list = field(default_factory=list)
    detect_fallback: tuple = (0.0, 0.0, 0.0)
    magnitude_fallback: tuple = (0.0, 0.0, 0.0)
    blend_alpha: float = config.BLEND_ALPHA
    # The detector gate. Empty unless `fit` was called with gating enabled, so an
    # artifact fitted without it predicts exactly what it predicted when saved.
    gate_magnitudes: list = field(default_factory=list)
    gate_enabled: bool = False
    gate_t: float = config.GATE_T
    gate_tau: float = config.GATE_TAU

    def fit(self, X: np.ndarray, y: np.ndarray, n_groups: int = 0,
            with_gate: bool = None) -> "IresModel":
        """`with_gate=True` fits the gate's magnitude head even when the config
        has gating off, so one fit can serve both arms of a paired comparison.
        It does not switch the gate on: `predict_log2` decides that."""
        if X.shape[1] != self.width:
            raise ValueError(f"fit got {X.shape[1]} columns, expected {self.width}")
        self.estimators = []
        fb = []
        for c in range(3):
            m = np.isfinite(y[:, c])
            fb.append(float(np.nanmean(y[m, c])) if m.any() else 0.0)
            est = _make(self.seed + c) if m.any() else None
            if est is not None:
                est.fit(X[m], y[m, c])
            self.estimators.append(est)
        self.fallback = tuple(fb)

        # --- second arm: detection, then magnitude among the actives ---------
        # Seeded like the first arm, seed + c per channel, so the whole artifact
        # is reproducible from a single config.SEED.
        self.detectors, self.magnitudes = [], []
        dfb, mfb = [], []
        for c in range(3):
            obs = np.isfinite(y[:, c])
            Xc, yc = X[obs], y[obs, c]
            pos = yc > 0
            n_pos, n_neg = int(pos.sum()), int((~pos).sum())

            # Stage A needs both classes present to be a classifier at all.
            if n_pos >= config.TWO_STAGE_MIN_POS and n_neg >= config.TWO_STAGE_MIN_POS:
                det = _make_detector(self.seed + c)
                det.fit(Xc, pos.astype(int))
            else:
                det = None
            dfb.append(float(pos.mean()) if len(pos) else 0.0)
            self.detectors.append(det)

            # Stage B sees only the positives, which is the point: the inactive
            # rows never enter blocks 2 and 3.
            if n_pos >= config.TWO_STAGE_MIN_POS:
                mag = _make_magnitude(self.seed + c)
                mag.fit(Xc[pos], yc[pos])
            else:
                mag = None
            mfb.append(float(yc[pos].mean()) if n_pos else 0.0)
            self.magnitudes.append(mag)
        self.detect_fallback = tuple(dfb)
        self.magnitude_fallback = tuple(mfb)
        self.blend_alpha = float(config.BLEND_ALPHA)

        # --- the gate's magnitude head, fitted on the actives alone -----------
        want_gate = config.GATE_ENABLED if with_gate is None else bool(with_gate)
        self.gate_magnitudes = []
        if want_gate:
            for c in range(3):
                obs = np.isfinite(y[:, c])
                Xc, yc = X[obs], y[obs, c]
                pos = yc > 0
                if int(pos.sum()) >= config.TWO_STAGE_MIN_POS:
                    g = _make_gate_magnitude(self.seed + c)
                    g.fit(Xc[pos], yc[pos])
                else:
                    g = None
                self.gate_magnitudes.append(g)
        self.gate_enabled = bool(config.GATE_ENABLED)
        self.gate_t = float(config.GATE_T)
        self.gate_tau = float(config.GATE_TAU)

        self.n_train_rows = int(len(X))
        self.n_train_groups = int(n_groups)
        self.params = dict(config.LGBM_PARAMS)
        self.params["seed"] = self.seed
        self.params["n_windows"] = self.n_windows
        # The blend weight and the second arm's settings change the predictions
        # as surely as the first arm's do, so they are recorded on the artifact
        # and checked against the config for exactly the same reason.
        self.params["blend_alpha"] = float(config.BLEND_ALPHA)
        self.params["two_stage_min_pos"] = int(config.TWO_STAGE_MIN_POS)
        for k, v in config.TWO_STAGE_PARAMS.items():
            self.params[f"ts_{k}"] = v
        # The gate changes the predictions as surely as anything else here, so it
        # is recorded on the artifact and checked against the config for exactly
        # the same reason -- a loaded artifact fitted with the gate on and a
        # config with it off would submit a file nobody chose.
        self.params["shrink_enabled"] = bool(config.SHRINK_ENABLED)
        if config.SHRINK_ENABLED:
            self.params["shrink_slope"] = float(config.SHRINK_SLOPE)
            self.params["shrink_select"] = str(config.SHRINK_SELECT)
            if config.SHRINK_SELECT == "pinned":
                self.params["shrink_offsets"] = tuple(
                    float(x) for x in config.SHRINK_OFFSETS)
        self.params["gate_enabled"] = bool(config.GATE_ENABLED)
        if config.GATE_ENABLED:
            self.params["gate_t"] = float(config.GATE_T)
            self.params["gate_tau"] = float(config.GATE_TAU)
            for k, v in config.GATE_MAG_PARAMS.items():
                self.params[f"gate_{k}"] = v
        return self

    def check_matches_config(self) -> list:
        """Differences between this artifact and the current config.

        Returns a list of human-readable strings, empty when the artifact was
        fitted with exactly the settings in src/pipeline/config.py. A loaded
        model whose width happens to match but whose hyper-parameters do not is
        the quiet failure this exists for: the submission would be written from
        a model nobody chose, and every other check in the pipeline would pass.

        An artifact saved before `params` existed carries an empty dict; that is
        reported as unknown rather than as agreement, because silence is not
        evidence.
        """
        if not self.params:
            return ["the artifact records no hyper-parameters, so it predates "
                    "this check and cannot be shown to match the current config"]
        want = dict(config.LGBM_PARAMS)
        want["seed"] = config.SEED
        want["n_windows"] = config.N_WINDOWS
        want["blend_alpha"] = float(config.BLEND_ALPHA)
        want["two_stage_min_pos"] = int(config.TWO_STAGE_MIN_POS)
        for k, v in config.TWO_STAGE_PARAMS.items():
            want[f"ts_{k}"] = v
        want["shrink_enabled"] = bool(config.SHRINK_ENABLED)
        if config.SHRINK_ENABLED:
            want["shrink_slope"] = float(config.SHRINK_SLOPE)
            want["shrink_select"] = str(config.SHRINK_SELECT)
            if config.SHRINK_SELECT == "pinned":
                want["shrink_offsets"] = tuple(
                    float(x) for x in config.SHRINK_OFFSETS)
        want["gate_enabled"] = bool(config.GATE_ENABLED)
        if config.GATE_ENABLED:
            want["gate_t"] = float(config.GATE_T)
            want["gate_tau"] = float(config.GATE_TAU)
            for k, v in config.GATE_MAG_PARAMS.items():
                want[f"gate_{k}"] = v
        # An artifact fitted before the gate and the shrink existed records
        # neither key. Both default to off and off is what that artifact was
        # fitted under, so absence here IS agreement -- unlike every other key,
        # where absence means the setting is unknown. Without this, every
        # artifact on anyone's disk starts refusing to load the moment these two
        # flags appear, with both of them off and nothing about the predictions
        # changed. The keys are still compared when the flag is on.
        off_by_default = {"gate_enabled": False, "shrink_enabled": False}
        out = []
        for k in sorted(set(want) | set(self.params)):
            a, b = self.params.get(k, "<absent>"), want.get(k, "<absent>")
            if a == "<absent>" and k in off_by_default and b is off_by_default[k]:
                continue
            if a != b:
                out.append(f"{k}: artifact {a!r}, config {b!r}")
        if self.width != config.EXPECTED_WIDTH:
            out.append(f"width: artifact {self.width}, config {config.EXPECTED_WIDTH}")
        return out

    def predict_log2(self, X: np.ndarray, gate: bool = None,
                     gate_t: float = None, gate_tau: float = None,
                     shrink: bool = None, shrink_slope: float = None,
                     shrink_select: str = None) -> np.ndarray:
        """(n, 3) predictions in log2 space.

        `gate`, `gate_t` and `gate_tau` override the artifact's own settings, for
        sweeping the gate without refitting. Left alone, the artifact predicts
        what it was fitted to predict.
        """
        if X.shape[1] != self.width:
            raise ValueError(
                f"predict got {X.shape[1]} columns but the model was fitted on "
                f"{self.width}. The anchored window grid is a function of the "
                f"shortest sequence in the batch -- see src/pipeline/config.py -- "
                f"so this is a feature-layout mismatch, not a resizable argument.")
        direct = np.zeros((len(X), 3), dtype=np.float64)
        for c, est in enumerate(self.estimators):
            direct[:, c] = self.fallback[c] if est is None else est.predict(X)

        a = float(getattr(self, "blend_alpha", 1.0))
        if a >= 1.0 or not self.detectors:
            # Either the blend is switched off in config, or this artifact was
            # fitted before the second arm existed. An old artifact must keep
            # predicting exactly what it predicted when it was saved, so it is
            # served by the first arm alone rather than silently blended with
            # stages it never had.
            out = direct
        else:
            second = np.zeros_like(direct)
            for c in range(3):
                det = self.detectors[c] if c < len(self.detectors) else None
                mag = self.magnitudes[c] if c < len(self.magnitudes) else None
                p = (np.full(len(X), self.detect_fallback[c]) if det is None
                     else det.predict_proba(X)[:, 1])
                m = (np.full(len(X), self.magnitude_fallback[c]) if mag is None
                     else mag.predict(X))
                second[:, c] = p * m
            out = a * direct + (1.0 - a) * second

        # --- the gate -------------------------------------------------------
        # Applied to whatever `out` is above, because the blend is what the gate
        # falls back to on a row that does not look active: it is the arm that
        # ranks the inactive rows and carries the cross-channel differentials,
        # and the measurement that justifies the gate used it as the base.
        want = self.gate_enabled if gate is None else bool(gate)
        if want and getattr(self, "gate_magnitudes", None):
            t = self.gate_t if gate_t is None else float(gate_t)
            tau = self.gate_tau if gate_tau is None else float(gate_tau)
            if tau <= 0:
                raise ValueError(f"gate_tau must be positive, got {tau}")
            gated = out.copy()
            for c in range(3):
                mg = self.gate_magnitudes[c] if c < len(self.gate_magnitudes) else None
                det = self.detectors[c] if c < len(self.detectors) else None
                if mg is None or det is None:
                    continue
                p = np.clip(det.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
                g = 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) - t) / tau))
                gated[:, c] = out[:, c] + g * (mg.predict(X) - out[:, c])
            out = gated
        elif want:
            raise ValueError(
                "gating was requested but this model carries no gate magnitude "
                "heads. An artifact fitted with GATE_ENABLED off has none, and "
                "predicting without them would silently serve the ungated arm.")

        # --- shrink to the benchmark's active-set spread --------------------
        # One shared slope, three per-channel offsets: the only family blocks 1,
        # 2 and 4 cannot see. See src/pipeline/config.py SHRINK_* for the leaflet
        # quotation this rests on and for why the gain is unverifiable here.
        if config.SHRINK_ENABLED if shrink is None else bool(shrink):
            a_s = config.SHRINK_SLOPE if shrink_slope is None else float(shrink_slope)
            if a_s <= 0:
                raise ValueError(f"shrink slope must be positive, got {a_s}")
            shrunk = out.copy()
            how = config.SHRINK_SELECT if shrink_select is None else str(shrink_select)
            if how not in ("pinned", "value", "detector"):
                raise ValueError(f"shrink selector must be 'pinned', 'value' or "
                                 f"'detector', got {how!r}")
            if how == "pinned":
                # Four numbers and no selection: final_c = a * v_c + b_c. Nothing
                # here depends on the benchmark's class balance, on a classifier,
                # or on which rows the file happens to contain.
                for c in range(3):
                    shrunk[:, c] = a_s * out[:, c] + config.SHRINK_OFFSETS[c]
                out = shrunk
                if not np.isfinite(out).all():
                    raise ValueError("model produced non-finite predictions")
                return out
            for c in range(3):
                # The offset has to be centred on the active set, and the active
                # set is unknown at prediction time. Centring on EVERY row is not
                # a conservative fallback -- it is wrong by the gap between the
                # two populations, which is over 1.0 in log2 on the two
                # low-prevalence channels and wipes them out. So a stand-in is
                # selected, and the default stand-in needs no classifier.
                if how == "value":
                    score = out[:, c]
                    k = max(config.SHRINK_MIN_ROWS,
                            int(round(config.SHRINK_PI[c] * len(X))))
                else:
                    det = self.detectors[c] if c < len(self.detectors) else None
                    if det is None:
                        raise ValueError(
                            f"shrink selector 'detector' needs a classifier for "
                            f"channel {c} and this model has none. Use "
                            f"SHRINK_SELECT='value', which costs 0.14 points and "
                            f"no modelling stage.")
                    score = det.predict_proba(X)[:, 1]
                    sel = score >= config.SHRINK_P_CUT
                    k = (int(sel.sum()) if int(sel.sum()) >= config.SHRINK_MIN_ROWS
                         else max(config.SHRINK_MIN_ROWS,
                                  int(round(self.detect_fallback[c] * len(X)))))
                k = min(max(k, 1), len(X))
                sel = np.zeros(len(X), dtype=bool)
                sel[np.argsort(-score)[:k]] = True
                mu = float(out[sel, c].mean())
                shrunk[:, c] = config.KAPPA[c] + a_s * (out[:, c] - mu)
            out = shrunk

        if not np.isfinite(out).all():
            raise ValueError("model produced non-finite predictions")
        return out


def fit_predict_factory(seed: int = config.SEED):
    """`fit_predict(X_tr, y_tr, X_te) -> (n_te, 3)`, for common.cv.grouped_oof.

    The CV harness and the submission must fit the same estimator or the measured
    score describes something other than what is submitted, so both go through
    this one factory.
    """
    def fit_predict(X_tr, y_tr, X_te):
        m = IresModel(seed=seed, width=X_tr.shape[1])
        m.fit(X_tr, y_tr)
        return m.predict_log2(X_te)
    return fit_predict


def recommend_shrink_slope(r, s, r_hi=None, r_lo=0.1247, grid=None,
                           min_block3=0.25, mean_active=None, kappa=None):
    """The shared shrink slope implied by a refit, or a refusal.

    `config.SHRINK_SLOPE` is NOT a property of this repository. It is
    `r_c * R_hi_c / s_c` collapsed to one shared value, so it belongs to the
    exact arm it was measured on: change the predictions and it is wrong. This
    function is the recomputation, so nobody has to exercise judgement about it
    late at night.

    r: (3,) within-active Pearson correlation of the arm's OUT-OF-FOLD
       predictions with the truth, per channel. In-sample values are inflated
       and would pick a slope that is too large.
    s: (3,) standard deviation of those same out-of-fold predictions over the
       training actives of each channel.

    Returns (slope, report) where `report["ship"]` is the hard gate. It is False,
    and the flag must stay off, when the maximising slope is not positive, when
    no channel's implied error lands under its bar, or when the implied block 3
    is below `min_block3` points. The last condition matters because a slope can
    land a channel a hair under its bar and earn 0.003 points: the component
    then pays nothing and all it does is move numbers nobody has checked, which
    is a bad trade against a transform whose benefit cannot be verified.

    The objective is the sum of the three CLIPPED block-3 terms, not total RMSE:
    a channel under its bar already earns full marks and a hopeless channel
    earns nothing however much it improves, so the optimum deliberately
    sacrifices the worst channel. Minimising total RMSE picks a different and
    worse slope.
    """
    import numpy as _np
    r = _np.asarray(r, dtype=float)
    s = _np.asarray(s, dtype=float)
    hi = _np.asarray([0.4911, 0.6976, 0.3858] if r_hi is None else r_hi, dtype=float)
    if r.shape != (3,) or s.shape != (3,) or hi.shape != (3,):
        raise ValueError("r, s and r_hi must each carry one value per channel")
    if not (s > 0).all():
        raise ValueError(f"predicted spread must be positive in every channel, got {s}")
    if grid is None:
        grid = _np.linspace(0.001, 3.0, 3000)

    def _rmse(a):
        return _np.sqrt(_np.maximum(0.0, a * a * s ** 2 + hi ** 2
                                    - 2.0 * a * r * s * hi))

    def _pts(a):
        return _np.clip((hi - _rmse(a)) / (hi - r_lo), 0.0, 1.0) * 5.0

    best = max(grid, key=lambda a: _pts(a).sum())
    rmse, pts = _rmse(best), _pts(best)
    under = rmse < hi
    report = {
        "slope": float(best),
        "offsets_from_mean": "b_c = kappa_c - slope * mean(prediction | training "
                             "actives); pass mean_active to have them computed",
        "per_channel_optimum": (r * hi / s).tolist(),
        "rmse": rmse.tolist(),
        "points": pts.tolist(),
        "block3": float(pts.sum()),
        "channels_under_bar": under.tolist(),
        "min_block3": float(min_block3),
        "ship": bool(best > 0.0 and under.any()
                     and float(pts.sum()) >= float(min_block3)),
    }
    if mean_active is not None:
        kap = _np.asarray((0.8518, 1.0658, 0.6422) if kappa is None else kappa,
                          dtype=float)
        ma = _np.asarray(mean_active, dtype=float)
        if ma.shape != (3,):
            raise ValueError("mean_active must carry one value per channel")
        report["offsets"] = (kap - best * ma).tolist()
    if not report["ship"]:
        report["why_not"] = (
            "the maximising slope is not positive" if best <= 0.0 else
            "no channel's implied error lands under its bar, so the component "
            "cannot score" if not under.any() else
            f"the implied block 3 is {pts.sum():.3f} points, below the "
            f"{min_block3} the component has to clear to be worth switching on")
    return float(best), report
