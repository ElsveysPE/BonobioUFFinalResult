"""Dual-mode (GPU primary + zero-GPU CPU fallback) IRES ensemble on clean kmer_6_4099 + 2-LM.

Architecture:
  - Sequence base: clean `kmer_6_4099` (4099 fixed-width cols, NO kmer1_4 dilution, NO ViennaRNA).
  - Pretrained RNA LMs (GPU mode): `RiNALMo-giga 650M` (3p150 + std + CLS) + `RNA-FM 99.5M`
    (CLS + 3p150 + mid_mean), compressed via strictly in-fold dual Ridge projections (18 features:
    3 levels + 3 active probs + 3 pairwise contrasts per LM) during training, and full-fit
    projections saved in the artifact for instant inference.
  - Learners: multi-seed bagged LightGBM + XGBoost trained with `pos_contrast`
    (positive-upweighted levels + masked per-pair Huber contrasts with closed-form LS
    reconciliation; preserves all 88 missing-hepa rows!).
  - Both GPU and CPU-only ensembles are stored in one self-contained artifact so Sunday inference
    automatically falls back to CPU-only (~2s, zero GPU) if CUDA is unavailable.
  - Also exposes per-channel positive-upweighted level heads (without contrast reconciliation)
    for the 9-point single-cell-type specialist bonus, with optional per-channel positive-set
    affine calibration fitted strictly on out-of-fold predictions when requested.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold
import xgboost as xgb

from common.fastridge import Decomp, RIDGE_ALPHAS

CONTRAST_PAIRS = [(0, 1), (0, 2), (1, 2)]
CONTRAST_LAM = 0.65
_D = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1]], dtype=np.float64)
_P_RECON = np.linalg.pinv(np.vstack([np.eye(3), np.sqrt(CONTRAST_LAM) * _D]))


def reconcile_pos_contrast(lvl: np.ndarray, d_hat: np.ndarray) -> np.ndarray:
    return np.hstack([lvl, np.sqrt(CONTRAST_LAM) * d_hat]) @ _P_RECON.T


@dataclass
class LinearProjectionBlock:
    """Stores standardized primal weights (D, 9) + intercepts (9,) for O(N*D) test-time projection."""

    name: str
    mean_: np.ndarray
    scale_: np.ndarray
    weights_: np.ndarray
    bias_: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return (Xs @ self.weights_ + self.bias_).astype(np.float32)


def _fit_ridge_9(X_fit: np.ndarray, T_fit: np.ndarray, g_fit: np.ndarray, name: str) -> LinearProjectionBlock:
    """Fit 9-target Ridge with inner 3-fold group CV alpha selection; return compact primal weights."""
    X_fit = np.asarray(X_fit, dtype=np.float64)
    mu = X_fit.mean(axis=0)
    sd = X_fit.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Xf = (X_fit - mu) / sd
    d = Xf.shape[1]
    W = np.zeros((d, 9), dtype=np.float64)
    b = np.zeros(9, dtype=np.float64)

    masks: dict[tuple[bool, ...], list[int]] = {}
    for k in range(9):
        masks.setdefault(tuple(np.isfinite(T_fit[:, k]).tolist()), []).append(k)

    for key, ks in masks.items():
        ok = np.array(key, dtype=bool)
        if not ok.any():
            continue
        Xm, Tm, gm = Xf[ok], T_fit[ok], g_fit[ok]
        n_sp = min(3, len(np.unique(gm)))
        if n_sp >= 2:
            in_sp = list(GroupKFold(n_splits=n_sp).split(Xm, groups=gm))
            mse = np.zeros((len(ks), len(RIDGE_ALPHAS)))
            for jtr, jva in in_sp:
                dc = Decomp(Xm[jtr])
                pr = dc.project(Xm[jva])
                for ki, k in enumerate(ks):
                    sol = dc.solve(Tm[jtr, k])
                    yv = Tm[jva, k]
                    for ai, a in enumerate(RIDGE_ALPHAS):
                        e = dc.predict(pr, sol, a) - yv
                        mse[ki, ai] += float(np.mean(e * e))
            best_a = [RIDGE_ALPHAS[int(np.argmin(mse[ki]))] for ki in range(len(ks))]
        else:
            best_a = [100.0] * len(ks)

        # Primal closed-form via SVD: w = V @ diag(s / (s^2 + a)) @ U.T @ yc
        xm_c = Xm.mean(axis=0)
        Xc = Xm - xm_c
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        for ki, k in enumerate(ks):
            yc = Tm[:, k]
            ym = float(yc.mean())
            a = float(best_a[ki])
            w_k = Vt.T @ ((s / (s * s + a)) * (U.T @ (yc - ym)))
            W[:, k] = w_k
            b[k] = ym - float(xm_c @ w_k)

    return LinearProjectionBlock(name=name, mean_=mu, scale_=sd, weights_=W, bias_=b)


def fit_infold_and_full_lm_projections(
    lm_blocks: list[tuple[str, np.ndarray]],
    y: np.ndarray,
    groups: np.ndarray,
    n_inner_splits: int = 4,
) -> tuple[np.ndarray, list[LinearProjectionBlock]]:
    """Build leakage-free inner-OOF LM projections for training trees + full-fit projectors for inference."""
    act = np.where(np.isfinite(y), (y > 0.0).astype(float), np.nan)
    T = np.column_stack([
        y, act,
        y[:, 0] - y[:, 1], y[:, 0] - y[:, 2], y[:, 1] - y[:, 2],
    ])
    n_uniq = len(np.unique(groups))
    if n_uniq < 2:
        raise ValueError(f"Need at least 2 distinct groups for inner OOF projections, got {n_uniq}")
    n_sp = min(n_inner_splits, n_uniq)
    inner_splits = list(GroupKFold(n_splits=n_sp).split(np.arange(len(y)), groups=groups))

    oof_cols = []
    projectors = []
    for name, M in lm_blocks:
        oof_m = np.zeros((len(y), 9), dtype=np.float32)
        for itr, iva in inner_splits:
            proj = _fit_ridge_9(M[itr], T[itr], groups[itr], name=name)
            oof_m[iva] = proj.transform(M[iva])
        full_proj = _fit_ridge_9(M, T, groups, name=name)
        oof_cols.append(oof_m)
        projectors.append(full_proj)

    return np.hstack(oof_cols).astype(np.float32), projectors


# --- Optional LambdaRank level heads (approach-3-B) --------------------------
# Blocks 1, 2 and 4 are orderings; the level heads predict a value and the order
# is read off afterwards. Block 2 is a Spearman over the true actives, so the
# metric is rank and the objective was not. Trained on EVERY observed row of the
# channel: `lrank_act`, trained on the actives alone, loses 2.05 on detection
# because 207 and 300 actives are too few to learn an order from.
# 32 bands, not 16: measured +0.394 of 75 (4 of 4 seeds) against squared error on
# submit_gpu's own features at lambda = 0.65, where 16 bands measured -0.125
# (1 of 3). The source lane reports the same direction on its own base, +0.23 for
# 32 over 16. Band count is the knob that mattered.
RANK_BUCKETS = 32
RANK_OBJECTIVE = "lambdarank"


def _rank_buckets(v: np.ndarray, k: int = RANK_BUCKETS) -> np.ndarray:
    """Graded relevance: k equal-count bands of the target.

    Spearman weights every pair equally, so `label_gain` is linear in the band
    and the truncation level is set past the row count; LightGBM's default
    (NDCG at 30) optimises the head of the list, which is not the metric.
    """
    q = np.quantile(v, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(q, v, side="left").astype(int)


def _rank_quantile_map(s_sorted: np.ndarray, y_sorted: np.ndarray,
                       s_new: np.ndarray) -> np.ndarray:
    """Put a ranker's score back on the channel's log2 scale without touching
    its order: percentile among the training scores, read off the training
    target's quantiles.

    The reconciliation stage mixes levels and differences in one least-squares
    problem, so it needs the three channels in the same units; a bare ranking
    score is scale-free per channel. The remap is NOT free. Name the base:

      * On THIS pipeline's features (k6_4099, lambda = 0.65, 32 bands, 4 seeds,
        experiments/remap_isolation_d.txt): raw beats remapped by +0.417 of 75,
        sd 0.297, 4 of 4. Remapped is +0.394 over squared error, raw is +0.811.
      * The figure "+0.613 against +0.822, costing 0.21 of 75 over 8 seeds"
        belongs to approach-3-B's own base (experiments/block3_target.py, base
        38.8923 of 75), NOT to this pipeline, and was quoted here for it by
        mistake. It is kept only as the other lane's result.

    Kept on by default as the conservative choice, because the lane that ported
    this into src/pipeline measured the remap the other way round there (+1.02
    with it against +0.59 without, 8 of 8) -- that pipeline has no contrast
    heads, so the remap is the only thing holding its block 4 up. On
    submit_gpu's own numbers rank_remap=False is the better-measured arm.
    """
    u = np.searchsorted(s_sorted, s_new, side="left") / max(len(s_sorted), 1)
    return np.quantile(y_sorted, np.clip(u, 0.0, 1.0))


@dataclass
class PosContrastTreeModel:
    """Single seed of 3 positive-upweighted level trees + 3 masked pairwise Huber contrast trees."""

    family: str  # "lgbm" or "xgb"
    seed: int
    level_models: list = field(default_factory=list)
    contrast_models: list = field(default_factory=list)
    # LambdaRank level heads; empty on every model fitted without use_rank, so an
    # artifact fitted before the field existed predicts what it predicted then.
    rank_models: list = field(default_factory=list)
    rank_maps: list = field(default_factory=list)   # (sorted scores, sorted target)
    rank_remap: bool = True
    rank_buckets: int = RANK_BUCKETS
    rank_objective: str = RANK_OBJECTIVE

    def fit(self, X: np.ndarray, y: np.ndarray, n_jobs: int = 8, use_gpu_xgb: bool = False,
            use_rank: bool = False, rank_remap: bool = True,
            rank_buckets: int = RANK_BUCKETS) -> "PosContrastTreeModel":
        self.level_models = []
        self.contrast_models = []
        self.rank_models = []
        self.rank_maps = []
        for c in range(3):
            m = np.isfinite(y[:, c])
            yc = y[m, c]
            w = np.where(yc > 0.0, 3.0, np.where(yc > -1.5, 1.8, 1.0))
            if self.family == "lgbm":
                reg = lgb.LGBMRegressor(
                    n_estimators=450, learning_rate=0.045, num_leaves=15,
                    min_child_samples=18, colsample_bytree=0.10, max_bin=63,
                    subsample=0.8, subsample_freq=1, reg_lambda=3.0,
                    random_state=self.seed + c, verbose=-1, n_jobs=n_jobs,
                )
            else:
                reg = xgb.XGBRegressor(
                    n_estimators=450, learning_rate=0.04, max_depth=4, min_child_weight=15,
                    colsample_bytree=0.10, max_bin=63, subsample=0.8, reg_lambda=5.0, reg_alpha=0.5,
                    tree_method="hist", device="cuda" if use_gpu_xgb else "cpu",
                    random_state=self.seed + c, n_jobs=n_jobs, verbosity=0,
                )
            reg.fit(X[m], yc, sample_weight=w)
            if self.family == "xgb" and use_gpu_xgb:
                reg.set_params(device="cpu")
            self.level_models.append(reg)

        for pi, (a, b) in enumerate(CONTRAST_PAIRS):
            m = np.isfinite(y[:, a]) & np.isfinite(y[:, b])
            ya, yb = y[m, a], y[m, b]
            w = np.where((ya > 0.0) | (yb > 0.0), 2.0, 1.0)
            if self.family == "lgbm":
                reg = lgb.LGBMRegressor(
                    objective="huber", alpha=1.5,
                    n_estimators=450, learning_rate=0.045, num_leaves=15,
                    min_child_samples=18, colsample_bytree=0.10, max_bin=63,
                    subsample=0.8, subsample_freq=1, reg_lambda=2.5,
                    random_state=self.seed + 10 + pi, verbose=-1, n_jobs=n_jobs,
                )
            else:
                reg = xgb.XGBRegressor(
                    objective="reg:pseudohubererror", huber_slope=1.5,
                    n_estimators=450, learning_rate=0.04, max_depth=4, min_child_weight=15,
                    colsample_bytree=0.10, max_bin=63, subsample=0.8, reg_lambda=5.0, reg_alpha=0.5,
                    tree_method="hist", device="cuda" if use_gpu_xgb else "cpu",
                    random_state=self.seed + 10 + pi, n_jobs=n_jobs, verbosity=0,
                )
            reg.fit(X[m], ya - yb, sample_weight=w)
            if self.family == "xgb" and use_gpu_xgb:
                reg.set_params(device="cpu")
            self.contrast_models.append(reg)

        # --- the ranking level heads, fitted LAST so nothing above shifts ----
        # Placed after every existing fit on purpose: LightGBM carries its seed
        # on the estimator and touches no global numpy state, so the data order
        # and the seeds of the heads above do not move.
        if use_rank:
            self.rank_remap = bool(rank_remap)
            self.rank_buckets = int(rank_buckets)
            self.rank_objective = RANK_OBJECTIVE
            for c in range(3):
                m = np.isfinite(y[:, c])
                Xc, yc = X[m], y[m, c]
                if len(yc) < self.rank_buckets * 2:
                    self.rank_models.append(None)
                    self.rank_maps.append(None)
                    continue
                lab = _rank_buckets(yc, self.rank_buckets)
                r = lgb.LGBMRanker(
                    objective=RANK_OBJECTIVE, random_state=self.seed + c, verbose=-1,
                    n_jobs=n_jobs, label_gain=list(range(self.rank_buckets)),
                    lambdarank_truncation_level=max(len(yc), 100),
                )
                r.fit(Xc, lab, group=[len(yc)])
                self.rank_models.append(r)
                self.rank_maps.append((np.sort(r.predict(Xc)), np.sort(yc))
                                      if self.rank_remap else None)
        return self

    def predict_levels(self, X: np.ndarray) -> np.ndarray:
        rank = getattr(self, "rank_models", None)
        if not rank:
            return np.column_stack([m.predict(X) for m in self.level_models])
        cols = []
        for c in range(3):
            r = rank[c] if c < len(rank) else None
            if r is None:                      # too few rows to band: fall back
                cols.append(self.level_models[c].predict(X))
                continue
            s = r.predict(X)
            mp = self.rank_maps[c] if c < len(self.rank_maps) else None
            cols.append(_rank_quantile_map(mp[0], mp[1], s) if mp is not None else s)
        return np.column_stack(cols)

    def predict_log2(self, X: np.ndarray) -> np.ndarray:
        lvl = self.predict_levels(X)
        d_hat = np.column_stack([m.predict(X) for m in self.contrast_models])
        return reconcile_pos_contrast(lvl, d_hat)


@dataclass
class DualModeIresEnsemble:
    """Self-contained dual-mode ensemble (GPU primary + zero-GPU CPU fallback + 9-pt specialists)."""

    feature_mode: str = "k6_4099"
    seq_width: int = 4099
    seeds: tuple[int, ...] = (0, 1, 2)
    # CPU-only fallback ensemble (kmer_6_4099 only)
    cpu_lgbm: list[PosContrastTreeModel] = field(default_factory=list)
    cpu_xgb: list[PosContrastTreeModel] = field(default_factory=list)
    # GPU primary ensemble (kmer_6_4099 + 18 in-fold 2-LM supervised projections)
    lm_projectors: list[LinearProjectionBlock] = field(default_factory=list)
    gpu_lgbm: list[PosContrastTreeModel] = field(default_factory=list)
    gpu_xgb: list[PosContrastTreeModel] = field(default_factory=list)
    # Metadata
    n_train_rows: int = 0
    n_train_groups: int = 0
    has_gpu_models: bool = False
    # Recorded so the artifact says which objective produced it. There is no
    # config module in submit_gpu for these to drift from, so the silent path is
    # a MIXED artifact, which `rank_settings` exists to make visible.
    has_rank_models: bool = False

    def fit(
        self,
        X_seq: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        lm_blocks: list[tuple[str, np.ndarray]] | None = None,
        use_rank: bool = False,
        rank_remap: bool = True,
        n_jobs: int = 8,
        use_gpu_xgb: bool = False,
    ) -> "DualModeIresEnsemble":
        if X_seq.shape[1] != self.seq_width:
            raise ValueError(f"Expected seq width {self.seq_width}, got {X_seq.shape[1]}")
        self.n_train_rows = int(len(X_seq))
        self.n_train_groups = int(len(np.unique(groups)))

        rk = dict(use_rank=use_rank, rank_remap=rank_remap)
        self.cpu_lgbm = [PosContrastTreeModel("lgbm", s).fit(X_seq, y, n_jobs=n_jobs, **rk) for s in self.seeds]
        self.cpu_xgb = [PosContrastTreeModel("xgb", s).fit(X_seq, y, n_jobs=n_jobs, use_gpu_xgb=use_gpu_xgb, **rk) for s in self.seeds]

        if lm_blocks is not None:
            oof_lm, projs = fit_infold_and_full_lm_projections(lm_blocks, y, groups, n_inner_splits=4)
            self.lm_projectors = projs
            X_full = np.hstack([X_seq, oof_lm]).astype(np.float32)
            self.gpu_lgbm = [PosContrastTreeModel("lgbm", s).fit(X_full, y, n_jobs=n_jobs, **rk) for s in self.seeds]
            self.gpu_xgb = [PosContrastTreeModel("xgb", s).fit(X_full, y, n_jobs=n_jobs, use_gpu_xgb=use_gpu_xgb, **rk) for s in self.seeds]
            self.has_gpu_models = True
        else:
            self.has_gpu_models = False
        self.has_rank_models = bool(use_rank)
        return self

    def rank_settings(self) -> dict:
        """What the artifact's level heads actually are, for the predict banner."""
        groups = [self.cpu_lgbm, self.cpu_xgb, self.gpu_lgbm, self.gpu_xgb]
        flags = {bool(getattr(m, "rank_models", None)) for grp in groups for m in grp}
        remaps = {bool(getattr(m, "rank_remap", True)) for grp in groups for m in grp
                  if getattr(m, "rank_models", None)}
        buckets = {int(getattr(m, "rank_buckets", RANK_BUCKETS)) for grp in groups for m in grp
                   if getattr(m, "rank_models", None)}
        if len(flags) > 1:
            raise ValueError(
                "this artifact mixes ranking and squared-error level heads across "
                "its sub-models; it would predict from both and nothing names which. "
                "Refit it with one objective.")
        return {"rank": bool(flags and flags.pop()),
                "objective": RANK_OBJECTIVE if self.has_rank_models else "squared_error",
                "remap": (remaps.pop() if len(remaps) == 1 else None),
                "buckets": (buckets.pop() if len(buckets) == 1 else None)}

    def predict_cpu_log2(self, X_seq: np.ndarray) -> np.ndarray:
        if len(X_seq) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if X_seq.shape[1] != self.seq_width:
            raise ValueError(f"Width mismatch: got {X_seq.shape[1]}, expected {self.seq_width}")
        p_l = np.mean([m.predict_log2(X_seq) for m in self.cpu_lgbm], axis=0)
        p_x = np.mean([m.predict_log2(X_seq) for m in self.cpu_xgb], axis=0)
        return 0.55 * p_l + 0.45 * p_x

    def predict_gpu_log2(self, X_seq: np.ndarray, lm_blocks: list[tuple[str, np.ndarray]]) -> np.ndarray:
        if len(X_seq) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if not self.has_gpu_models:
            raise RuntimeError("Artifact was trained without GPU LM models; use predict_cpu_log2")
        if X_seq.shape[1] != self.seq_width:
            raise ValueError(f"Width mismatch: got {X_seq.shape[1]}, expected {self.seq_width}")
        proj_cols = []
        block_map = dict(lm_blocks)
        for proj in self.lm_projectors:
            if proj.name not in block_map:
                raise ValueError(f"Missing LM block {proj.name!r}; got {list(block_map)}")
            proj_cols.append(proj.transform(block_map[proj.name]))
        X_full = np.hstack([X_seq, *proj_cols]).astype(np.float32)

        p_gl = np.mean([m.predict_log2(X_full) for m in self.gpu_lgbm], axis=0)
        p_gx = np.mean([m.predict_log2(X_full) for m in self.gpu_xgb], axis=0)
        p_cl = np.mean([m.predict_log2(X_seq) for m in self.cpu_lgbm], axis=0)
        # Clean pure-tree GPU+CPU blend (zero raw linear Ridge drag)
        return 0.45 * p_gx + 0.35 * p_gl + 0.20 * p_cl

    def predict_specialist_levels_log2(self, X_seq: np.ndarray, lm_blocks: list[tuple[str, np.ndarray]] | None = None) -> np.ndarray:
        """Per-channel positive-upweighted level predictions (no contrast compromise, for 9-pt bonus)."""
        if len(X_seq) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if X_seq.shape[1] != self.seq_width:
            raise ValueError(f"Width mismatch: got {X_seq.shape[1]}, expected {self.seq_width}")
        if lm_blocks is not None and self.has_gpu_models:
            block_map = dict(lm_blocks)
            for p in self.lm_projectors:
                if p.name not in block_map:
                    raise ValueError(f"Missing LM block {p.name!r}; got {list(block_map)}")
            X_full = np.hstack([X_seq, *[p.transform(block_map[p.name]) for p in self.lm_projectors]]).astype(np.float32)
            p_gl = np.mean([m.predict_levels(X_full) for m in self.gpu_lgbm], axis=0)
            p_gx = np.mean([m.predict_levels(X_full) for m in self.gpu_xgb], axis=0)
            p_cl = np.mean([m.predict_levels(X_seq) for m in self.cpu_lgbm], axis=0)
            return 0.45 * p_gx + 0.35 * p_gl + 0.20 * p_cl
        p_l = np.mean([m.predict_levels(X_seq) for m in self.cpu_lgbm], axis=0)
        p_x = np.mean([m.predict_levels(X_seq) for m in self.cpu_xgb], axis=0)
        return 0.55 * p_l + 0.45 * p_x
