"""Exact ridge with a cheap alpha path, for sweeps over many feature sets.

`models.tuned_ridge` refits `Ridge` once per (alpha, inner fold, channel). For a
sweep over dozens of featurisations at d up to 4096 that dominates the runtime.
This module eigendecomposes the design once per (inner fold, row mask) and
solves the whole alpha grid and all channels sharing that mask from the same
decomposition. It is algebraically identical to `Ridge(fit_intercept=True)` on
the same features, not an approximation; `tests/test_fastridge.py` checks the
identity against sklearn to 1e-7 in both the n > d and d > n regimes.

Channels 1 and 2 share a row mask (only channel 3 has missing rows), so the
sharing removes about a third of the decompositions as well.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold

RIDGE_ALPHAS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)


class Decomp:
    """Eigendecomposition of a centred design, reusable across y and alpha."""

    def __init__(self, X):
        self.xm = X.mean(0)
        Xc = X - self.xm
        n, d = Xc.shape
        self.Xc = Xc
        self.dual = d >= n
        if self.dual:
            s, U = np.linalg.eigh(Xc @ Xc.T)
            self.s, self.U = np.maximum(s, 0.0), U
        else:
            s, V = np.linalg.eigh(Xc.T @ Xc)
            self.s, self.V = np.maximum(s, 0.0), V

    def project(self, X_te):
        """Test-side quantity shared by every alpha and every y."""
        Z = X_te - self.xm
        return (Z @ self.Xc.T) @ self.U if self.dual else Z @ self.V

    def solve(self, y):
        """Target-side quantity shared by every alpha."""
        ym = float(y.mean())
        yc = y - ym
        return (self.U.T @ yc if self.dual else self.V.T @ (self.Xc.T @ yc)), ym

    def predict(self, proj, sol, alpha):
        g, ym = sol
        return proj @ (g / (self.s + alpha)) + ym

    def coef(self, sol, alpha):
        g, _ = sol
        v = g / (self.s + alpha)
        return self.Xc.T @ (self.U @ v) if self.dual else self.V @ v


def standardise(X_tr, X_te):
    m = X_tr.mean(0)
    sd = X_tr.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X_tr - m) / sd, (X_te - m) / sd


def tuned_ridge_fast(alphas=RIDGE_ALPHAS, inner_splits=4, scale=True, report=None):
    """Drop-in replacement for models.tuned_ridge: same grid, same inner folds."""

    def fit_predict(X_tr, y_tr, X_te, groups_tr=None):
        X_tr = np.asarray(X_tr, dtype=np.float64)
        X_te = np.asarray(X_te, dtype=np.float64)
        if scale:
            X_tr, X_te = standardise(X_tr, X_te)
        if groups_tr is None:
            groups_tr = np.arange(len(X_tr))
        groups_tr = np.asarray(groups_tr)
        masks = [np.isfinite(y_tr[:, c]) for c in range(3)]
        out = np.zeros((len(X_te), 3))
        chosen = [None, None, None]
        done = {}
        for c in range(3):
            sig = masks[c].tobytes()
            if sig not in done:
                m = masks[c]
                Xc, gc = X_tr[m], groups_tr[m]
                n_sp = min(inner_splits, len(np.unique(gc)))
                folds = (list(GroupKFold(n_splits=n_sp).split(Xc, groups=gc))
                         if n_sp >= 2 else [])
                inner = [(tr, te, Decomp(Xc[tr])) for tr, te in folds]
                inner = [(tr, te, dc, dc.project(Xc[te])) for tr, te, dc in inner]
                full = Decomp(Xc)
                done[sig] = (m, Xc, inner, full, full.project(X_te))
            m, Xc, inner, full, proj_te = done[sig]
            yc = y_tr[m, c]
            best_a = alphas[len(alphas) // 2]
            if inner:
                err = np.zeros(len(alphas))
                for tr, te, dc, proj in inner:
                    sol = dc.solve(yc[tr])
                    for j, a in enumerate(alphas):
                        err[j] += float(((dc.predict(proj, sol, a) - yc[te]) ** 2).sum())
                best_a = alphas[int(np.argmin(err))]
            chosen[c] = best_a
            out[:, c] = full.predict(proj_te, full.solve(yc), best_a)
        if report is not None:
            report.append(chosen)
        return out

    fit_predict.needs_groups = True
    return fit_predict


def tuned_ridge_rotated_fast(alphas=RIDGE_ALPHAS, inner_splits=4, scale=True, report=None):
    """Shared trunk: level and the two contrasts get their own tuned penalty."""
    from .models import ROT, ROT_INV

    def fit_predict(X_tr, y_tr, X_te, groups_tr=None):
        X_tr = np.asarray(X_tr, dtype=np.float64)
        X_te = np.asarray(X_te, dtype=np.float64)
        if scale:
            X_tr, X_te = standardise(X_tr, X_te)
        if groups_tr is None:
            groups_tr = np.arange(len(X_tr))
        gc = np.asarray(groups_tr)
        yt = y_tr.copy()
        miss = ~np.isfinite(yt[:, 2])
        if miss.any():
            obs = ~miss
            offs = np.nanmean(yt[obs, 2] - yt[obs, :2].mean(1))
            yt[miss, 2] = yt[miss, :2].mean(1) + offs
        Z = yt @ ROT.T
        n_sp = min(inner_splits, len(np.unique(gc)))
        folds = list(GroupKFold(n_splits=n_sp).split(X_tr, groups=gc)) if n_sp >= 2 else []
        inner = []
        for tr, te in folds:
            dc = Decomp(X_tr[tr])
            inner.append((tr, te, dc, dc.project(X_tr[te])))
        full = Decomp(X_tr)
        proj_te = full.project(X_te)
        P = np.zeros((len(X_te), 3))
        chosen = []
        for j in range(3):
            best_a = alphas[len(alphas) // 2]
            if inner:
                err = np.zeros(len(alphas))
                for tr, te, dc, proj in inner:
                    sol = dc.solve(Z[tr, j])
                    for q, a in enumerate(alphas):
                        err[q] += float(((dc.predict(proj, sol, a) - Z[te, j]) ** 2).sum())
                best_a = alphas[int(np.argmin(err))]
            chosen.append(best_a)
            P[:, j] = full.predict(proj_te, full.solve(Z[:, j]), best_a)
        if report is not None:
            report.append(chosen)
        return P @ ROT_INV.T

    fit_predict.needs_groups = True
    return fit_predict
