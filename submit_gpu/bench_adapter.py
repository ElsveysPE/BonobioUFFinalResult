"""Adapter exposing `submit_gpu` to `origin/approach-s:submit/bench.py` cold-start gate.

Contract expected by `submit/bench.py`:
    load(artifacts_dir: str | None) -> callable(seqs: list[str]) -> (n, 3) log2

Exposes two entry points:
  - `submit_gpu.bench_adapter:load`     -> GPU primary (auto CPU fallback if CUDA absent)
  - `submit_gpu.bench_adapter:load_cpu` -> zero-GPU CPU fallback (~1s for 430 x 1000 nt)
"""
from __future__ import annotations

import os
import tempfile

import joblib
import numpy as np

from submit_gpu.featurize import build_sequence_features
from submit_gpu.lm_extract import build_lm_blocks, extract_or_load


def _resolve_artifact(artifacts: str | None) -> str:
    if artifacts:
        if os.path.isfile(artifacts):
            return artifacts
        cand = os.path.join(artifacts, "gpu_champion.joblib")
        if os.path.isfile(cand):
            return cand
    return "artifacts/gpu_champion.joblib"


def _make_predictor(artifacts: str | None, force_cpu: bool):
    ens = joblib.load(_resolve_artifact(artifacts))["ensemble"]
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    use_gpu = (not force_cpu) and bool(ens.has_gpu_models and has_cuda)

    def predict(seqs: list[str]) -> np.ndarray:
        seqs = [str(s) for s in seqs]
        X_seq = build_sequence_features(seqs, mode=ens.feature_mode)
        if not use_gpu or len(seqs) == 0:
            return ens.predict_cpu_log2(X_seq)
        guids = [f"bench_{i}" for i in range(len(seqs))]
        # Use a fresh temp cache dir so cold-start bench NEVER gets a warm cache hit
        with tempfile.TemporaryDirectory() as tmp_cache:
            rin650 = extract_or_load("rinalmo-giga", seqs, guids, cache_dir=tmp_cache)
            rnafm = extract_or_load("rnafm", seqs, guids, cache_dir=tmp_cache)
        return ens.predict_gpu_log2(X_seq, build_lm_blocks(rin650, rnafm))

    return predict


def load(artifacts: str | None = None):
    return _make_predictor(artifacts, force_cpu=False)


def load_cpu(artifacts: str | None = None):
    return _make_predictor(artifacts, force_cpu=True)
