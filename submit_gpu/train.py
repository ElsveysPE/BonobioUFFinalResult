"""Train and freeze the dual-mode Sunday submission artifact before Sunday 11:00 freeze.

Usage:
  python -m submit_gpu.train --train Data/WinOmicsHack_YP_IRES_train.tsv \
      --out artifacts/gpu_champion.joblib

Trains BOTH the GPU primary ensemble (clean kmer_6_4099 + 18 in-fold RiNALMo-650M & RNA-FM
projections) AND the zero-GPU CPU fallback ensemble (clean kmer_6_4099) into one self-contained
artifact. Pass --cpu-only to train a lightweight CPU-only artifact without PyTorch/LMs.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.provenance import stamp_line  # noqa: E402
from submit_gpu.data import read_training  # noqa: E402
from submit_gpu.featurize import WIDTH_K6, build_sequence_features  # noqa: E402
from submit_gpu.lm_extract import build_lm_blocks, extract_or_load  # noqa: E402
from submit_gpu.model import DualModeIresEnsemble  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="Data/WinOmicsHack_YP_IRES_train.tsv")
    ap.add_argument("--out", default="artifacts/gpu_champion.joblib")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--rank", action="store_true",
                    help="LambdaRank level heads instead of squared error (approach-3-B)")
    ap.add_argument("--no-rank-remap", action="store_true",
                    help="With --rank: feed the raw ranker score to the reconciliation "
                         "instead of remapping it onto the channel's log2 quantiles. "
                         "UNDER TEST, NOT RECOMMENDED. On this pipeline's own features at "
                         "lambda=0.65 and 32 bands, raw beats remapped by +0.417 of 75, "
                         "4 of 4 seeds -- but most of that margin is the raw score's "
                         "UNNORMALISED SCALE, not its ordering: matching its per-channel "
                         "spread to the target removes about 70-85%% of it (+0.360, 4 of 4, "
                         "raw against its own rescaled self). The raw score runs "
                         "1.41/1.31/2.72 times the channel target's spread, so it silently "
                         "reweights the level term against the contrast term in the "
                         "lambda=0.65 least squares, unevenly across channels. If that "
                         "reweighting is wanted, tune lambda, where it is auditable. See "
                         "experiments/remap_isolation_d.txt.")
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    stamp = stamp_line(input_path=args.train)
    print(f"[train] {stamp}", flush=True)
    ds, act, _ = read_training(args.train)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    print(f"[train] loaded {len(ds.seqs)} rows, {len(np.unique(ds.groups))} clusters", flush=True)

    X_seq = build_sequence_features(ds.seqs, mode="k6_4099")
    lm_blocks = None
    use_gpu_xgb = False
    if not args.cpu_only:
        import torch
        use_gpu_xgb = torch.cuda.is_available()
        rin650 = extract_or_load("rinalmo-giga", ds.seqs, ds.guids)
        rnafm = extract_or_load("rnafm", ds.seqs, ds.guids)
        lm_blocks = build_lm_blocks(rin650, rnafm)

    ens = DualModeIresEnsemble(feature_mode="k6_4099", seq_width=WIDTH_K6, seeds=seeds)
    ens.fit(X_seq, ds.y, ds.groups, lm_blocks=lm_blocks,
            use_rank=args.rank, rank_remap=not args.no_rank_remap,
            n_jobs=args.n_jobs, use_gpu_xgb=use_gpu_xgb)
    print(f"[train] level heads: {ens.rank_settings()}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    joblib.dump({"ensemble": ens, "stamp": stamp}, args.out, compress=3)
    print(
        f"[train] saved {args.out} (gpu_models={ens.has_gpu_models}, seeds={seeds}) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
