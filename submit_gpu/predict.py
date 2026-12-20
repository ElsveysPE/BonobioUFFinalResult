"""Sunday 11:00-11:45 inference CLI: benchmark template CSV -> populated submission CSV.

Matches the repository CLI contract (`--in` / `--out` or positionals, plus `--refit` / `--train`)
with automatic GPU detection and resilient zero-GPU CPU fallback (~40s on RTX 4060 for N=430;
~2s on CPU). Zero ViennaRNA dependency; strictly positive finite ratios; template-authority
columns (`rel_mtubes, rel_tcell, rel_hepa`).

Usage:
  python -m submit_gpu.predict --in Submission/submission_template.csv --out submission.csv
  python -m submit_gpu.predict --in template.csv --out submission.csv --mode cpu
  python -m submit_gpu.predict --in template.csv --out submission.csv --refit --train Data/WinOmicsHack_YP_IRES_train.tsv
  python -m submit_gpu.predict --in template.csv --out submission.csv --specialists-dir specialists/
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from submit_gpu.calibration import for_arm, shrink_log2  # noqa: E402
from submit_gpu.data import read_template, read_training  # noqa: E402
from submit_gpu.featurize import WIDTH_K6, build_sequence_features  # noqa: E402
from submit_gpu.lm_extract import build_lm_blocks, extract_or_load  # noqa: E402
from submit_gpu.model import DualModeIresEnsemble  # noqa: E402
from submit_gpu.writer import (  # noqa: E402
    REL_COLS,
    write_single_channel_specialist,
    write_submission,
)


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _load_or_fit(model_path: str, train_path: str, refit: bool, mode: str, n_jobs: int,
                 rank: bool = False, rank_remap: bool = True) -> DualModeIresEnsemble:
    if not refit and os.path.exists(model_path):
        blob = joblib.load(model_path)
        return blob["ensemble"]
    if not refit:
        if not os.path.exists(train_path):
            raise FileNotFoundError(
                f"Model artifact {model_path!r} not found and training file {train_path!r} is absent. "
                f"Run `python -m submit_gpu.train` first or pass --refit --train <path>."
            )
        print(f"[predict] {model_path} not found; refitting cleanly from {train_path}", flush=True)
    ds, _, _ = read_training(train_path)
    X_tr = build_sequence_features(ds.seqs, mode="k6_4099")
    lm_blocks = None
    use_gpu = (mode == "gpu") or (mode == "auto" and _cuda_available())
    if use_gpu:
        try:
            rin650 = extract_or_load("rinalmo-giga", ds.seqs, ds.guids)
            rnafm = extract_or_load("rnafm", ds.seqs, ds.guids)
            lm_blocks = build_lm_blocks(rin650, rnafm)
        except Exception as exc:
            if mode == "gpu":
                raise
            print(f"[predict] WARNING: GPU LM refit failed ({exc}); refitting CPU-only ensemble", flush=True)
            use_gpu = False
    ens = DualModeIresEnsemble(feature_mode="k6_4099", seq_width=WIDTH_K6, seeds=(0, 1, 2))
    ens.fit(X_tr, ds.y, ds.groups, lm_blocks=lm_blocks,
            use_rank=rank, rank_remap=rank_remap,
            n_jobs=n_jobs, use_gpu_xgb=use_gpu)
    return ens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("template_pos", nargs="?")
    ap.add_argument("out_pos", nargs="?")
    ap.add_argument("--in", dest="template")
    ap.add_argument("--out", dest="out")
    ap.add_argument("--model", default="artifacts/gpu_champion.joblib")
    ap.add_argument("--train", default="Data/WinOmicsHack_YP_IRES_train.tsv")
    ap.add_argument("--sequences", default=None,
                    help="FASTA or csv/tsv keyed by `guid`, supplying sequences for "
                         "a template that arrives without them")
    ap.add_argument("--refit", action="store_true", help="Ignore saved artifact and refit from --train")
    ap.add_argument("--rank", action="store_true",
                    help="With --refit: LambdaRank level heads (approach-3-B)")
    ap.add_argument("--no-rank-remap", action="store_true",
                    help="With --rank: skip the quantile remap of the ranker score. "
                         "UNDER TEST, NOT RECOMMENDED -- see submit_gpu/train.py's own "
                         "--no-rank-remap help and experiments/remap_isolation_d.txt.")
    ap.add_argument("--mode", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--no-shrink", action="store_true",
                    help="Write the raw ensemble output instead of the shrunk prediction. "
                         "Raw scores 0.00 of 15 on block 3 because its spread on the "
                         "positives is several times the optimum; see submit_gpu/calibration.py")
    ap.add_argument("--specialists-dir", default=None,
                    help="Optional directory to also emit 3 single-cell-type specialist CSVs (9-pt bonus)")
    args = ap.parse_args()

    for flag, pos, name in ((args.template, args.template_pos, "template"), (args.out, args.out_pos, "output")):
        if flag and pos:
            ap.error(f"the {name} path was given twice, as a flag and as a positional")
    template_path = args.template or args.template_pos
    out_path = args.out or args.out_pos
    if not template_path or not out_path:
        ap.error("Provide both input template and output path (--in / --out or positionals)")

    if args.mode == "gpu" and not _cuda_available():
        raise RuntimeError(
            "--mode gpu requested but CUDA is unavailable. "
            "Use --mode auto or --mode cpu instead of running 650M RiNALMo on CPU."
        )

    t0 = time.time()
    ens = _load_or_fit(args.model, args.train, args.refit, args.mode, args.n_jobs,
                       args.rank, not args.no_rank_remap)
    df, seqs, guids = read_template(template_path, args.sequences)
    # An artifact fitted with ranking heads and one fitted without pass the same
    # width check and predict differently, so the artifact says which it is.
    rank_info = ens.rank_settings() if hasattr(ens, "rank_settings") else {"rank": False}
    print(f"[predict] template={template_path} rows={len(df)} mode={args.mode} "
          f"(artifact gpu={ens.has_gpu_models}, level heads={rank_info})", flush=True)

    X_seq = build_sequence_features(seqs, mode=ens.feature_mode)

    want_gpu = False
    if args.mode == "gpu":
        if not ens.has_gpu_models:
            raise RuntimeError("--mode gpu requested but artifact has no GPU LM models")
        want_gpu = True
    elif args.mode == "auto":
        want_gpu = bool(ens.has_gpu_models and _cuda_available())
        if ens.has_gpu_models and not want_gpu:
            print("[predict] CUDA unavailable -> automatically falling back to zero-GPU CPU ensemble", flush=True)

    lm_blocks = None
    used_gpu = False
    if want_gpu and len(seqs) > 0:
        try:
            rin650 = extract_or_load("rinalmo-giga", seqs, guids)
            rnafm = extract_or_load("rnafm", seqs, guids)
            lm_blocks = build_lm_blocks(rin650, rnafm)
            y_log2 = ens.predict_gpu_log2(X_seq, lm_blocks)
            used_gpu = True
            print("[predict] used GPU primary ensemble (kmer_6_4099 + RiNALMo-650M + RNA-FM)", flush=True)
        except Exception as exc:
            if args.mode == "gpu":
                raise
            print(f"[predict] WARNING: GPU LM path failed ({exc}); automatically falling back to zero-GPU CPU ensemble", flush=True)
            y_log2 = ens.predict_cpu_log2(X_seq)
    else:
        y_log2 = ens.predict_cpu_log2(X_seq)
        print("[predict] used zero-GPU CPU fallback ensemble (kmer_6_4099 pos_contrast)", flush=True)

    # Shrink towards the positive-set mean before writing. One slope shared by the three
    # channels, so blocks 1, 2 and 4 are arithmetically unchanged and only block 3 moves;
    # the derivation and the proof of that invariance are in submit_gpu/calibration.py.
    if args.no_shrink:
        print("[predict] --no-shrink: writing the raw ensemble output "
              "(block 3 reads 0.00 of 15 for this arm)", flush=True)
    else:
        # The arms and the gate are three predictors with three dispersions, so each
        # combination carries its own slope; see submit_gpu/calibration.py. Selecting by
        # what ACTUALLY ran is the point: the GPU path can fall back to CPU mid-run, and
        # the gate can be off on an arm where it is compiled in.
        #
        # `gate_is_active` is the unify lane's half of this interface. getattr returns
        # None on a pre-gate artefact, and None means no gate ran, which takes the
        # ungated slope for the arm. Anything else is taken at its word.
        gate_probe = getattr(ens, "gate_is_active", None)
        gated = False if gate_probe is None else bool(gate_probe(used_gpu=used_gpu))
        slope, pm, tm, prov = for_arm(used_gpu, gated=gated)
        print(f"[predict] arm={'gpu' if used_gpu else 'cpu'} "
              f"gate={'on' if gated else ('off' if gate_probe is not None else 'absent')}",
              flush=True)
        y_log2 = shrink_log2(y_log2, slope, pm, tm)
        print(f"[predict] shrinkage applied: slope {slope:.4f}, "
              f"pred_mean {tuple(round(v, 4) for v in pm)} -> "
              f"target_mean {tuple(round(v, 4) for v in tm)}  [{prov}]", flush=True)

    # Delegate primary submission writing to the shared team writer (`src/pipeline/writer.py`)
    # per the single-writer agreement, keeping `submit_gpu.writer` for header-only (N=0) or
    # standalone checkouts.
    used_shared_writer = False
    if len(df) > 0:
        try:
            from src.pipeline import writer as shared_writer
            shared_writer.write(df, y_log2, out_path)
            used_shared_writer = True
        except ImportError:
            pass
    if not used_shared_writer:
        write_submission(df, y_log2, out_path)

    if args.specialists_dir:
        os.makedirs(args.specialists_dir, exist_ok=True)
        spec_log2 = ens.predict_specialist_levels_log2(X_seq, lm_blocks=lm_blocks if used_gpu else None)
        for c, col in enumerate(REL_COLS):
            cname = col.replace("rel_", "")
            sp_path = os.path.join(args.specialists_dir, f"specialist_{cname}.csv")
            write_single_channel_specialist(df, spec_log2[:, c], col, sp_path)
            print(f"[predict] wrote specialist {cname} -> {sp_path} ({len(df)} rows)", flush=True)

    print(f"[predict] total wall time: {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
