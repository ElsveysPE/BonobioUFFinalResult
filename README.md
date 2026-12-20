# BonobioUF — IRES activity prediction (KSE Winter Omics Hackathon 2026, Track 3)

## Model

Predicts log2 IRES activity in three cell types (`rel_mtubes`, `rel_tcell`, `rel_hepa`)
from the RNA sequence. Features: 6-mer counts (4099 columns) plus mean-pooled embeddings
from two pretrained RNA language models (RiNALMo-giga 650M and RNA-FM 99.5M).
Learners: bagged LightGBM + XGBoost over seeds 0, 1, 2, with per-channel level heads and
pairwise contrast heads. Predictions are shrunk toward the positive-set mean with one
shared slope (`submit_gpu/calibration.py`), which changes only the RMSE block of the score.
All randomness is fixed (seeds 0, 1, 2; fold seed 0).

## Install

Python 3.12. On an NVIDIA Linux box, install the CUDA torch wheel first:

```
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or cu124
pip install -r requirements.txt
```

or `conda env create -f environment.yml && conda activate bonobio-ires`.

## Produce a submission

```
python -m submit_gpu.predict --in <benchmark.csv> --out submission_<Team>.csv
```

Run from the repository root. The first GPU run downloads the two language models
from Hugging Face and caches embeddings in `.embed_cache/`.

## Champion artefact

The trained model goes in `artifacts/gpu_champion.joblib` (17.6 MB). It was trained with
`python -m submit_gpu.train` on `WinOmicsHack_YP_IRES_train.tsv` (seeds 0, 1, 2) on a GPU
machine in the team's development repository (HackathonKSE). See `artifacts/README.md`.

## Check the banner

A correct run prints `arm=gpu`, `shrinkage applied: slope 0.3042`, and `rows=430`.
Anything else (`arm=cpu`, a different slope, a different row count) means the GPU path
did not run or the wrong input was passed.

## Do not use `--refit`

`--refit` ignores the champion and retrains from the training file. The result is a
worse model than the champion. Do not use it for the submission.

## No GPU: `--mode cpu`

```
python -m submit_gpu.predict --in <benchmark.csv> --out submission_<Team>.csv --mode cpu
```

Uses the 6-mer-only ensemble from the same artefact (banner `arm=cpu`). It costs about
three points on unseen families. Use it only if no GPU is available.
