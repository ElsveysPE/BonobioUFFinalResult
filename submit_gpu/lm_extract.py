"""Unified pretrained RNA LM feature extractor for Sunday inference (RiNALMo-650M + RNA-FM).

Safety guarantees:
  1. 3'-preserving truncation guard (`s[-1022:]` if `len(s) > 1022`) so `last_3p150_mean`
     always covers the true 3' IRES core.
  2. Normalized view keys (`mid_mean` always present; loads legacy `mid6_mean` seamlessly).
  3. Exact view-shape and finiteness assertions on both fresh extraction and cache hits.
  4. Handles N=0 cleanly without loading weights.
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np

CACHE_DIR = ".embed_cache"
REQUIRED_VIEWS = (
    "last_mean", "last_max", "last_std", "last_cls",
    "last_3p150_mean", "top4_mean", "mid_mean",
)
ENCODER_SPECS = {
    "rinalmo-giga": ("multimolecule/rinalmo-giga", "RiNALMoModel", 2, 1280),
    "rnafm": ("multimolecule/rnafm", "RnaFmModel", 8, 640),
}


def to_rna_seqs(seqs: list[str]) -> list[str]:
    return [s.upper().replace("T", "U") for s in seqs]


def seq_hash(rna_seqs: list[str]) -> str:
    return hashlib.sha1("|".join(rna_seqs).encode("ascii", errors="ignore")).hexdigest()[:16]


def _validate_views(views: dict[str, np.ndarray], n_rows: int, hidden: int, tag: str) -> dict[str, np.ndarray]:
    if "mid6_mean" in views and "mid_mean" not in views:
        views["mid_mean"] = views["mid6_mean"]
    missing = [k for k in REQUIRED_VIEWS if k not in views]
    if missing:
        raise ValueError(f"[{tag}] missing LM views: {missing}")
    out = {}
    for k in REQUIRED_VIEWS:
        arr = np.asarray(views[k], dtype=np.float64)
        if arr.shape != (n_rows, hidden):
            raise ValueError(f"[{tag}] view {k} shape {arr.shape} != expected {(n_rows, hidden)}")
        if not np.isfinite(arr).all():
            raise ValueError(f"[{tag}] view {k} contains non-finite values")
        out[k] = arr
    return out


def extract_or_load(encoder: str, seqs: list[str], guids: list[str],
                    cache_dir: str = CACHE_DIR, device_str: str = "auto") -> dict[str, np.ndarray]:
    if encoder not in ENCODER_SPECS:
        raise ValueError(f"Unsupported encoder {encoder!r}; expected one of {sorted(ENCODER_SPECS)}")
    repo_id, cls_name, bs, hidden = ENCODER_SPECS[encoder]
    n = len(seqs)
    if n == 0:
        return {k: np.zeros((0, hidden), dtype=np.float64) for k in REQUIRED_VIEWS}

    rna_seqs = to_rna_seqs(seqs)
    key = seq_hash(rna_seqs)
    gkey = hashlib.sha1("|".join(str(g) for g in guids).encode("utf-8", errors="ignore")).hexdigest()[:8]
    cache_path = os.path.join(cache_dir, f"{encoder}_{key}_{gkey}.npz")
    legacy_path = os.path.join(cache_dir, f"{encoder}_{key}.npz")
    for cand in (cache_path, legacy_path):
        if os.path.exists(cand):
            try:
                with np.load(cand) as z:
                    if "guids" in z.files and list(z["guids"]) == list(guids):
                        views = {k: z[k] for k in z.files if k != "guids"}
                        return _validate_views(views, n, hidden, f"{encoder}:cache")
            except Exception as exc:
                print(f"[{encoder}] WARNING: ignoring unreadable cache {cand}: {exc}", flush=True)

    import torch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn=None, *a, **k: fn
    import multimolecule
    from multimolecule import RnaTokenizer

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    long_cnt = sum(1 for s in rna_seqs if len(s) > 1022)
    if long_cnt:
        print(f"[{encoder}] WARNING: {long_cnt}/{n} seqs > 1022 nt; applying 3'-preserving s[-1022:] slice", flush=True)

    t0 = time.time()
    tokenizer = RnaTokenizer.from_pretrained(repo_id)
    cls = getattr(multimolecule, cls_name)
    model = cls.from_pretrained(repo_id, torch_dtype=dtype)
    model.eval().to(device=device, dtype=dtype)

    order = np.argsort([min(len(s), 1022) for s in rna_seqs])
    out = {k: np.zeros((n, hidden), dtype=np.float32) for k in REQUIRED_VIEWS}

    def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def masked_std(h: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h.dtype)
        var = (((h - mean.unsqueeze(1)) ** 2) * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return torch.sqrt(var.clamp(min=1e-8))

    def masked_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return h.masked_fill(mask.unsqueeze(-1) == 0, float("-inf")).max(dim=1).values

    with torch.inference_mode():
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            batch_seqs = [rna_seqs[i][-1022:] if len(rna_seqs[i]) > 1022 else rna_seqs[i] for i in idx]
            enc = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            hs = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True).hidden_states
            last = hs[-1].float()
            mid = hs[len(hs) // 2].float()
            top4 = torch.stack([h.float() for h in hs[-4:]], dim=0).mean(dim=0)

            lengths = attn.sum(dim=1)
            nuc_mask = attn.clone()
            nuc_mask[:, 0] = 0
            mask_3p = torch.zeros_like(nuc_mask)
            for bi in range(len(idx)):
                eos = int(lengths[bi].item()) - 1
                if eos > 0:
                    nuc_mask[bi, eos] = 0
                s3 = max(1, eos - 150)
                if eos > s3:
                    mask_3p[bi, s3:eos] = 1
                elif eos > 0:
                    mask_3p[bi, 1:eos] = 1

            # Guard against empty/0-nt sequences leaving nuc_mask all-zero
            for bi in range(len(idx)):
                if nuc_mask[bi].sum() == 0:
                    nuc_mask[bi, 0] = 1
                if mask_3p[bi].sum() == 0:
                    mask_3p[bi, 0] = 1

            lm = masked_mean(last, nuc_mask)
            out["last_mean"][idx] = lm.cpu().numpy()
            out["last_std"][idx] = masked_std(last, nuc_mask, lm).cpu().numpy()
            out["last_max"][idx] = masked_max(last, nuc_mask).cpu().numpy()
            out["last_cls"][idx] = last[:, 0, :].cpu().numpy()
            out["last_3p150_mean"][idx] = masked_mean(last, mask_3p).cpu().numpy()
            out["top4_mean"][idx] = masked_mean(top4, nuc_mask).cpu().numpy()
            out["mid_mean"][idx] = masked_mean(mid, nuc_mask).cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
        del model
        torch.cuda.empty_cache()

    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp_path = f"{cache_path}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp_path, guids=np.array(guids), **out)
        os.replace(tmp_path, cache_path)
        print(f"[{encoder}] extracted {n} seqs on {device} ({dtype}) in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    except OSError as exc:
        print(f"[{encoder}] WARNING: extracted {n} seqs in {time.time() - t0:.1f}s (cache write skipped: {exc})", flush=True)
    return _validate_views(out, n, hidden, encoder)


def build_lm_blocks(rin650: dict[str, np.ndarray], rnafm: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    return [
        ("rinalmo-giga", np.hstack([rin650["last_3p150_mean"], rin650["last_std"], rin650["last_cls"]])),
        ("rnafm", np.hstack([rnafm["last_cls"], rnafm["last_3p150_mean"], rnafm["mid_mean"]])),
    ]
