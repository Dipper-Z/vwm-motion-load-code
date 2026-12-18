#!/usr/bin/env python
"""Group per-run load contrasts (L4gtL2, L7gtL4, L7gtL2) with per-map FWE .05.

Same precomputed spec as s24_group_fwe.py (user directive 2026-09-29: FWE .05 only,
no other corrections):
  - inputs  : derivatives/pyfirstlevel/<sub>/con_run-N_<contrast>.nii
  - mask    : voxels finite in every subject
  - t_obs   : one-sample t across subjects
  - null    : two-sided max|T| over space per sign flip (10,000, seed 20260929)
  - FWE map : t where |t| >= 95th percentile of null max|T|, else 0

Implementation note (mathematically identical to the per-flip loop in s24):
  for sign vector s in {-1,+1}^n,  Z = s[:,None]*Y  gives
    mean(Z) = (s @ Y)/n
    SS(Z)   = sum(Z**2) = sum(Y**2)          (signs cancel)
    t(Z)    = mean/sqrt(var/n), var = (SS/n - mean^2)*n/(n-1)
  so all 10,000 flips are one blocked matmul (BLAS), verified against the
  per-flip loop on 25 random flips per map (assert max abs diff < 1e-6).

Outputs: derivatives/pygroup/loadcons_run{1..4}_{c}_tmap.nii / _tmap_FWE05.nii
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path("/media/dipper/12Tb/article/glm/target_spm_glm")
PY = ROOT / "derivatives/pyfirstlevel"
OUT = ROOT / "derivatives/pygroup"
OUT.mkdir(parents=True, exist_ok=True)
NPERM = 10000
SEED = 20260929
CONS = ["L4gtL2", "L7gtL4", "L7gtL2"]

coh = pd.read_csv(ROOT / "derivatives/cohort_60sl.tsv", sep="\t")
subs = coh.loc[coh["include"], "subject"].tolist()

rng = np.random.default_rng(SEED)
SIGNS = rng.choice([-1.0, 1.0], size=(NPERM, 55))  # rows consumed per map (same family as s24 seed)

summary = []
for run in (1, 2, 3, 4):
    for con in CONS:
        files = [PY / s / f"con_run-{run}_{con}.nii" for s in subs]
        imgs = [nib.load(f) for f in files if f.exists()]
        keep = [s for s, f in zip(subs, files) if f.exists()]
        Y = np.stack([im.get_fdata(dtype=np.float32) for im in imgs])
        mask = np.isfinite(Y).all(axis=0)
        Ym = Y[:, mask]
        n = Ym.shape[0]
        t_obs = Ym.mean(0) / (Ym.std(0, ddof=1) / np.sqrt(n))

        # blocked permutation (all flips at once, chunked over flips)
        ss = (Ym ** 2).sum(0)                    # invariant under row signs
        null_max = np.empty(NPERM)
        CH = 1000
        for a in range(0, NPERM, CH):
            M = SIGNS[a:a + CH] @ Ym / n                    # (chunk, V) means
            var = (ss / n - M ** 2) * (n / (n - 1))
            var = np.maximum(var, 0)
            t = M / np.sqrt(var / n)
            null_max[a:a + CH] = np.abs(t).max(1)

        # --- self-check vs per-flip loop on 25 random flips ---
        chk = rng.choice(NPERM, size=25, replace=False)
        for p in chk:
            Z = Ym * SIGNS[p][:, None]
            tp = Z.mean(0) / (Z.std(0, ddof=1) / np.sqrt(n))
            d = np.nanmax(np.abs(tp - (
                SIGNS[p] @ Ym / n /
                np.sqrt(np.maximum((ss / n - (SIGNS[p] @ Ym / n) ** 2) * (n / (n - 1)), 0) / n))))
            assert d < 1e-6, f"self-check failed run{run} {con} flip{p}: {d}"

        u = np.quantile(null_max, 0.95)
        tmap = np.full(mask.shape, 0.0, np.float32)
        tmap[mask] = t_obs.astype(np.float32)
        fwe = np.where(np.abs(tmap) >= u, tmap, 0).astype(np.float32)
        ref = imgs[0]
        nib.save(nib.Nifti1Image(tmap, ref.affine), OUT / f"loadcons_run{run}_{con}_tmap.nii")
        nib.save(nib.Nifti1Image(fwe, ref.affine), OUT / f"loadcons_run{run}_{con}_tmap_FWE05.nii")
        pos = int((tmap >= u).sum()); neg = int((tmap <= -u).sum())
        summary.append(dict(run=run, contrast=con, n=n, maxT=float(np.abs(t_obs).max()),
                            fwe_u=round(float(u), 3), vox_pos=pos, vox_neg=neg))
        print(f"run{run} {con}: n={n} maxT={np.abs(t_obs).max():.2f} FWE05_u={u:.3f} "
              f"vox+={pos} vox-={neg}", flush=True)

import json
(OUT / "loadcons_run_fwe05_summary.json").write_text(json.dumps(summary, indent=1))
print("S25_DONE")
