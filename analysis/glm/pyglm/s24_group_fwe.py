#!/usr/bin/env python
"""Group task>rest maps with FWE .05 (sign-flip max-T, two-sided).

Inputs : derivatives/pyfirstlevel/<sub>/con_run-N_taskgtrest.nii (12-rest version)
Outputs: derivatives/pygroup/
  taskgtrest_run{1..4}_tmap.nii / _tmap_FWE05.nii   (per-run group t + FWE .05)
  taskgtrest_tmap.nii / _tmap_FWE05.nii             (4-run average, per subject)
Family: per-map FWE .05 (two-sided max|T| over space, 10,000 sign flips,
seed 20260929). Uses +1 p convention. No other corrections applied
(user directive 2026-09-29: FWE .05 only).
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

coh = pd.read_csv(ROOT / "derivatives/cohort_60sl.tsv", sep="\t")
subs = coh.loc[coh["include"], "subject"].tolist()

Y = {}
for r in (1, 2, 3, 4):
    imgs, keep = [], []
    for sub in subs:
        f = PY / sub / f"con_run-{r}_taskgtrest.nii"
        if f.exists():
            imgs.append(nib.load(f))
            keep.append(sub)
    eff = np.stack([im.get_fdata(dtype=np.float32) for im in imgs])
    Y[f"run{r}"] = (eff, imgs[0], keep)

# 4-run per-subject average (same subjects in all four)
common = set(Y["run1"][2])
for r in (2, 3, 4):
    common &= set(Y[f"run{r}"][2])
common = sorted(common)
avg_stack = []
for sub in common:
    acc = None
    for r in (1, 2, 3, 4):
        i = Y[f"run{r}"][2].index(sub)
        v = Y[f"run{r}"][0][i]
        acc = v if acc is None else acc + v
    avg_stack.append(acc / 4)
Y["avg"] = (np.stack(avg_stack), Y["run1"][1], common)

rng = np.random.default_rng(SEED)
for key in ("run1", "run2", "run3", "run4", "avg"):
    eff_stack, ref, keep = Y[key]
    mask = np.isfinite(eff_stack).all(axis=0)
    Ym = eff_stack[:, mask]
    n = Ym.shape[0]
    t_obs = Ym.mean(0) / (Ym.std(0, ddof=1) / np.sqrt(n))
    tmap = np.full(mask.shape, 0.0, np.float32)
    tmap[mask] = t_obs.astype(np.float32)
    nib.save(nib.Nifti1Image(tmap, ref.affine),
             OUT / f"taskgtrest_{key}_tmap.nii" if key != "avg"
             else OUT / "taskgtrest_tmap.nii")

    signs = rng.choice([-1.0, 1.0], size=(NPERM, n))
    null_max = np.empty(NPERM)
    for p in range(NPERM):
        Z = Ym * signs[p][:, None]
        tp = Z.mean(0) / (Z.std(0, ddof=1) / np.sqrt(n))
        null_max[p] = np.abs(tp).max()
    u = np.quantile(null_max, 0.95)
    fwe = np.where(np.abs(tmap) >= u, tmap, 0).astype(np.float32)
    if key == "avg":
        nif = nib.Nifti1Image(fwe, ref.affine)
        nib.save(nif, OUT / "taskgtrest_tmap_FWE05.nii")
    else:
        nib.save(nib.Nifti1Image(fwe, ref.affine),
                 OUT / f"taskgtrest_{key}_tmap_FWE05.nii")
    print(f"{key}: n={n} maxT={np.abs(t_obs).max():.2f} FWE05_u={u:.3f} "
          f"vox={int((np.abs(tmap) >= u).sum())}", flush=True)
print("S24_DONE")
