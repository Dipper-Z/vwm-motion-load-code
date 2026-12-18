#!/usr/bin/env python
"""Group FWE .05 maps for all 17 group contrasts (single precomputed engine, fast).

User directive 2026-09-29: FWE .05 only, no other corrections.
Spec identical to s24_group_fwe.py:
  - inputs  : derivatives/pyfirstlevel/<sub>/con_run-N_<contrast>.nii
  - mask    : voxels finite in every subject AND with cross-subject sd > 1e-6
              (degenerate zero-variance voxels make the null max|T| NaN and
              would silently blank the FWE map; dropping them is numeric
              hygiene, not an extra correction)
  - t_obs   : one-sample t across subjects (float64)
  - null    : two-sided max|T| over space per sign flip (10,000, seed 20260929)
  - FWE map : t where |t| >= 95th percentile of null max|T|, else 0

For sign vector s in {-1,+1}^n and Z = s[:,None]*Y (the per-flip loop in
s24_group_fwe.py):
  mean(Z) = (s @ Y)/n = g/n,  SS(Z) = sum(Y**2) (signs cancel)
  t(Z)    = g*sqrt(n-1)/sqrt(n*SS - g**2)          [exact algebra]
so each 1000-flip chunk is one (V_chunk x n) @ (n x 1000) sgemm + element
work. Voxels are split across worker processes (single-threaded BLAS each);
per-worker local max|T| vectors are reduced elementwise. Verified against
the s24 per-flip loop on 25 random flips per map (float64, assert < 1e-6).

Maps (17): taskgtrest_run{1..4} + taskgtrest(4-run avg per subject)
           loadcons_run{1..4}_{L4gtL2,L7gtL4,L7gtL2}
Outputs:   derivatives/pygroup/taskgtrest_tmap[_FWE05].nii
           derivatives/pygroup/taskgtrest_runN_tmap[_FWE05].nii
           derivatives/pygroup/loadcons_runN_<c>_tmap[_FWE05].nii
           derivatives/pygroup/group_fwe05_all17_summary.json
"""
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import multiprocessing as mp

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path("/media/dipper/12Tb/article/glm/target_spm_glm")
PY = ROOT / "derivatives/pyfirstlevel"
OUT = ROOT / "derivatives/pygroup"
OUT.mkdir(parents=True, exist_ok=True)
NPERM = 10000
SEED = 20260929
NWORK = 12
CONS = ["L4gtL2", "L7gtL4", "L7gtL2"]

coh = pd.read_csv(ROOT / "derivatives/cohort_60sl.tsv", sep="\t")
subs = coh.loc[coh["include"], "subject"].tolist()

_CACHE = {}


def load_stack(con_name):
    """con_name = e.g. 'run-1_taskgtrest', 'run-2_L4gtL2'. Cached."""
    if con_name not in _CACHE:
        imgs, keep = [], []
        for sub in subs:
            f = PY / sub / f"con_{con_name}.nii"
            if f.exists():
                imgs.append(nib.load(f))
                keep.append(sub)
        _CACHE[con_name] = (
            np.stack([im.get_fdata(dtype=np.float32) for im in imgs]),
            imgs[0], keep,
        )
    return _CACHE[con_name]


def worker_map(job):
    """Local null max|T| per flip for one voxel slice:
    t = g*sqrt(n-1)/sqrt(n*SS - g^2), g = Yt @ S -> (V_slice, 1000)."""
    Yt, S, ss_slice, n = job
    g = (Yt @ S).astype(np.float64)              # (V_slice, 1000)
    t2 = g ** 2 * (n - 1) / np.maximum(n * ss_slice[:, None] - g ** 2, np.finfo(float).tiny)
    return np.sqrt(t2).max(0)                    # (1000,) per-flip max over slice


# map key -> con file stem
MAPS = {}
for r in (1, 2, 3, 4):
    MAPS[f"taskgtrest_run{r}"] = f"run-{r}_taskgtrest"
    for c in CONS:
        MAPS[f"loadcons_run{r}_{c}"] = f"run-{r}_{c}"

# 4-run per-subject average of taskgtrest (subjects present in all four runs)
tg = {r: load_stack(f"run-{r}_taskgtrest") for r in (1, 2, 3, 4)}
common = sorted(set(tg[1][2]) & set(tg[2][2]) & set(tg[3][2]) & set(tg[4][2]))
AVG = (np.stack([sum(tg[r][0][tg[r][2].index(s)] for r in (1, 2, 3, 4)) / 4.0
                 for s in common]), tg[1][1], common)
MAPS["taskgtrest_avg"] = None

rng = np.random.default_rng(SEED)
SIGNS = rng.choice([-1.0, 1.0], size=(NPERM, 55)).astype(np.float32)

summary = []
pool = mp.Pool(NWORK)
for key in MAPS:
    if key == "taskgtrest_avg":
        Y, ref, keep = AVG
    else:
        Y, ref, keep = load_stack(MAPS[key])
    mask = np.isfinite(Y).all(axis=0) & (Y.astype(np.float64).std(0) > 1e-6)
    Ym = np.ascontiguousarray(Y[:, mask].astype(np.float32))     # (n, V)
    n = Ym.shape[0]
    Y64 = Ym.astype(np.float64)
    t_obs = Y64.mean(0) / (Y64.std(0, ddof=1) / np.sqrt(n))
    ss = (Y64 ** 2).sum(0)

    null_max = np.empty(NPERM)
    for a in range(0, NPERM, 1000):
        S = np.ascontiguousarray(SIGNS[a:a + 1000].T)            # (n, 1000)
        V = Ym.shape[1]
        bounds = np.linspace(0, V, NWORK + 1).astype(int)
        jobs = [(np.ascontiguousarray(Ym[:, bounds[i]:bounds[i + 1]].T),
                 S, ss[bounds[i]:bounds[i + 1]], n) for i in range(NWORK)]
        null_max[a:a + 1000] = np.max(np.stack(pool.map(worker_map, jobs)), axis=0)

    # self-check: 25 random flips vs the s24 per-flip loop (float64)
    for p in rng.choice(NPERM, size=25, replace=False):
        s = SIGNS[p].astype(np.float64)
        Z = Y64 * s[:, None]
        tp0 = Z.mean(0) / (Z.std(0, ddof=1) / np.sqrt(n))
        g1 = s @ Y64
        tp1 = g1 * np.sqrt(n - 1) / np.sqrt(n * ss - g1 ** 2)
        rel = float(np.abs(tp0 - tp1).max() / max(np.abs(tp0).max(), 1e-12))
        assert rel < 1e-6, f"self-check failed {key} flip{p}: {rel}"

    u = float(np.quantile(null_max, 0.95))
    tmap = np.zeros(mask.shape, np.float32)
    tmap[mask] = t_obs.astype(np.float32)
    fwe = np.where(np.abs(tmap) >= u, tmap, 0).astype(np.float32)
    tn = "taskgtrest_tmap" if key == "taskgtrest_avg" else f"{key}_tmap"
    nib.save(nib.Nifti1Image(tmap, ref.affine), OUT / f"{tn}.nii")
    nib.save(nib.Nifti1Image(fwe, ref.affine), OUT / f"{tn}_FWE05.nii")
    row = dict(map=key, n=n, vox_in_mask=int(Ym.shape[1]),
               maxT=round(float(np.abs(t_obs).max()), 2), fwe_u=round(u, 3),
               vox_pos=int((tmap >= u).sum()), vox_neg=int((tmap <= -u).sum()))
    summary.append(row)
    print(f"{key}: n={n} V={row['vox_in_mask']} maxT={row['maxT']} "
          f"FWE05_u={row['fwe_u']} vox+={row['vox_pos']} vox-={row['vox_neg']}", flush=True)
pool.close()
pool.join()

(OUT / "group_fwe05_all17_summary.json").write_text(json.dumps(summary, indent=1))
print("S26_DONE")
