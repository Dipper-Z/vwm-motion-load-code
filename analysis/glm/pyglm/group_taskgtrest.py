#!/usr/bin/env python
"""Group-level task>rest from Python first-level outputs (55 subjects).

Per subject: taskgtrest effect = mean over 4 runs of con_run-N_taskgtrest
(single-subject effect sizes, already in equivalent units).
Group: one-sample t (n=55) -> t-map; save effect/LSD maps for BNV.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/media/dipper/12Tb/article/glm/target_spm_glm")
PY = ROOT / "derivatives/pyfirstlevel"
OUT = ROOT / "derivatives/pygroup"
OUT.mkdir(parents=True, exist_ok=True)

coh = pd.read_csv(ROOT / "derivatives/cohort_60sl.tsv", sep="\t")
subs = coh.loc[coh["include"], "subject"].tolist()

# stack per-subject taskgtrest effects
stack = []
keep = []
for sub in subs:
    d = PY / sub
    if not (d / "DONE").exists():
        continue
    imgs = [nib.load(d / f"con_run-{r}_taskgtrest.nii") for r in (1, 2, 3, 4)]
    ref = imgs[0]
    eff = np.mean([im.get_fdata(dtype=np.float32) for im in imgs], axis=0)
    stack.append(eff)
    keep.append(sub)
Y = np.stack(stack)                      # n x X x Y x Z
n = len(keep)
mask = np.all(np.isfinite(Y), axis=0) & (Y[0] != np.nan)
mask = np.isfinite(Y).all(axis=0)
Ym = Y[:, mask]                          # n x V
t = np.zeros(Ym.shape[1])
eff_mean = Ym.mean(axis=0)
sd = Ym.std(axis=0, ddof=1)
with np.errstate(divide="ignore", invalid="ignore"):
    t = eff_mean / (sd / np.sqrt(n))
tmap = np.full(mask.shape, np.nan, np.float32)
tmap[mask] = t.astype(np.float32)

# effective map: mask out non-brain (threshold at |t|>0 display sentinel)
disp = tmap.copy()
disp[~mask] = 0
aff = ref.affine
nib.save(nib.Nifti1Image(disp, aff), OUT / "taskgtrest_tmap.nii")
effmap = np.zeros(mask.shape, np.float32)
effmap[mask] = eff_mean.astype(np.float32)
nib.save(nib.Nifti1Image(effmap, aff), OUT / "taskgtrest_effect.nii")
pd.DataFrame(dict(subject=keep)).to_csv(OUT / "subjects.csv", index=False)
print(f"taskgtrest group: n={n}, maxT={np.nanmax(np.abs(tmap)):.2f}, "
      f"T>3.25 vox={int((np.abs(tmap)>3.248).sum())}, "
      f"T>4.5 vox={int((np.abs(tmap)>4.5).sum())}")
print("PYGROUP_DONE")
