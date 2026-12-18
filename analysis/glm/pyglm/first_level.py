#!/usr/bin/env python
"""Python first-level GLM (nilearn) — full SPM-spec parity, no MATLAB.

Usage:  python first_level.py <subject>   (e.g. sub-EXAMPLE)

Spec parity with the precomputed SPM pipeline (s02/s16):
  - input:  fmriprep desc-preproc BOLD (unsmoothed)
  - smoothing: 6 mm FWHM (in-memory, nilearn)
  - HRF: canonical SPM + temporal derivative
  - high-pass: cosine, 128 s
  - noise: AR(1) prewhitening (Cochrane-Orcutt, approximates SPM AR(1))
  - confounds: 6 motion + CSF + WM (+ per-run outliers) from design txt
  - conditions: load2/4/7 (45.5 s boxcar) + explicit rest (onset=block+48, 6 s)
  - contrasts per run: L4gtL2, L7gtL4, L7gtL2, loadavg, taskgtrest
Output: derivatives/pyfirstlevel/<sub>/con_<name>.nii (+ beta-free, minimized mem)
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path("/media/dipper/12Tb/article/glm/target_spm_glm")
BIDS = Path("/media/dipper/12Tb/VWM/bids_vwm")
FM = BIDS / "derivatives/fmriprep"
OUTROOT = ROOT / "derivatives/pyfirstlevel"

RUNS = ["run-1", "run-2", "run-3", "run-4"]
LOADS = ["load2", "load4", "load7"]


def build_events(design_json, run):
    R = design_json["runs"][run]
    rows = []
    for L in LOADS:
        for c in R["conditions"][L]:
            rows.append(dict(onset=c["onset"], duration=c["duration"], trial_type=L))
    allb = sorted(c["onset"] for L in LOADS for c in R["conditions"][L])
    for o in allb:  # 12 windows: every block ends with EXTRA_REST (stim program v10)
        rows.append(dict(onset=o + 48.0, duration=6.0, trial_type="rest"))
    return pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)


def main(sub):
    outdir = OUTROOT / sub
    done = outdir / "DONE"
    if done.exists():
        print(f"[skip] {sub}")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    dj = json.load(open(ROOT / f"derivatives/design/{sub}_design.json"))

    from nilearn.glm.first_level import FirstLevelModel

    model = FirstLevelModel(
        t_r=1.0,
        hrf_model="spm + derivative",
        drift_model="cosine",
        high_pass=1.0 / 128.0,
        noise_model="ar1",
        smoothing_fwhm=6.0,
        signal_scaling=0,
        minimize_memory=True,
        n_jobs=1,
    )

    cons = {}
    for run in RUNS:
        bold = FM / sub / "func" / (
            f"{sub}_task-vwm_{run}_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz")
        assert bold.exists(), bold
        conf = np.loadtxt(ROOT / f"derivatives/design/{sub}_{run}_confounds.txt", ndmin=2)
        if conf.shape[0] != 665:
            conf = conf.T
        conf_df = pd.DataFrame(conf, columns=[f"c{i}" for i in range(conf.shape[1])])
        events = build_events(dj, run)
        model.fit(str(bold), events=events, confounds=conf_df)
        for cname, expr in [
            ("L4gtL2", "load4 - load2"),
            ("L7gtL4", "load7 - load4"),
            ("L7gtL2", "load7 - load2"),
            ("loadavg", "load2/3 + load4/3 + load7/3"),
            ("taskgtrest", "load2/3 + load4/3 + load7/3 - rest"),
        ]:
            eff = model.compute_contrast(expr, stat_type="t", output_type="effect_size")
            cons[f"{run}_{cname}"] = eff
        print(f"  [{run}] fitted", flush=True)

    ref = next(iter(cons.values()))
    for name, img in cons.items():
        nib.save(img, outdir / f"con_{name}.nii")
    done.touch()
    print(f"[DONE] {sub}: {len(cons)} contrasts")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sub-EXAMPLE")
