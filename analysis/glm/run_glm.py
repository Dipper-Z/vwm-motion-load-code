#!/usr/bin/env python
"""Static/dynamic whole-brain load contrasts, group-level only.

Reuses the precomputed subject-level effect images written by
target_spm_glm/derivatives/python_runwise_fwe05_v2.  No first-level model is refitted.
Each map is inferred with the precomputed 10,000-sign-flip max-|T| engine and the common
four-task mask, exactly as the published 4-task-average maps.

Models
------
static   L4>L2, L7>L4, L7>L2   weights [.5,.5,0,0] on run 1..4
dynamic  L4>L2, L7>L4, L7>L2   weights [0,0,.5,.5]
detection x L4>L2, L7>L4       prebuilt subject images in manuscript_20261010/unified_load/inputs
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path('/media/dipper/12Tb/article/glm')
OUT = ROOT / 'revision_20261112/analysis/glm_static_dynamic_20261112'
GLM = ROOT / 'target_spm_glm/derivatives/python_runwise_fwe05_v2'
ENGINE_PATH = ROOT / 'target_spm_glm/scripts/pyglm/runwise_fwe05.py'
MASK_PATH = ROOT / 'roi_reselection_20261008/spm_fwe/inputs/common_four_task_mask.nii'
SUBJECTS = ROOT / 'roi_reselection_20261008/spm_fwe/subjects.tsv'
ATLAS = ROOT / 'brainnetome_gppi_20261009/atlas/BN246_on_GLM_grid.nii.gz'
RUNS = ['run-1', 'run-2', 'run-3', 'run-4']
PARCELLS = {127: 'L A7c', 128: 'R A7c', 133: 'L A7ip', 134: 'R A7ip',
            201: 'L V5/MT+', 202: 'R V5/MT+', 209: 'L lsOccG', 210: 'R lsOccG'}

MODELS = [
    ('static_L7gtL2', 'static', 'L7gtL2', [0.5, 0.5, 0.0, 0.0]),
    ('dynamic_L7gtL2', 'dynamic', 'L7gtL2', [0.0, 0.0, 0.5, 0.5]),
    ('static_L4gtL2', 'static', 'L4gtL2', [0.5, 0.5, 0.0, 0.0]),
    ('dynamic_L4gtL2', 'dynamic', 'L4gtL2', [0.0, 0.0, 0.5, 0.5]),
    ('static_L7gtL4', 'static', 'L7gtL4', [0.5, 0.5, 0.0, 0.0]),
    ('dynamic_L7gtL4', 'dynamic', 'L7gtL4', [0.0, 0.0, 0.5, 0.5]),
]
PREBUILT = [
    ('detection_L4gtL2', ROOT / 'manuscript_20261010/unified_load/inputs/detection_by_load_L4gtL2', 'L4gtL2'),
    ('detection_L7gtL4', ROOT / 'manuscript_20261010/unified_load/inputs/detection_by_load_L7gtL4', 'L7gtL4'),
]


def load_engine():
    spec = importlib.util.spec_from_file_location('precomputed_glm_engine', ENGINE_PATH)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


def subjects():
    return pd.read_csv(SUBJECTS, sep='\t').subject.tolist()


def subject_stack(contrast, weights, subs, common):
    """55 x voxels matrix of the weighted run contrast."""
    Y = []
    for sub in subs:
        acc = None
        for run, w in zip(RUNS, weights):
            if w == 0:
                continue
            img = nib.load(GLM / 'firstlevel' / sub / run / f'{contrast}_effect_size.nii.gz')
            d = np.asanyarray(img.dataobj, dtype=np.float32)
            acc = w * d if acc is None else acc + w * d
        assert acc is not None
        Y.append(acc[common])
    return np.stack(Y).astype(np.float64)


def prebuilt_stack(folder, subs, common):
    Y = []
    for sub in subs:
        d = np.asanyarray(nib.load(folder / f'{sub}.nii').dataobj, dtype=np.float32)
        Y.append(d[common])
    return np.stack(Y).astype(np.float64)


def run_model(engine, key, Y, ref, common, kind, source):
    began = time.time()
    folder = OUT / 'group' / key
    folder.mkdir(parents=True, exist_ok=True)
    keep = np.square(Y).sum(0) > 1e-24
    mask = common.copy()
    mask[common] = keep
    Yk = Y[:, keep]
    observed = engine.t_stat(Yk)
    print(f'Start {key}: {Yk.shape[0]} subjects, {Yk.shape[1]} voxels; 10,000 sign flips', flush=True)
    null = engine.permutation_max_t(Yk, n_perm=10000, seed=20260929, batch=64)
    p = engine.fwe_pvalues(observed, null)
    significant = p < .05
    threshold = float(np.nextafter(np.sort(null)[int(np.floor(.95 * 10001))], np.inf))
    for name, values, outside in [
            ('t', observed, 0.), ('effect_mean', Yk.mean(0), 0.), ('p_fwe', p, 1.),
            ('t_FWE05', np.where(significant, observed, 0.), 0.)]:
        engine.save_volume(folder / f'{name}.nii.gz', values, mask, ref, outside)
    engine.save_volume(folder / 'mask.nii.gz', np.ones(Yk.shape[1]), mask, ref)
    np.save(folder / 'null_max_abs_t.npy', null)
    record = dict(
        key=key, kind=kind, contrast=source.get('contrast', ''),
        model=source, n_subjects=int(Y.shape[0]),
        source_glm=str(GLM), engine=str(ENGINE_PATH), n_perm=10000, seed=20260929,
        threshold_t=threshold, threshold_abs_t=threshold, alpha=.05,
        extent_k_voxels=0, search_voxels=int(mask.sum()),
        positive_voxels=int((significant & (observed > 0)).sum()),
        negative_voxels=int((significant & (observed < 0)).sum()),
        max_t=float(observed.max()), min_t=float(observed.min()),
        correction='per-map voxelwise two-sided spatial max-|T| sign-flip FWE',
        across_map_correction=False, firstlevel_refitted=False,
        input_preparation='precomputed per-subject planned effect images',
        seconds=time.time() - began)
    (folder / 'complete.json').write_text(json.dumps(record, indent=2))
    print(f'Done {key}: T={threshold:.4f}, +{record["positive_voxels"]}, -{record["negative_voxels"]}, '
          f'{record["seconds"]:.1f}s', flush=True)
    return record


def run_all():
    threadpool_limits(1)
    engine = load_engine()
    subs = subjects()
    ref = nib.load(MASK_PATH)
    common = np.asanyarray(ref.dataobj) > 0
    OUT.joinpath('group').mkdir(parents=True, exist_ok=True)
    rows = []
    for key, motion, contrast, weights in MODELS:
        Y = subject_stack(contrast, weights, subs, common)
        rows.append(run_model(engine, key, Y, ref, common, 'static_dynamic_glm',
                              dict(motion=motion, contrast=contrast, run_weights=weights)))
        pd.DataFrame(rows).to_csv(OUT / 'group_summary.tsv', sep='\t', index=False)
    for key, folder, contrast in PREBUILT:
        Y = prebuilt_stack(folder, subs, common)
        rows.append(run_model(engine, key, Y, ref, common, 'detection_by_load',
                              dict(motion='both', contrast=contrast,
                                   source_inputs=str(folder))))
        pd.DataFrame(rows).to_csv(OUT / 'group_summary.tsv', sep='\t', index=False)
    print('ALL_DONE', flush=True)


def peaks():
    """Peak t / surviving voxels inside the eight full Brainnetome parcels."""
    atlas = np.asanyarray(nib.load(ATLAS).dataobj)
    ref = nib.load(MASK_PATH)
    affine = ref.affine
    common = np.asanyarray(ref.dataobj) > 0
    rows = []
    for rec in pd.read_csv(OUT / 'group_summary.tsv', sep='\t').itertuples():
        folder = OUT / 'group' / rec.key
        t = np.asanyarray(nib.load(folder / 't.nii.gz').dataobj).astype(np.float64)
        thr = float(rec.threshold_t)
        for label, name in PARCELLS.items():
            m = (atlas == label) & common
            vals = t[m]
            n = int((vals > thr).sum())
            i = int(np.argmax(vals))
            vox = np.argwhere(m)[i]
            xyz = nib.affines.apply_affine(affine, vox)
            rows.append(dict(model=rec.key, roi=name, bn_id=label, n_parcel_voxels=int(m.sum()),
                             n_surviving=int(n), peak_t=float(vals.max()),
                             x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]),
                             threshold_t=thr))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'roi_peaks.tsv', sep='\t', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'peaks'])
    a = ap.parse_args()
    if a.stage == 'run':
        run_all()
    else:
        peaks()
