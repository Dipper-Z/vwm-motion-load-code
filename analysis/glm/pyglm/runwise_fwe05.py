#!/usr/bin/env python
"""Versioned Nilearn GLM: four contrasts per logical run; per-map FWE .05 only.

No cross-contrast correction, no FDR, no Holm, and no cluster-extent filter.
FWE is two-sided voxelwise sign-flip max-|T| over the analysis mask.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import nibabel as nib
import nilearn
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path('/media/dipper/12Tb/article/glm/target_spm_glm')
BIDS = Path('/media/dipper/12Tb/VWM/bids_vwm')
FM = BIDS / 'derivatives/fmriprep'
OUT = ROOT / 'derivatives/python_runwise_fwe05_v2'
CELLS = {'run-1': 'static_missing', 'run-2': 'static_shape',
         'run-3': 'dynamic_missing', 'run-4': 'dynamic_shape'}
CONTRASTS = {'taskgtrest': 'load2/3 + load4/3 + load7/3 - rest',
             'L7gtL2': 'load7 - load2', 'L4gtL2': 'load4 - load2',
             'L7gtL4': 'load7 - load4'}
SPEC = {'version': 2, 'n_subjects': 55, 'n_scans': 665, 't_r': 1.0,
        'hrf_model': 'spm + derivative', 'high_pass': 1/128,
        'noise_model': 'ar1', 'smoothing_fwhm': 6.0,
        'signal_scaling': 0, 'scale_description': 'voxelwise percent signal change',
        'rest_offset': 48.0, 'rest_duration': 6.0, 'rest_windows': 12,
        'slice_time_ref': 'preprocessed BOLD JSON StartTime / RepetitionTime',
        'first_level_mask': 'run-specific fMRIPrep MNI res-2 brain mask',
        'group_mask': 'intersection of all 55 fitted masks; finite nonzero-energy effects',
        'continuous_map_storage': 'float32 NIfTI; no integer mask-header quantization',
        'contrasts': CONTRASTS, 'nilearn_version': nilearn.__version__}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def cohort():
    c = pd.read_csv(ROOT / 'derivatives/cohort_60sl.tsv', sep='\t')
    include = c['include'].astype(str).str.lower().isin(['true', '1'])
    subs = sorted(c.loc[include, 'subject'].tolist())
    assert len(subs) == 55 and len(set(subs)) == 55, 'Expected 55 unique included IDs'
    return subs


def build_events(design, run):
    rows = []
    for load in ('load2', 'load4', 'load7'):
        events = design['runs'][run]['conditions'][load]
        assert len(events) == 4
        for e in events:
            assert np.isclose(e['duration'], 45.5)
            rows.append({'onset': float(e['onset']), 'duration': 45.5, 'trial_type': load})
    onsets = sorted(x['onset'] for x in rows)
    assert len(onsets) == len(set(onsets)) == 12
    for onset in onsets:
        assert onset >= 0 and onset + 54 <= 665
        rows.append({'onset': onset + 48, 'duration': 6., 'trial_type': 'rest'})
    return pd.DataFrame(rows).sort_values(['onset', 'trial_type']).reset_index(drop=True)


def inputs(sub, run):
    prefix = FM / sub / 'func' / f'{sub}_task-vwm_{run}_space-MNI152NLin2009cAsym_res-2'
    return {'bold': Path(str(prefix) + '_desc-preproc_bold.nii.gz'),
            'mask': Path(str(prefix) + '_desc-brain_mask.nii.gz'),
            'metadata': Path(str(prefix) + '_desc-preproc_bold.json'),
            'confounds': ROOT / f'derivatives/design/{sub}_{run}_confounds.txt',
            'design': ROOT / f'derivatives/design/{sub}_design.json'}


def contract(sub, run):
    paths = inputs(sub, run)
    files = {}
    for key, p in paths.items():
        st = p.stat()
        files[key] = {'path': str(p), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
        if key in ('metadata', 'confounds', 'design'):
            files[key]['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    meta = json.loads(paths['metadata'].read_text())
    assert np.isclose(meta['RepetitionTime'], 1.)
    assert meta.get('SliceTimingCorrected') is True, 'Timing must be reviewed for uncorrected data'
    assert 'StartTime' in meta, 'Missing slice-timing reference metadata'
    ref = float(meta['StartTime']) / float(meta['RepetitionTime'])
    assert 0 <= ref < 1
    source = (inspect.getsource(build_events) + inspect.getsource(save_float_map)
              + inspect.getsource(fit_run))
    return {'subject': sub, 'run': run, 'spec': SPEC, 'inputs': files,
            'slice_time_ref': ref, 'first_level_code_sha256': hashlib.sha256(source.encode()).hexdigest()}


def same_geometry(a, b):
    assert a.shape[:3] == b.shape[:3], f'Shape mismatch: {a.shape}, {b.shape}'
    assert np.allclose(a.affine, b.affine, atol=1e-5), 'Affine mismatch'


def save_float_map(img, path, brain_mask, positive=False):
    """Write continuous GLM estimates as float32, independent of mask dtype."""
    values = img.get_fdata(dtype=np.float64)
    assert np.isfinite(values[brain_mask]).all(), f'Nonfinite values before save: {path}'
    header = img.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(None, None)
    out = nib.Nifti1Image(values.astype(np.float32), img.affine, header=header)
    out.set_data_dtype(np.float32)
    out.header.set_slope_inter(None, None)
    nib.save(out, path)
    check = nib.load(path)
    assert check.get_data_dtype() == np.dtype(np.float32), f'Non-float32 GLM output: {path}'
    assert check.shape == img.shape and np.allclose(check.affine, img.affine, atol=1e-5)
    saved = check.get_fdata(dtype=np.float32)
    assert np.isfinite(saved[brain_mask]).all(), f'Nonfinite values after save: {path}'
    if positive:
        assert (saved[brain_mask] > 0).all(), f'Nonpositive contrast variance after save: {path}'
    return saved


def preflight():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    ref = None
    for sub in cohort():
        design = json.loads(inputs(sub, 'run-1')['design'].read_text())
        for run in CELLS:
            c = contract(sub, run)
            p = inputs(sub, run)
            im, mask = nib.load(p['bold']), nib.load(p['mask'])
            assert im.shape[3] == 665
            same_geometry(im, mask)
            if ref is None:
                ref = mask
            same_geometry(ref, mask)
            events = build_events(design, run)
            cf = np.loadtxt(p['confounds'], ndmin=2)
            assert cf.shape[0] == 665 and np.isfinite(cf).all()
            rows.append({'subject': sub, 'run': run, 'cell': CELLS[run],
                         'n_rest': int((events.trial_type == 'rest').sum()),
                         'slice_time_ref': c['slice_time_ref'], 'n_confounds': cf.shape[1],
                         'contract_hash': digest(c)})
    pd.DataFrame(rows).to_csv(OUT / 'preflight.tsv', sep='\t', index=False)
    atomic_json(OUT / 'analysis_spec.json', SPEC)
    print('PREFLIGHT_PASS 55 subjects, 220 runs', flush=True)


def fit_run(sub, run):
    from nilearn.glm.first_level import FirstLevelModel
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=int(os.environ.get('GLM_BLAS_THREADS', '2')))
    d = OUT / 'firstlevel' / sub / run
    d.mkdir(parents=True, exist_ok=True)
    with open(d / '.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        c = contract(sub, run)
        signature = digest(c)
        marker = d / 'complete.json'
        if marker.exists():
            saved = json.loads(marker.read_text())
            assert saved['contract_hash'] == signature, f'Changed inputs/model: {d}; use new version directory'
            assert all((d / f).exists() for f in saved['outputs'])
            print(f'SKIP {sub} {run}', flush=True)
            return saved
        start = time.time()
        p = inputs(sub, run)
        im, mask = nib.load(p['bold']), nib.load(p['mask'])
        same_geometry(im, mask)
        assert im.shape[3] == 665
        events = build_events(json.loads(p['design'].read_text()), run)
        cf = np.loadtxt(p['confounds'], ndmin=2)
        assert cf.shape[0] == 665 and np.isfinite(cf).all()
        confounds = pd.DataFrame(cf, columns=[f'confound_{i}' for i in range(cf.shape[1])])
        model = FirstLevelModel(t_r=1., slice_time_ref=c['slice_time_ref'],
                                hrf_model='spm + derivative', drift_model='cosine',
                                high_pass=1/128, noise_model='ar1', smoothing_fwhm=6.,
                                signal_scaling=0, mask_img=str(p['mask']),
                                minimize_memory=True, n_jobs=1)
        model.fit(str(p['bold']), events=events, confounds=confounds)
        design = model.design_matrices_[0]
        assert len(design) == 665 and np.isfinite(design.to_numpy()).all()
        assert np.linalg.matrix_rank(design.to_numpy()) == design.shape[1], 'Rank deficient design'
        outputs = ['events.tsv', 'design.tsv', 'mask.nii.gz']
        events.to_csv(d / 'events.tsv', sep='\t', index=False)
        design.to_csv(d / 'design.tsv', sep='\t', index=False)
        nib.save(model.masker_.mask_img_, d / 'mask.nii.gz')
        brain = model.masker_.mask_img_.get_fdata() > 0
        saved_effects = {}
        for name, expr in {**CONTRASTS, 'beta_load2': 'load2', 'beta_load4': 'load4',
                           'beta_load7': 'load7', 'beta_rest': 'rest'}.items():
            imgs = model.compute_contrast(expr, stat_type='t', output_type='all')
            saved_effects[name] = save_float_map(
                imgs['effect_size'], d / f'{name}_effect_size.nii.gz', brain)
            save_float_map(imgs['effect_variance'], d / f'{name}_effect_variance.nii.gz',
                           brain, positive=True)
            for kind in ('effect_size', 'effect_variance'):
                outputs.append(f'{name}_{kind}.nii.gz')
        identities = {
            'L7gtL2': saved_effects['beta_load7'] - saved_effects['beta_load2'],
            'L4gtL2': saved_effects['beta_load4'] - saved_effects['beta_load2'],
            'L7gtL4': saved_effects['beta_load7'] - saved_effects['beta_load4'],
            'taskgtrest': (saved_effects['beta_load2'] + saved_effects['beta_load4']
                           + saved_effects['beta_load7']) / 3 - saved_effects['beta_rest']}
        identity_errors = {}
        for name, expected in identities.items():
            error = np.abs(saved_effects[name][brain] - expected[brain])
            identity_errors[name] = float(error.max())
            assert identity_errors[name] <= 2e-5, (
                f'Contrast-beta identity failed for {name}: {identity_errors[name]}')
        sv = np.linalg.svd(design.to_numpy(), compute_uv=False)
        record = {'contract_hash': signature, 'contract': c, 'outputs': outputs,
                  'elapsed_seconds': time.time()-start, 'n_mask_voxels': int(brain.sum()),
                  'design_rank': int(np.linalg.matrix_rank(design.to_numpy())),
                  'design_columns': design.shape[1], 'condition_number': float(sv[0]/sv[-1]),
                  'continuous_output_dtype': 'float32',
                  'contrast_beta_identity_max_abs': identity_errors}
        atomic_json(marker, record)
        print(f'FIT_DONE {sub} {run} {record["elapsed_seconds"]:.1f}s', flush=True)
        return record


def firstlevel(workers, only_subject=None, only_run=None):
    jobs = [(s, r) for s in cohort() for r in CELLS
            if (only_subject is None or s == only_subject) and (only_run is None or r == only_run)]
    assert jobs
    if workers == 1:
        for s, r in jobs:
            fit_run(s, r)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fit_run, s, r): (s, r) for s, r in jobs}
            for f in as_completed(futures):
                f.result()
    print(f'FIRSTLEVEL_DONE requested_runs={len(jobs)}', flush=True)


def t_stat(Y):
    Y = np.asarray(Y, dtype=np.float64)
    n = Y.shape[0]
    return Y.mean(0) / np.sqrt(np.maximum(Y.var(0, ddof=1), 1e-24) / n)


def permutation_max_t(Y, n_perm=10000, seed=20260929, batch=64):
    """Return per-image TWO-SIDED spatial max-T; no across-image maximum."""
    Y = np.asarray(Y, dtype=np.float64)
    assert Y.ndim == 2 and Y.shape[0] > 1 and Y.shape[1] > 0 and np.isfinite(Y).all()
    n = len(Y)
    m2 = np.square(Y).sum(0)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for lo in range(0, n_perm, batch):
        hi = min(n_perm, lo+batch)
        signs = rng.choice([-1., 1.], size=(hi-lo, n))
        mean = (signs @ Y) / n
        var = np.maximum((m2[None, :] - n * mean**2) / (n-1), 1e-24)
        null[lo:hi] = np.max(np.abs(mean / np.sqrt(var/n)), axis=1)
    assert np.isfinite(null).all()
    return null


def fwe_pvalues(observed, null):
    sorted_null = np.sort(np.asarray(null))
    counts = len(null) - np.searchsorted(sorted_null, np.abs(observed), side='left')
    return (1+counts)/(len(null)+1)


def save_volume(path, values, mask, ref, outside=0.):
    v = np.full(mask.shape, outside, dtype=np.float32)
    v[mask] = values
    nib.save(nib.Nifti1Image(v, ref.affine), path)


def group(n_perm=10000, batch=64, threads=8, only_run=None, only_contrast=None):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=threads)
    assert n_perm == 10000, 'Production specification fixes 10,000 randomizations'
    subjects = cohort()
    summary = []
    for run, cell in CELLS.items():
        if only_run and run != only_run:
            continue
        common, ref, hashes = None, None, []
        for sub in subjects:
            d = OUT / 'firstlevel' / sub / run
            rec = json.loads((d/'complete.json').read_text())
            assert rec['contract_hash'] == digest(contract(sub, run)), f'Stale fit: {sub} {run}'
            assert all((d/f).exists() for f in rec['outputs'])
            hashes.append(rec['contract_hash'])
            m = nib.load(d/'mask.nii.gz')
            if ref is None:
                ref = m
                common = m.get_fdata() > 0
            else:
                same_geometry(ref, m)
                common &= m.get_fdata() > 0
        assert common.any()
        for name in CONTRASTS:
            if only_contrast and name != only_contrast:
                continue
            d = OUT / 'group' / run / name
            d.mkdir(parents=True, exist_ok=True)
            signature = digest({'inputs': hashes, 'name': name, 'n_perm': n_perm,
                                'seed': 20260929, 'two_sided': True, 'alpha': .05,
                                'code': inspect.getsource(t_stat)+inspect.getsource(permutation_max_t)+inspect.getsource(fwe_pvalues)+inspect.getsource(group)})
            if (d/'complete.json').exists():
                rec = json.loads((d/'complete.json').read_text())
                assert rec['signature'] == signature, 'Changed group specification; use new output version'
                summary.append(rec)
                print(f'GROUP_SKIP {run} {name}', flush=True)
                continue
            Y = []
            for sub in subjects:
                im = nib.load(OUT/'firstlevel'/sub/run/f'{name}_effect_size.nii.gz')
                same_geometry(ref, im)
                Y.append(im.get_fdata(dtype=np.float64)[common])
            Y = np.asarray(Y)
            assert np.isfinite(Y).all(), 'Nonfinite effect inside common brain mask'
            # Sign-invariant eligibility; never define the mask from observed t/p.
            valid = np.square(Y).sum(0) > 1e-24
            mask = common.copy()
            mask[common] = valid
            excluded = int((~valid).sum())
            Y = Y[:, valid]
            assert Y.shape[0] == 55 and Y.shape[1] > 1000
            t = t_stat(Y)
            null = permutation_max_t(Y, n_perm, batch=batch)
            p = fwe_pvalues(t, null)
            significant = p < .05
            # Strict empirical rejection boundary (ties counted using >=).
            boundary = np.sort(null)[int(np.floor(.95*(n_perm+1)))]
            threshold = float(np.nextafter(boundary, np.inf))
            assert np.array_equal(significant, np.abs(t) >= threshold)
            np.save(d/'null_max_abs_t.npy', null)
            save_volume(d/'t.nii.gz', t, mask, ref)
            save_volume(d/'effect_mean.nii.gz', Y.mean(0), mask, ref)
            save_volume(d/'p_fwe.nii.gz', p, mask, ref, outside=1.)
            save_volume(d/'t_FWE05.nii.gz', np.where(significant, t, 0), mask, ref)
            save_volume(d/'mask.nii.gz', np.ones(Y.shape[1]), mask, ref)
            rows = []
            full_t = np.zeros(mask.shape); full_t[mask] = t
            full_p = np.ones(mask.shape); full_p[mask] = p
            for direction, tail in [('positive', t>0), ('negative', t<0)]:
                selected = np.zeros(mask.shape, bool); selected[mask] = significant & tail
                labels, count = ndimage.label(selected)
                for i in range(1, count+1):
                    coords = np.argwhere(labels == i)
                    vals = full_t[tuple(coords.T)]
                    peak = coords[np.argmax(np.abs(vals))]
                    xyz = nib.affines.apply_affine(ref.affine, peak)
                    rows.append({'direction': direction, 'component': i, 'k_voxels': len(coords),
                                 'peak_t': float(full_t[tuple(peak)]), 'peak_p_fwe': float(full_p[tuple(peak)]),
                                 'x': xyz[0], 'y': xyz[1], 'z': xyz[2]})
            pd.DataFrame(rows, columns=['direction','component','k_voxels','peak_t','peak_p_fwe','x','y','z']).to_csv(d/'components.csv', index=False)
            rec = {'signature': signature, 'run': run, 'cell': cell, 'contrast': name,
                   'n': 55, 'subject_order': subjects, 'mask_voxels': int(mask.sum()),
                   'excluded_zero_energy': excluded, 'n_perm': n_perm,
                   'seed': 20260929, 'correction': 'per-map voxelwise two-sided max-|T| FWE',
                   'alpha': .05, 'across_contrast_correction': False, 'extent_filter': None,
                   'threshold_abs_t': threshold, 'min_p_fwe': float(p.min()),
                   'positive_voxels': int((significant & (t>0)).sum()),
                   'negative_voxels': int((significant & (t<0)).sum()),
                   'max_t': float(t.max()), 'min_t': float(t.min()),
                   'components_are_descriptive': True}
            atomic_json(d/'complete.json', rec)
            summary.append(rec)
            print(f'GROUP_DONE {run} {name} positive={rec["positive_voxels"]} negative={rec["negative_voxels"]} u={threshold:.4f}', flush=True)
    pd.DataFrame(summary).drop(columns=['subject_order'], errors='ignore').to_csv(OUT/'group_summary.tsv', sep='\t', index=False)


def status():
    result = {}
    for run in CELLS:
        result[run] = {'firstlevel_complete': sum((OUT/'firstlevel'/s/run/'complete.json').exists() for s in cohort()),
                       'group_complete': sum((OUT/'group'/run/c/'complete.json').exists() for c in CONTRASTS)}
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['preflight','firstlevel','group','status'])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--subject'); p.add_argument('--run', choices=list(CELLS))
    p.add_argument('--contrast', choices=list(CONTRASTS))
    p.add_argument('--batch', type=int, default=64); p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    if a.stage == 'preflight': preflight()
    elif a.stage == 'firstlevel': firstlevel(a.workers, a.subject, a.run)
    elif a.stage == 'group': group(batch=a.batch, threads=a.threads, only_run=a.run, only_contrast=a.contrast)
    else: status()


if __name__ == '__main__':
    main()
