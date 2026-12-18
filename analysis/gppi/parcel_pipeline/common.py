"""Precomputed 104-edge, whole-block N55 gPPI configuration and shared helpers."""
from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BIDS = Path('/media/dipper/12Tb/VWM/bids_vwm')
GLM = ROOT.parent / 'target_spm_glm/derivatives/python_runwise_fwe05_v2'
COHORT = ROOT.parent / 'target_spm_glm/derivatives/cohort_60sl.tsv'
ATLAS_SOURCE = ROOT.parent / 'brainnetome_gppi_20261009/atlas'
ESTIMATOR = ROOT.parent / 'gppi_glm_literature_20261002/run_gppi.py'
CELLS = {'run-1':'static_missing','run-2':'static_shape',
         'run-3':'dynamic_missing','run-4':'dynamic_shape'}
LOADS = [2,4,7]
ROI_FILE = ROOT / '00_contract/tables/VWM_20261010_18ROI_literature_candidates.tsv'
EDGE_FILE = ROOT / '00_contract/tables/VWM_20261010_104edges_literature_scope.tsv'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def cohort():
    d=pd.read_csv(COHORT,sep='\t')
    return sorted(d.loc[d.include.astype(str).str.lower().isin(['1','true']),'subject'])

def rois():
    return pd.read_csv(ROOT / '02_roi_qc/ROI_masks.tsv',sep='\t')

def edges():
    return pd.read_csv(EDGE_FILE,sep='\t')

def paths(subject,run):
    func=BIDS/'derivatives/fmriprep'/subject/'func'
    prefix=f'{subject}_task-vwm_{run}_space-MNI152NLin2009cAsym_res-2'
    plain=func/f'{prefix}_desc-preproc_bold.nii'
    return dict(bold=plain if plain.exists() else func/f'{prefix}_desc-preproc_bold.nii.gz',
        mask=func/f'{prefix}_desc-brain_mask.nii.gz',
        meta=func/f'{prefix}_desc-preproc_bold.json',
        confounds=func/f'{subject}_task-vwm_{run}_desc-confounds_timeseries.tsv',
        events=BIDS/subject/'func'/f'{subject}_task-vwm_{run}_events.tsv',
        design=GLM/'firstlevel'/subject/run/'design.tsv')

def engine():
    spec=importlib.util.spec_from_file_location('precomputed_gppi_operator',ESTIMATOR)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.CFG=json.loads((ROOT/'00_contract/model_config.json').read_text())
    return m

def json_write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))

def finite(x):
    if isinstance(x,dict):return {k:finite(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [finite(v) for v in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
