"""Atlas/coverage and whole-block input audit; no GLM reanalysis."""
import shutil
import subprocess
import os
import json
import numpy as np
import pandas as pd
import nibabel as nib
from common import *

def main():
    qc=ROOT/'02_roi_qc'; atlas=qc/'atlas'; masks=qc/'masks'
    atlas.mkdir(parents=True,exist_ok=True);masks.mkdir(exist_ok=True)
    for name in ['BN_Atlas_246_2mm.nii.gz','BN_Atlas_246_LUT.txt','BNA_subregions.xlsx','lin6_to_2009c.mat']:
        shutil.copy2(ATLAS_SOURCE/name,atlas/name)
    # Reapply the recorded anatomical affine to the complete label atlas.
    ref=paths(cohort()[0],'run-1')['mask']
    env=dict(os.environ,FSLDIR='/home/dipper/fsl',FSLOUTPUTTYPE='NIFTI_GZ')
    subprocess.run(['/home/dipper/fsl/bin/flirt','-in',str(atlas/'BN_Atlas_246_2mm.nii.gz'),
        '-ref',str(ref),'-applyxfm','-init',str(atlas/'lin6_to_2009c.mat'),
        '-interp','nearestneighbour','-out',str(atlas/'BN246_on_BOLD_grid.nii.gz')],env=env,check=True)
    img=nib.load(atlas/'BN246_on_BOLD_grid.nii.gz')
    data=img.get_fdata(); labels=np.rint(data).astype(np.int16)
    if not np.allclose(data,labels):raise ValueError('Atlas labels are not integers')
    lut={int(l.split()[0]):l.split()[1] for l in (atlas/'BN_Atlas_246_LUT.txt').read_text().splitlines() if l.strip()}
    original=nib.load(atlas/'BN_Atlas_246_2mm.nii.gz').get_fdata()
    table=pd.read_csv(ROI_FILE,sep='\t'); rows=[]
    for r in table.itertuples(index=False):
        expected=f'{r.label}_{r.hemisphere}'
        if lut[r.bn_id]!=expected:raise ValueError((r.bn_id,lut[r.bn_id],expected))
        rm=labels==r.bn_id
        if not rm.any():raise ValueError(f'Empty atlas parcel {r.roi_id}')
        dest=masks/f'{r.roi_id}.nii.gz'
        nib.save(nib.Nifti1Image(rm.astype(np.uint8),img.affine),dest)
        center=nib.affines.apply_affine(img.affine,np.argwhere(rm)).mean(axis=0)
        if (center[0]>=0) != (r.hemisphere=='R'):raise ValueError(f'Hemisphere mismatch {r.roi_id}')
        record=r._asdict();record['status']='MASK_PREPARED'
        rows.append(dict(record,mask=str(dest),lut_name=lut[r.bn_id],
            n_atlas_voxels=int(rm.sum()),n_native_atlas_voxels=int((original==r.bn_id).sum()),
            centroid_x=float(center[0]),centroid_y=float(center[1]),centroid_z=float(center[2])))
    table=pd.DataFrame(rows);table.to_csv(qc/'ROI_masks.tsv',sep='\t',index=False)
    config=dict(bids_root=str(BIDS),cohort_tsv=str(COHORT),glm_root=str(GLM),
        tr=1.,dt=.05,lambda_rel=.01,block_duration=45.5,rest_offset=48.,rest_duration=6.,
        roi_signal='nuisance-adjusted covariance PC1; sign aligned to adjusted ROI mean; sample-SD standardized',
        psychological_definition='complete 45.5s mini-block for each load plus 6s explicit rest',
        stage_regressors=False,trial_level_analysis=False,workers=8,
        roi_mask='full BN parcel intersect each run brain mask and finite nonzero-variance BOLD voxels',
        main_family=104,behavior_family=208,contrast='four-task equal mean Load7-Load2',
        behavior=['accuracy_all_trials','rt_correct_ms'],bootstrap_replicates=5000,bootstrap_seed=20261010)
    json_write(ROOT/'00_contract/model_config.json',config)
    runs=[]; coverage=[]; blocks_all=[]
    roi_masks=[nib.load(p).get_fdata()>0 for p in table['mask']]
    subjects=cohort()
    if len(subjects)!=55:raise ValueError('Precomputed cohort must have N55')
    for s in subjects:
        for run,cell in CELLS.items():
            p=paths(s,run)
            for key in ['bold','mask','meta','design','events','confounds']:
                if not p[key].exists():raise FileNotFoundError(p[key])
            b=nib.load(p['bold']);bm=nib.load(p['mask'])
            if b.shape[:3]!=img.shape or not np.allclose(b.affine,img.affine):raise ValueError(f'{s} {run} BOLD grid mismatch')
            meta=json.loads(p['meta'].read_text());n=b.shape[-1]
            dm=pd.read_csv(p['design'],sep='\t')
            if len(dm)!=n:raise ValueError(f'{s} {run} design length mismatch')
            ev=pd.read_csv(p['events'],sep='\t')
            blocks=ev.groupby('block').agg(onset=('onset','min'),load=('load','first'),n_trials=('trial','count'),n_loads=('load','nunique')).reset_index()
            if len(blocks)!=12 or not (blocks.n_trials==4).all() or not (blocks.n_loads==1).all():raise ValueError(f'{s} {run} incomplete blocks')
            if set(blocks.load)!=set(LOADS):raise ValueError('Missing load')
            if float((blocks.onset+config['rest_offset']+config['rest_duration']).max())>n:raise ValueError('Block exceeds run')
            for r in blocks.itertuples():
                blocks_all.append(dict(subject=s,run=run,cell=cell,block=r.block,load=r.load,
                    onset=r.onset,duration=45.5,rest_onset=r.onset+48,rest_duration=6,n_trials=r.n_trials))
            cf=pd.read_csv(p['confounds'],sep='\t')
            fd=pd.to_numeric(cf.framewise_displacement,errors='coerce')
            runs.append(dict(subject=s,run=run,cell=cell,n_scans=n,n_blocks=len(blocks),n_trials=len(ev),
                blocks_L2=int((blocks.load==2).sum()),blocks_L4=int((blocks.load==4).sum()),blocks_L7=int((blocks.load==7).sum()),
                start_time=float(meta['StartTime']),mean_FD=float(fd.mean()),max_FD=float(fd.max()),
                n_FD_gt_05=int((fd>.5).sum()),bold=str(p['bold']),design=str(p['design'])))
            valid=bm.get_fdata()>0
            for r,rm in zip(table.itertuples(),roi_masks):
                coverage.append(dict(subject=s,run=run,roi_id=r.roi_id,n_atlas_voxels=int(rm.sum()),
                    n_brain_mask_voxels=int((rm&valid).sum()),brain_mask_coverage=float((rm&valid).sum()/rm.sum())))
    pd.DataFrame(runs).to_csv(ROOT/'01_timing_audit/run_input_audit.tsv',sep='\t',index=False)
    pd.DataFrame(blocks_all).to_csv(ROOT/'01_timing_audit/block_mapping.tsv',sep='\t',index=False)
    pd.DataFrame(coverage).to_csv(qc/'run_roi_coverage.tsv',sep='\t',index=False)
    hashes={str(p):sha(p) for p in [ROI_FILE,EDGE_FILE,COHORT,ESTIMATOR,*atlas.iterdir()] if p.is_file()}
    precomputed=dict(status='PRESET_BEFORE_FIRST_NEW_FIT',n_subjects=55,n_runs=220,n_rois=18,n_edges=104,
        source_sha256=hashes,atlas_registration='existing anatomical lin6_to_2009c affine; nearest-neighbour label resampling; approximate mapping',
        spatial_QC='integer labels; LUT IDs; left/right centroids; exact output/BOLD grids; run brain-mask coverage',
        original_GLMS_unchanged=True,all_rounds_disclosed=True,selection='user fixed literature atlas candidates, independent of GLM significance',
        psychological_definition=config['psychological_definition'],roi_mask=config['roi_mask'])
    json_write(ROOT/'00_contract/PRESET.json',precomputed)
    print(f'PREPARED: {len(runs)} runs; {len(table)} full atlas masks; {len(edges())} fixed edges',flush=True)
    print(pd.DataFrame(coverage).groupby('roi_id').brain_mask_coverage.agg(['min','mean']).to_string(),flush=True)

if __name__=='__main__':main()
