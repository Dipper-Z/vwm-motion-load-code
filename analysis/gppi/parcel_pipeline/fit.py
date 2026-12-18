"""Actual BOLD fitting of only the fixed 104 whole-block ordered edges."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import datetime
import time
import json
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import linalg
from common import *

@lru_cache(maxsize=1)
def cached():
    return engine(),rois(),[nib.load(p).get_fdata()>0 for p in rois()['mask']],edges()

def run_one(subject,run):
    began=time.time();m,table,masks,edge_table=cached();p=paths(subject,run)
    dest=ROOT/'03_first_level'/subject;dest.mkdir(parents=True,exist_ok=True)
    info_file=dest/f'{run}_info.json'
    if info_file.exists() and json.loads(info_file.read_text()).get('status')=='COMPLETE':return f'{subject} {run}: already complete'
    img=nib.load(p['bold']);n=img.shape[-1]
    meta=json.loads(p['meta'].read_text());op=m.operator(n,float(meta['StartTime']))
    dm=pd.read_csv(p['design'],sep='\t')
    nc=[c for c in dm if c.startswith(('confound_','drift_')) or c=='constant']
    Z=dm[nc].to_numpy(float);zpinv=linalg.pinv(Z)
    if not np.isfinite(Z).all() or np.linalg.matrix_rank(Z)!=Z.shape[1]:raise ValueError(f'{subject} {run}: nuisance design unusable')
    valid=nib.load(p['mask']).get_fdata()>0
    data=img.get_fdata(dtype=np.float32,caching='unchanged')
    # Plain NIfTI may remain memory mapped. Materialize sequentially once so
    # ROI indexing does not generate random page-fault I/O across a cold disk.
    if p['bold'].suffix=='.nii':
        data=np.array(data,dtype=np.float32,order='F',copy=True)
    signals={};qc=[]
    for r,mask in zip(table.itertuples(),masks):
        keep=mask&valid;vox=data[keep].T.astype(float)
        good=np.isfinite(vox).all(axis=0)&(np.std(vox,axis=0)>np.finfo(float).eps)
        vox=vox[:,good]
        row=dict(subject=subject,run=run,roi_id=r.roi_id,n_atlas_voxels=int(mask.sum()),
            n_brain_mask_voxels=int(keep.sum()),n_effective_voxels=int(vox.shape[1]),
            effective_coverage=float(vox.shape[1]/mask.sum()),valid=False)
        if vox.shape[1]:
            rawmean=vox.mean(axis=1);clean=vox-Z@(zpinv@vox);mean=clean.mean(axis=1)
            covariance=clean@clean.T
            eigenvalue,u=linalg.eigh(covariance,subset_by_index=[n-1,n-1])
            s=u[:,0]*np.sqrt(max(eigenvalue[0],0));corr=float(np.corrcoef(s,mean)[0,1])
            sd=float(s.std(ddof=1));mean_sd=float(mean.std(ddof=1))
            total=float(np.sum(clean*clean))
            row.update(raw_mean_sd=float(rawmean.std(ddof=1)),adjusted_mean_sd=mean_sd,
                pc1_sd=sd,pc1_mean_corr_abs=abs(corr),pc1_explained=float(eigenvalue[0]/total) if total>0 else None,
                sign_flip=-1 if corr<0 else 1)
            # Numerical degeneracy is a QC failure, never a ROI selection rule.
            if np.isfinite(corr) and abs(corr)>np.finfo(float).eps and sd>np.finfo(float).eps and mean_sd>np.finfo(float).eps:
                signals[r.roi_id]=s*(1 if corr>=0 else -1)/sd;row['valid']=True
        qc.append(row)
    del data
    tsdir=ROOT/'02_roi_qc/timeseries'/subject;tsdir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(tsdir/f'{run}.npz',**signals)
    events=pd.read_csv(p['events'],sep='\t')
    blocks=events.groupby('block').agg(onset=('onset','min'),load=('load','first'))
    conditions=['load2','load4','load7','rest'];boxes=[]
    for cond in conditions:
        if cond=='rest':onsets=blocks.onset.to_numpy()+m.CFG['rest_offset'];duration=m.CFG['rest_duration']
        else:onsets=blocks.loc[blocks.load==int(cond[4:]),'onset'].to_numpy();duration=m.CFG['block_duration']
        boxes.append(op.box(onsets,duration))
    main=np.column_stack([op.forward(b) for b in boxes])
    rows=[];model_qc=[]
    for seed,subset in edge_table.groupby('seed_roi',sort=False):
        if seed not in signals:
            model_qc.append(dict(seed=seed,status='INVALID_SEED'));continue
        neural=op.inverse(signals[seed]);fine=np.repeat(neural,op.hold)
        interactions=np.column_stack([op.forward(fine*(b-b.mean())) for b in boxes])
        X=np.column_stack([main,signals[seed],interactions,Z])
        columns=conditions+['seed']+[f'ppi_{c}' for c in conditions]+nc
        norms=np.linalg.norm(X,axis=0);sing=linalg.svdvals(X/norms)
        rank=int(np.sum(sing>sing[0]*max(X.shape)*np.finfo(float).eps))
        if rank!=X.shape[1]:raise ValueError(f'{subject} {run} {seed}: rank {rank}/{X.shape[1]}')
        pd.DataFrame(X,columns=columns).to_csv(dest/f'{run}_{seed}_design.tsv',sep='\t',index=False)
        np.savez_compressed(dest/f'{run}_{seed}_deconvolution.npz',neural=neural,reconstructed=op.A@neural,observation_times=op.obs)
        contrasts={}
        for cond in conditions:
            c=np.zeros(X.shape[1]);c[columns.index(f'ppi_{cond}')]=1;contrasts[f'PPI_{cond}']=c
        for name,(a,b) in m.CONTRASTS.items():
            c=np.zeros(X.shape[1]);c[columns.index(f'ppi_load{a}')]=1;c[columns.index(f'ppi_load{b}')]=-1;contrasts[name]=c
        for e in subset.itertuples():
            if e.target_roi not in signals:
                model_qc.append(dict(seed=seed,target=e.target_roi,status='INVALID_TARGET'));continue
            estimates,fit_info=m.fit_ar1(X,signals[e.target_roi],contrasts)
            fit_info.update(seed=seed,target=e.target_roi,edge_id=e.edge_id,status='VALID',rank=rank,n_columns=X.shape[1])
            if not np.isfinite([v['effect'] for v in estimates]).all():raise ValueError('Nonfinite model coefficient')
            model_qc.append(fit_info)
            rows.extend(dict(subject=subject,run=run,cell=CELLS[run],edge_id=e.edge_id,seed=seed,target=e.target_roi,**v) for v in estimates)
    pd.DataFrame(rows).to_csv(dest/f'{run}_effects.tsv',sep='\t',index=False)
    pd.DataFrame(qc).to_csv(dest/f'{run}_roi_qc.tsv',sep='\t',index=False)
    json_write(info_file,finite(dict(status='COMPLETE',subject=subject,run=run,n_scans=n,start_time=meta['StartTime'],
        n_edges_fit=len(rows)//7,n_expected_edges=104,signals=qc,models=model_qc,bold=str(p['bold']),
        seconds=time.time()-began,psychological_definition='whole block; no trial/stage regressors',lambda_rel=m.CFG['lambda_rel'])))
    return f'{subject} {run}: {len(rows)//7}/104 edges; {time.time()-began:.1f}s'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    jobs=[(s,r) for s in cohort() for r in CELLS]
    completed=sum((ROOT/'03_first_level'/s/f'{r}_info.json').exists() for s,r in jobs)
    json_write(ROOT/'EXECUTION_STATUS.json',dict(status='FIRST_LEVEL_RUNNING',n_expected_runs=220,workers=args.workers,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_runs=completed))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_one,s,r) for s,r in jobs]
        for i,f in enumerate(as_completed(futures),1):
            print(f'[{i}/220] {f.result()}',flush=True)
            json_write(ROOT/'EXECUTION_STATUS.json',dict(status='FIRST_LEVEL_RUNNING',n_expected_runs=220,
                workers=args.workers,completed_jobs=i,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print('FIRST LEVEL COMPLETE',flush=True)

if __name__=='__main__':main()
