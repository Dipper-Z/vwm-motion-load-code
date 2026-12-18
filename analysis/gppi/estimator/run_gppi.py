"""Fit the GLM-and-literature-defined four-task gPPI extension on actual BOLD.

Latent knots are on the acquisition clock; observations use fMRIPrep StartTime.
Identical zero-order hold/HRF/sampling operators construct main and interaction
effects. AR(1) conditional whitening supplies ROI-level effects and standard errors.
"""
from pathlib import Path
import argparse
import json
import time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import linalg, stats
from nilearn.glm.first_level import spm_hrf

BASE=Path(__file__).resolve().parent
CFG=json.loads((BASE/'config.json').read_text())
BIDS=Path(CFG['bids_root']); GLM=Path(CFG['glm_root'])
OUT=BASE/'outputs'
CELLS={'run-1':'static_missing','run-2':'static_shape','run-3':'dynamic_missing','run-4':'dynamic_shape'}
CONTRASTS={'L7gtL2':(7,2),'L4gtL2':(4,2),'L7gtL4':(7,4)}

def cohort():
    t=pd.read_csv(CFG['cohort_tsv'],sep='\t')
    return sorted(t.loc[t.include.astype(str).str.lower().isin(['1','true']),'subject'])

@lru_cache(maxsize=1)
def rois():
    t=pd.read_csv(BASE/CFG['roi_table'],sep='\t')
    return t, [nib.load(p).get_fdata()>0 for p in t['mask']]

class Operator:
    def __init__(self,n,start):
        tr,dt=CFG['tr'],CFG['dt']; hold=round(tr/dt)
        self.hold=hold; self.t=np.arange(n*hold)*dt
        self.obs=start+np.arange(n)*tr
        self.h=spm_hrf(tr,oversampling=hold,time_length=32); self.h/=self.h.sum()
        response=np.convolve(np.ones(hold),self.h)
        lag=self.obs[:,None]-np.arange(n)[None,:]*tr
        self.A=np.interp(lag.ravel(),np.arange(len(response))*dt,response,left=0,right=0).reshape(n,n)
        gram=self.A.T@self.A
        scale=linalg.eigh(gram,subset_by_index=[n-1,n-1],eigvals_only=True)[0]
        self.inverse_factor=linalg.cho_factor(gram+CFG['lambda_rel']*scale*np.eye(n))

    def forward(self,fine):
        conv=np.convolve(fine,self.h)[:len(self.t)]
        return np.interp(self.obs,self.t,conv)

    def inverse(self,seed):
        return linalg.cho_solve(self.inverse_factor,self.A.T@seed)

    def box(self,onsets,duration):
        return np.logical_or.reduce([(self.t>=on)&(self.t<on+duration) for on in onsets]).astype(float)

@lru_cache(maxsize=8)
def operator(n,start): return Operator(n,start)

def svd_fit(X,y):
    norms=np.linalg.norm(X,axis=0)
    U,d,Vt=linalg.svd(X/norms,full_matrices=False)
    beta=(Vt.T@((U.T@y)/d))/norms
    return beta, y-X@beta, norms,d,Vt

def fit_ar1(X,y,contrasts):
    _,res,_,_,_=svd_fit(X,y)
    rho=(res[1:]@res[:-1])/(res[:-1]@res[:-1])
    Xw=X[1:]-rho*X[:-1]; yw=y[1:]-rho*y[:-1]
    beta,res,norms,d,Vt=svd_fit(Xw,yw)
    dof=len(yw)-Xw.shape[1]; sigma2=res@res/dof
    estimates=[]
    for name,c in contrasts.items():
        se=np.sqrt(sigma2*np.sum(((Vt@(c/norms))/d)**2))
        estimates.append({'contrast':name,'effect':float(c@beta),'se':float(se)})
    return estimates,{'rho':float(rho),'dof':dof,'scaled_condition':float(d[0]/d[-1]),
                      'whitened_residual_lag1':float(np.corrcoef(res[1:],res[:-1])[0,1])}

def run_one(sub,run):
    began=time.time(); table,roi_masks=rois()
    func=BIDS/'derivatives/fmriprep'/sub/'func'
    prefix=f'{sub}_task-vwm_{run}_space-MNI152NLin2009cAsym_res-2'
    gz=func/f'{prefix}_desc-preproc_bold.nii.gz'; plain=func/f'{prefix}_desc-preproc_bold.nii'
    bold=plain if plain.exists() else gz
    img=nib.load(bold); mask=nib.load(func/f'{prefix}_desc-brain_mask.nii.gz')
    # One necessary input check: ROI and BOLD must address the same MNI voxel grid.
    roi_ref=nib.load(table['mask'].iloc[0])
    if img.shape[:3]!=roi_ref.shape or not np.allclose(img.affine,roi_ref.affine):
        raise ValueError(f'{sub} {run}: ROI and BOLD grids differ')
    n=img.shape[-1]
    meta=json.loads((func/f'{prefix}_desc-preproc_bold.json').read_text())
    op=operator(n,float(meta['StartTime']))
    dm=pd.read_csv(GLM/'firstlevel'/sub/run/'design.tsv',sep='\t')
    nc=[c for c in dm if c.startswith(('confound_','drift_')) or c=='constant']
    Z=dm[nc].to_numpy(float); Zpinv=linalg.pinv(Z)
    valid=mask.get_fdata()>0
    # Compressed files are read once; uncompressed copies use a memory map.
    data=img.get_fdata(dtype=np.float32,caching='unchanged')
    signals={}; signal_info={}
    for r,rm in zip(table.itertuples(),roi_masks):
        keep=rm&valid
        vox=data[keep].T.astype(float)
        clean=vox-Z@(Zpinv@vox)
        U,d,_=linalg.svd(clean,full_matrices=False)
        s=U[:,0]*d[0]
        corr=np.corrcoef(s,clean.mean(axis=1))[0,1]
        s*=1 if corr>=0 else -1
        s/=s.std(ddof=1)
        info={'pca_explained':float(d[0]**2/(d@d)),'pca_mean_corr':float(abs(corr))}
        signals[r.roi_id]=s
        signal_info[r.roi_id]={'n_voxels':int(keep.sum()),**info}
    del data
    tsdir=OUT/'timeseries'/sub; tsdir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(tsdir/f'{run}.npz',**signals)
    trials=pd.read_csv(BIDS/sub/'func'/f'{sub}_task-vwm_{run}_events.tsv',sep='\t')
    blocks=trials.groupby('block').agg(onset=('onset','min'),load=('load','first'))
    conditions=['load2','load4','load7','rest']; boxes=[]
    for cond in conditions:
        if cond=='rest': onsets=blocks.onset.to_numpy()+CFG['rest_offset']; duration=CFG['rest_duration']
        else: onsets=blocks.loc[blocks.load==int(cond[4:]),'onset'].to_numpy(); duration=CFG['block_duration']
        boxes.append(op.box(onsets,duration))
    main=np.column_stack([op.forward(b) for b in boxes])
    fitdir=OUT/'firstlevel'/sub; fitdir.mkdir(parents=True,exist_ok=True)
    rows=[]; model_info={}
    seeds=table.loc[table.kind=='seed','roi_id']; targets=table.loc[table.kind=='target','roi_id']
    for seed in seeds:
        neural=op.inverse(signals[seed]); fine=np.repeat(neural,op.hold)
        interactions=np.column_stack([op.forward(fine*(b-b.mean())) for b in boxes])
        X=np.column_stack([main,signals[seed],interactions,Z])
        columns=conditions+['seed']+[f'ppi_{c}' for c in conditions]+nc
        contrasts={}
        for cond in conditions:
            c=np.zeros(X.shape[1]); c[columns.index(f'ppi_{cond}')]=1
            contrasts[f'PPI_{cond}']=c
        for name,(a,b) in CONTRASTS.items():
            c=np.zeros(X.shape[1]); c[columns.index(f'ppi_load{a}')]=1; c[columns.index(f'ppi_load{b}')]=-1
            contrasts[name]=c
        pd.DataFrame(X,columns=columns).to_csv(fitdir/f'{run}_{seed}_design.tsv',sep='\t',index=False)
        np.savez_compressed(fitdir/f'{run}_{seed}_deconvolution.npz',neural=neural,
                            reconstructed=op.A@neural,observation_times=op.obs)
        model_info[seed]={}
        for target in targets:
            estimates,info=fit_ar1(X,signals[target],contrasts)
            model_info[seed][target]=info
            rows += [dict(subject=sub,run=run,cell=CELLS[run],seed=seed,target=target,**e) for e in estimates]
    pd.DataFrame(rows).to_csv(fitdir/f'{run}_effects.tsv',sep='\t',index=False)
    elapsed=time.time()-began
    (fitdir/f'{run}_info.json').write_text(json.dumps({'subject':sub,'run':run,'bold':str(bold),
        'n_scans':n,'start_time':meta['StartTime'],'lambda_rel':CFG['lambda_rel'],
        'signals':signal_info,'models':model_info,'seconds':elapsed},indent=2))
    return f'{sub} {run}: {len(rows)} contrast estimates; {elapsed:.1f}s'

def summary(x):
    x=np.asarray(x); n=len(x); sd=x.std(ddof=1); se=sd/np.sqrt(n); t=x.mean()/se
    margin=stats.t.ppf(.975,n-1)*se
    return dict(n=n,mean=float(x.mean()),sd=float(sd),t=float(t),p=float(2*stats.t.sf(abs(t),n-1)),
                ci_low=float(x.mean()-margin),ci_high=float(x.mean()+margin),dz=float(x.mean()/sd))

def fdr(p):
    p=np.asarray(p); order=np.argsort(p)
    adjusted=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    q=np.empty_like(p); q[order]=np.minimum(adjusted,1); return q

def group():
    tables=[pd.read_csv(OUT/'firstlevel'/s/f'{r}_effects.tsv',sep='\t') for s in cohort() for r in CELLS]
    effects=pd.concat(tables,ignore_index=True)
    out=OUT/'group'; out.mkdir(exist_ok=True)
    effects.to_csv(out/'subject_run_effects.tsv',sep='\t',index=False)
    levels=[]
    for keys,d in effects[effects.contrast.str.startswith('PPI_')].groupby(['cell','seed','target','contrast'],sort=True):
        desc=summary(d.effect)
        desc.pop('t'); desc.pop('p'); desc.pop('dz')
        levels.append(dict(zip(['cell','seed','target','contrast'],keys),**desc))
    pd.DataFrame(levels).to_csv(out/'condition_coefficients_descriptive.tsv',sep='\t',index=False)
    differences=effects[effects.contrast.isin(CONTRASTS)]
    within=[]
    for keys,d in differences.groupby(['cell','seed','target','contrast'],sort=True):
        within.append(dict(zip(['cell','seed','target','contrast'],keys),**summary(d.effect)))
    within=pd.DataFrame(within)
    within['family']=within.cell; within['family_n_tests']=72
    within['q_fdr']=within.groupby('family')['p'].transform(lambda p: fdr(p))
    within['reject_fdr05']=within.q_fdr<.05
    within.to_csv(out/'within_task_load_contrasts.tsv',sep='\t',index=False)
    direct=[]
    for keys,d in differences.groupby(['seed','target','contrast'],sort=True):
        wide=d.pivot(index='subject',columns='run',values='effect')
        values={
            'Motion_in_missing':wide['run-3']-wide['run-1'],
            'Motion_in_shape':wide['run-4']-wide['run-2'],
            'Task_in_static':wide['run-2']-wide['run-1'],
            'Task_in_dynamic':wide['run-4']-wide['run-3'],
            'Motion_dynamic_minus_static':(wide['run-3']+wide['run-4']-wide['run-1']-wide['run-2'])/2,
            'Task_shape_minus_missing':(wide['run-2']+wide['run-4']-wide['run-1']-wide['run-3'])/2,
            'Motion_by_Task':(wide['run-4']-wide['run-3'])-(wide['run-2']-wide['run-1'])}
        for name,x in values.items():
            direct.append(dict(zip(['seed','target','contrast'],keys),comparison=name,**summary(x)))
    direct=pd.DataFrame(direct)
    direct['family']=direct.comparison; direct['family_n_tests']=72
    direct['q_fdr']=direct.groupby('family')['p'].transform(lambda p: fdr(p))
    direct['reject_fdr05']=direct.q_fdr<.05
    direct.to_csv(out/'direct_cross_task_load_contrasts.tsv',sep='\t',index=False)
    counts={'n_subjects':int(effects.subject.nunique()),'n_runs':len(tables),
            'n_roi_regressions':len(tables)*24,'n_subject_coefficients_and_contrasts':len(effects),
            'within_task_tests':len(within),
            'within_task_fdr05':within.groupby('cell').reject_fdr05.sum().astype(int).to_dict(),
            'direct_cross_task_tests':len(direct),
            'direct_cross_task_fdr05':direct.groupby('comparison').reject_fdr05.sum().astype(int).to_dict(),
            'family_size':72,'roi_signal':CFG['roi_signal'],'analysis_status':CFG['selection_status']}
    (out/'completion.json').write_text(json.dumps(counts,indent=2))
    print(json.dumps(counts,indent=2),flush=True)
    print('Within-task leading results:\n'+within.sort_values('q_fdr').head(16).to_string(index=False),flush=True)
    print('Direct comparison leading results:\n'+direct.sort_values('q_fdr').head(16).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['fit','group','all'])
    ap.add_argument('--workers',type=int,default=CFG['workers']); a=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.stage in ['fit','all']:
        jobs=[(s,r) for s in cohort() for r in CELLS]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures={pool.submit(run_one,s,r):(s,r) for s,r in jobs}
            for i,f in enumerate(as_completed(futures),1):
                print(f'[{i}/{len(jobs)}] {f.result()}',flush=True)
    if a.stage in ['group','all']: group()

if __name__=='__main__': main()
