"""104 two-sided endpoints and 208 exploratory Spearman associations."""
import datetime
import json
import numpy as np
import pandas as pd
from scipy import stats
from common import *

def describe(values,test=False):
    x=np.asarray(values,float);x=x[np.isfinite(x)];n=len(x)
    result=dict(n=n,mean=float(np.mean(x)) if n else np.nan,sd=np.nan,ci_low=np.nan,ci_high=np.nan)
    if test:result.update(t=np.nan,p=np.nan,dz=np.nan)
    if n>1:
        sd=x.std(ddof=1);se=sd/np.sqrt(n);margin=stats.t.ppf(.975,n-1)*se
        result.update(sd=sd,ci_low=x.mean()-margin,ci_high=x.mean()+margin)
        if test and sd>0:
            t=x.mean()/se;result.update(t=t,p=2*stats.t.sf(abs(t),n-1),dz=x.mean()/sd)
    return result

def bh_fixed(p):
    p=np.asarray(p,float);valid=np.isfinite(p)
    q=engine().fdr(np.where(valid,p,1.));q[~valid]=np.nan
    return q

def behavior_endpoints():
    rows=[]
    for s in cohort():
        for run,cell in CELLS.items():
            ev=pd.read_csv(paths(s,run)['events'],sep='\t')
            for load in LOADS:
                d=ev[ev.load==load];acc=pd.to_numeric(d.accuracy,errors='coerce').fillna(0)
                rt=pd.to_numeric(d.rt_ms,errors='coerce');correct=rt[(acc==1)&(rt>0)]
                rows.append(dict(subject=s,run=run,cell=cell,load=load,accuracy_all_trials=float(acc.mean()),
                    rt_correct_ms=float(correct.mean()),n_trials=len(d),n_correct_RT=len(correct)))
    d=pd.DataFrame(rows);d.to_csv(ROOT/'04_group/behavior_subject_task_load.tsv',sep='\t',index=False)
    endpoints=[]
    for s in cohort():
        for name in ['accuracy_all_trials','rt_correct_ms']:
            sd=d[d.subject==s].pivot(index='run',columns='load',values=name).reindex(index=list(CELLS),columns=LOADS)
            arr=sd.to_numpy(float);valid=np.isfinite(arr).all()
            means=arr.mean(axis=0) if valid else [np.nan]*3
            endpoints.append(dict(subject=s,behavior=name,G2=means[0],G4=means[1],G7=means[2],
                delta_L7_minus_L2=means[2]-means[0],complete_four_task=valid))
    b=pd.DataFrame(endpoints);b.to_csv(ROOT/'04_group/behavior_subject_endpoints.tsv',sep='\t',index=False)
    return b

def spearman_ci(x,y,rng,reps=5000):
    n=len(x)
    if n<3 or np.std(x)==0 or np.std(y)==0:return np.nan,np.nan,0
    idx=rng.integers(0,n,(reps,n))
    rx=stats.rankdata(x[idx],axis=1);ry=stats.rankdata(y[idx],axis=1)
    rx-=rx.mean(axis=1,keepdims=True);ry-=ry.mean(axis=1,keepdims=True)
    denominator=np.sqrt(np.sum(rx*rx,axis=1)*np.sum(ry*ry,axis=1))
    good=denominator>0;rho=np.sum(rx[good]*ry[good],axis=1)/denominator[good]
    return *np.quantile(rho,[.025,.975]),int(good.sum())

def main():
    out=ROOT/'04_group';out.mkdir(exist_ok=True)
    tasks=[];qc=[];models=[]
    for s in cohort():
        for run in CELLS:
            folder=ROOT/'03_first_level'/s
            tasks.append(pd.read_csv(folder/f'{run}_effects.tsv',sep='\t'))
            qc.append(pd.read_csv(folder/f'{run}_roi_qc.tsv',sep='\t'))
            info=json.loads((folder/f'{run}_info.json').read_text())
            models.extend(dict(subject=s,run=run,**m) for m in info['models'])
    effects=pd.concat(tasks,ignore_index=True)
    effects.to_csv(out/'subject_run_effects.tsv',sep='\t',index=False)
    pd.concat(qc,ignore_index=True).to_csv(ROOT/'02_roi_qc/signal_quality_all_runs.tsv',sep='\t',index=False)
    pd.DataFrame(models).to_csv(ROOT/'02_roi_qc/model_quality_all_runs.tsv',sep='\t',index=False)
    level=effects[effects.contrast.isin(['PPI_load2','PPI_load4','PPI_load7'])].copy()
    level['load']=level.contrast.str.extract('(2|4|7)$')[0].astype(int)
    condition_rows=[];delta_rows=[];profiles=[];primary=[];segments=[]
    for e in edges().itertuples():
        d=level[level.edge_id==e.edge_id]
        wide=d.pivot(index='subject',columns=['run','load'],values='effect').reindex(
            index=cohort(),columns=pd.MultiIndex.from_product([list(CELLS),LOADS]))
        array=wide.to_numpy(float).reshape(55,4,3)
        complete=np.isfinite(array).all(axis=(1,2));means=array.mean(axis=1);means[~complete]=np.nan
        for s,g,ok in zip(cohort(),means,complete):
            for load,value in zip(LOADS,g):
                condition_rows.append(dict(subject=s,edge_id=e.edge_id,seed=e.seed_roi,target=e.target_roi,load=load,
                    G=float(value),complete_four_task=bool(ok)))
            delta_rows.append(dict(subject=s,edge_id=e.edge_id,seed=e.seed_roi,target=e.target_roi,
                delta_L7_minus_L2=g[2]-g[0],complete_four_task=bool(ok)))
        avg=np.nanmean(means,axis=0)
        for i,load in enumerate(LOADS):
            profiles.append(dict(edge_id=e.edge_id,seed=e.seed_roi,target=e.target_roi,load=load,**describe(means[:,i])))
        primary.append(dict(edge_id=e.edge_id,seed=e.seed_roi,target=e.target_roi,edge_class=e.edge_class,
            **describe(means[:,2]-means[:,0],True),mean_L2=avg[0],mean_L4=avg[1],mean_L7=avg[2],
            descriptive_ascending=bool(avg[0]<avg[1]<avg[2]),family_n_tests=104))
        for label,a,b in [('L4_minus_L2',1,0),('L7_minus_L4',2,1)]:
            segments.append(dict(edge_id=e.edge_id,segment=label,**describe(means[:,a]-means[:,b]),inference='descriptive_CI_no_significance_test'))
    condition=pd.DataFrame(condition_rows);delta=pd.DataFrame(delta_rows);primary=pd.DataFrame(primary)
    condition.to_csv(out/'subject_condition_means.tsv',sep='\t',index=False)
    delta.to_csv(out/'subject_primary_deltas.tsv',sep='\t',index=False)
    primary['q_fdr']=bh_fixed(primary.p);primary['reject_fdr05']=primary.q_fdr<.05
    primary['result_class']=np.select([primary.reject_fdr05&(primary['mean']>0),
        primary.reject_fdr05&(primary['mean']<0),primary.descriptive_ascending],
        ['positive_FDR_significant','negative_FDR_significant','descriptive_ascending_only'],default='no_corrected_evidence')
    primary.to_csv(out/'gppi104_primary_tests.tsv',sep='\t',index=False)
    pd.DataFrame(profiles).to_csv(out/'gppi104_load_profiles.tsv',sep='\t',index=False)
    pd.DataFrame(segments).to_csv(out/'gppi104_segment_CIs.tsv',sep='\t',index=False)
    behavior=behavior_endpoints();assoc=[]
    for number,e in enumerate(edges().itertuples()):
        for j,name in enumerate(['accuracy_all_trials','rt_correct_ms']):
            d=delta[delta.edge_id==e.edge_id].merge(behavior[behavior.behavior==name],on='subject',suffixes=('_neural','_behavior'))
            # Explicit distinct columns avoid accidental reuse of the neural endpoint.
            x=d['delta_L7_minus_L2_neural'].to_numpy(float);y=d['delta_L7_minus_L2_behavior'].to_numpy(float)
            valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid]
            result=stats.spearmanr(x,y) if len(x)>=3 and np.std(x)>0 and np.std(y)>0 else (np.nan,np.nan)
            low,high,n_boot=spearman_ci(x,y,np.random.default_rng(20261010+2*number+j))
            assoc.append(dict(edge_id=e.edge_id,seed=e.seed_roi,target=e.target_roi,behavior=name,n=len(x),
                rho=result[0],p=result[1],ci_low=low,ci_high=high,n_bootstrap_valid=n_boot,
                ci_method='paired_subject_percentile_bootstrap_5000',family_n_tests=208))
    assoc=pd.DataFrame(assoc);assoc['q_fdr']=bh_fixed(assoc.p);assoc['reject_fdr05']=assoc.q_fdr<.05
    assoc.to_csv(out/'gppi208_behavior_associations.tsv',sep='\t',index=False)
    record=dict(status='STATISTICS_COMPLETE',n_subjects=55,n_runs=220,n_rois=18,n_edges=104,
        main_tests=104,main_effective_n=sorted(primary.n.unique().astype(int).tolist()),
        n_positive_FDR=int(((primary['mean']>0)&primary.reject_fdr05).sum()),
        n_negative_FDR=int(((primary['mean']<0)&primary.reject_fdr05).sum()),
        n_descriptive_ascending_only=int((primary.result_class=='descriptive_ascending_only').sum()),
        n_behavior_tests=208,n_behavior_FDR=int(assoc.reject_fdr05.sum()),
        behavior_effective_n=sorted(assoc.n.unique().astype(int).tolist()),
        min_primary_q=float(primary.q_fdr.min()),min_behavior_q=float(assoc.q_fdr.min()),
        n_run_edge_regressions=len(effects)//7,n_coefficient_rows=len(effects),
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    json_write(ROOT/'EXECUTION_STATUS.json',finite(record));json_write(out/'SUMMARY.json',finite(record))
    print(json.dumps(record,indent=2),flush=True)
    print(primary.sort_values('q_fdr').head(15).to_string(index=False),flush=True)

if __name__=='__main__':main()
