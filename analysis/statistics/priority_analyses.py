#!/usr/bin/env python
"""Priority analyses for the 2026-11-13 revision.

1) Brain-behavior association: motion-induced target-selectivity change vs
   motion-related behavioral load cost, with permutation/bootstrap/reliability.
2) Load-response shape: linear and quadratic contrasts across loads 2/4/7.
3) Detection-task robustness: load x motion x detection interaction on the
   target-selectivity difference (equivalent to the 4-way test with target).
4) Confounds: framewise displacement, local PSC change, scan order, influence.

All inputs are precomputed subject-level estimates; no first-level model is refitted.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
import scipy.io as sio
import statsmodels.api as sm
from scipy import stats
from statsmodels.robust.norms import HuberT

warnings.filterwarnings('ignore')

ROOT = Path('/media/dipper/12Tb/article/glm')
OUT = ROOT / 'revision_20261113/analysis'
TAB = OUT / 'tables'
TARGET = ROOT / 'manuscript_20261010/analysis/brain_behavior_target_diff_20261022/data/target_diff_subject_values_L7gtL2.tsv'
BEH_RAW = ROOT / 'VWM_block_gPPI_literature_screen_20261010/04_group/behavior_subject_task_load.tsv'
SDT = ROOT / 'manuscript_20261010/analysis/brain_behavior_target_diff_20261022/data/subject_task_load_endpoints.tsv'
PROFILES = ROOT / 'manuscript_20261010/analysis/three_load_target_alignment_20261027/tables/subject_gPPI_target_profiles.tsv'
RUN_EFF = ROOT / 'manuscript_20261010/analysis/brain_behavior_target_diff_20261022/data/core16_subject_run_effects_three_steps.tsv'
PSC = ROOT / 'manuscript_20261010/analysis/core8_roi_glm_analysis_20261028/tables/subject_8roi_psc_runwise.tsv'
ORDER = ROOT / 'roi_pattern_mvpa_20261010/contract/acquisition_order.tsv'
SPM_DIR = ROOT / 'target_spm_glm/derivatives/firstlevel'
SUBJECTS = ROOT / 'roi_reselection_20261008/spm_fwe/subjects.tsv'
RNG = np.random.default_rng(20261113)


def bh(p):
    p = np.asarray(p, float); order = np.argsort(p); q = np.empty_like(p); m = len(p)
    q[order] = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def perm_p(x, y, n=10000):
    x = np.asarray(x, float); y = np.asarray(y, float)
    r0 = stats.pearsonr(x, y)[0]
    cnt = sum(abs(stats.pearsonr(RNG.permutation(x), y)[0]) >= abs(r0) for _ in range(n))
    return (cnt + 1) / (n + 1)


def boot_ci(x, y, n=10000):
    x = np.asarray(x, float); y = np.asarray(y, float); out = []
    for _ in range(n):
        idx = RNG.integers(0, len(x), len(x))
        out.append(stats.pearsonr(x[idx], y[idx])[0])
    return np.percentile(out, [2.5, 97.5])


def partial_r(x, y, cov):
    X = sm.add_constant(np.asarray(cov, float).reshape(-1, 1))
    rx = sm.OLS(np.asarray(x, float), X).fit().resid
    ry = sm.OLS(np.asarray(y, float), X).fit().resid
    return stats.pearsonr(rx, ry)


def sb(r):
    return 2 * r / (1 + r) if r > -1 else np.nan


def subject_table():
    T = pd.read_csv(TARGET, sep='\t')
    N = T.groupby(['subject', 'motion']).target_diff.mean().unstack()
    out = pd.DataFrame(index=N.index)
    out['N_selectivity'] = N.dynamic - N.static

    B = pd.read_csv(BEH_RAW, sep='\t')
    B['motion'] = np.where(B.cell.str.startswith('dynamic'), 'dynamic', 'static')
    acc = B.pivot_table(index=['subject', 'cell', 'load'], values='accuracy_all_trials').reset_index()
    acc['motion'] = np.where(acc.cell.str.startswith('dynamic'), 'dynamic', 'static')
    acc = acc.groupby(['subject', 'motion', 'load']).accuracy_all_trials.mean().unstack('load')
    acc['cost'] = acc[7] - acc[2]
    a = acc.cost.unstack('motion')
    out['B_acc'] = a.dynamic - a.static
    out['B_acc_mean'] = acc.cost.groupby('subject').mean()

    d = pd.read_csv(SDT, sep='\t')
    d['motion'] = np.where(d.cell.str.startswith('dynamic'), 'dynamic', 'static')
    dp = d.groupby(['subject', 'motion', 'load']).dprime.mean().unstack('load')
    dp['cost'] = dp[7] - dp[2]
    a = dp.cost.unstack('motion')
    out['B_dprime'] = a.dynamic - a.static
    out['B_dprime_mean'] = dp.cost.groupby('subject').mean()

    rt = B.pivot_table(index=['subject', 'cell', 'load'], values='rt_correct_ms').reset_index()
    rt['motion'] = np.where(rt.cell.str.startswith('dynamic'), 'dynamic', 'static')
    rt = rt.groupby(['subject', 'motion', 'load']).rt_correct_ms.mean().unstack('load')
    rt['cost'] = rt[7] - rt[2]
    a = rt.cost.unstack('motion')
    out['B_rt'] = a.dynamic - a.static
    out['B_rt_mean'] = rt.cost.groupby('subject').mean()
    return out, T, B


def psc_target(out):
    p = pd.read_csv(PSC, sep='\t')
    p['roi'] = p.roi_id.str[2:]
    p = p[p.roi.isin(['V5-MTplus', 'lsOccG'])]
    q = p.groupby(['subject', 'motion', 'load', 'roi']).task_minus_rest_PSC.mean().unstack(['roi', 'load'])
    for m in ['static', 'dynamic']:
        qm = q.xs(m, level='motion')
        out[f'PSC_diff_{m}'] = (qm[('V5-MTplus', 7)] - qm[('V5-MTplus', 2)]) - \
                               (qm[('lsOccG', 7)] - qm[('lsOccG', 2)])
    out['PSC_diff_change'] = out.PSC_diff_dynamic - out.PSC_diff_static
    return out


def fd_table(subs):
    rows = []
    for sub in subs:
        p = SPM_DIR / sub / 'SPM.mat'
        if not p.exists():
            continue
        xX = sio.loadmat(p, struct_as_record=False, squeeze_me=True)['SPM'].xX
        names = [str(x) for x in xX.name]
        X = np.asarray(xX.X, float)
        for k in range(1, 5):
            cols = []
            for j in range(1, 7):
                hit = [i for i, n in enumerate(names) if n == f'Sn({k}) R{j}']
                if hit:
                    cols.append(hit[0])
            if len(cols) < 6:
                continue
            R = X[:, cols[:6]]
            fd = np.abs(np.diff(R[:, :3], axis=0)).sum(1) + 50. * np.abs(np.diff(R[:, 3:6], axis=0)).sum(1)
            rows.append(dict(subject=sub, run=f'run-{k}', mean_fd=float(fd.mean()),
                             max_fd=float(fd.max()), n_volumes=len(R) + 1))
    F = pd.DataFrame(rows)
    F.to_csv(TAB / 'fd_by_run.tsv', sep='\t', index=False)
    return F


def add_fd(out, subs):
    F = fd_table(subs)
    if F.empty:
        return out
    P = F.pivot_table(index='subject', columns='run', values='mean_fd')
    out['FD_static'] = P[['run-1', 'run-2']].mean(1)
    out['FD_dynamic'] = P[['run-3', 'run-4']].mean(1)
    out['FD_diff'] = out.FD_dynamic - out.FD_static
    return out


def order_confound(out):
    O = pd.read_csv(ORDER, sep='\t')
    P = O.pivot_table(index='subject', columns='run', values='physical_order')
    out['order_static'] = P[['run-1', 'run-2']].mean(1)
    out['order_dynamic'] = P[['run-3', 'run-4']].mean(1)
    out['order_diff'] = out.order_dynamic - out.order_static
    return out


def brain_behavior(out):
    rows = []
    for y in ['B_acc', 'B_dprime', 'B_rt']:
        x = out.N_selectivity.values; yy = out[y].values
        ok = np.isfinite(x) & np.isfinite(yy); x, yy = x[ok], yy[ok]
        r, p = stats.pearsonr(x, yy); rho, sp = stats.spearmanr(x, yy)
        ci = boot_ci(x, yy); pp = perm_p(x, yy)
        rlm = sm.RLM(yy, sm.add_constant(x), M=HuberT()).fit()
        rows.append(dict(outcome=y, n=len(x), pearson_r=r, pearson_p=p,
                         pearson_ci_low=ci[0], pearson_ci_high=ci[1], permutation_p=pp,
                         spearman_rho=rho, spearman_p=sp, robust_slope=float(rlm.params[1]),
                         robust_slope_p=float(rlm.pvalues[1])))
    R = pd.DataFrame(rows)
    R.to_csv(TAB / 'brain_behavior_associations.tsv', sep='\t', index=False)
    return R


def reliability(T):
    rows = []
    for side in ['L', 'R']:
        sub = T[T.seed.str.startswith(side)]
        g = sub.groupby(['subject', 'motion']).target_diff.mean().unstack()
        globals()[f'N{side}'] = g.dynamic - g.static
    r = stats.pearsonr(NL, NR)[0]
    rows.append(dict(index='N_selectivity', split='left vs right seeds', r=r, spearman_brown=sb(r),
                     p=stats.pearsonr(NL, NR)[1]))
    E = pd.read_csv(RUN_EFF, sep='\t'); E = E[E.contrast == 'L7gtL2'].copy()
    E['motion'] = np.where(E.cell.str.startswith('dynamic'), 'dynamic', 'static')
    v = E[E.target.str.contains('V5')].groupby(['subject', 'motion', 'run']).effect.mean()
    l = E[~E.target.str.contains('V5')].groupby(['subject', 'motion', 'run']).effect.mean()
    W = (v - l).unstack(['motion', 'run'])
    a = W[('dynamic', 'run-3')] - W[('static', 'run-1')]
    b = W[('dynamic', 'run-4')] - W[('static', 'run-2')]
    r = stats.pearsonr(a, b)[0]
    rows.append(dict(index='N_selectivity', split='run pair 3-1 vs 4-2', r=r, spearman_brown=sb(r),
                     p=stats.pearsonr(a, b)[1]))
    B = pd.read_csv(BEH_RAW, sep='\t')
    B['motion'] = np.where(B.cell.str.startswith('dynamic'), 'dynamic', 'static')
    B['det'] = np.where(B.cell.str.endswith('missing'), 'missing', 'shape')
    A = B.groupby(['subject', 'motion', 'det', 'load']).accuracy_all_trials.mean().unstack('load')
    A['cost'] = A[7] - A[2]
    C = A.cost.unstack(['motion', 'det'])
    bm = C[('dynamic', 'missing')] - C[('static', 'missing')]
    bs = C[('dynamic', 'shape')] - C[('static', 'shape')]
    r = stats.pearsonr(bm, bs)[0]
    rows.append(dict(index='B_acc', split='missing vs shape', r=r, spearman_brown=sb(r),
                     p=stats.pearsonr(bm, bs)[1]))
    P = B.pivot_table(index=['subject', 'run'], columns='load', values='accuracy_all_trials')
    P['cost'] = P[7] - P[2]; C = P.cost.unstack('run')
    a = C['run-3'] - C['run-1']; b = C['run-4'] - C['run-2']
    r = stats.pearsonr(a, b)[0]
    rows.append(dict(index='B_acc', split='run pair 3-1 vs 4-2', r=r, spearman_brown=sb(r),
                     p=stats.pearsonr(a, b)[1]))
    R = pd.DataFrame(rows)
    R.to_csv(TAB / 'reliability.tsv', sep='\t', index=False)
    return R


def load_shape():
    P = pd.read_csv(PROFILES, sep='\t')
    P['outcome'] = P.target_type.map({'V5/MT+': 'V5', 'lsOccG': 'lsOccG'})
    wide = P.groupby(['subject', 'motion', 'outcome', 'load']).effect.mean().unstack('load').reset_index()
    d = P.pivot_table(index=['subject', 'motion', 'load'], columns='target_type', values='effect')
    d['diff'] = d['V5/MT+'] - d['lsOccG']
    d = d['diff'].unstack('load').reset_index(); d['outcome'] = 'diff'
    allw = pd.concat([wide, d], ignore_index=True)
    rows = []
    for (outcome, motion), g in allw.groupby(['outcome', 'motion']):
        g = g.set_index('subject')
        lin = g[7] - g[2]; quad = g[2] - 2 * g[4] + g[7]
        for name, v in [('linear', lin), ('quadratic', quad)]:
            t, p = stats.ttest_1samp(v, 0)
            rows.append(dict(outcome=outcome, motion=motion, trend=name, n=len(v),
                             mean=float(v.mean()), t=float(t), p=float(p),
                             dz=float(v.mean() / v.std(ddof=1))))
    R = pd.DataFrame(rows); R['q'] = bh(R.p.values)
    mrows = []
    for outcome in ['V5', 'lsOccG', 'diff']:
        w = allw[allw.outcome.eq(outcome)].pivot_table(index='subject', columns='motion', values=[2, 4, 7])
        for name in ['linear', 'quadratic']:
            if name == 'linear':
                a = w[(7, 'dynamic')] - w[(2, 'dynamic')]
                b = w[(7, 'static')] - w[(2, 'static')]
            else:
                a = w[(2, 'dynamic')] - 2 * w[(4, 'dynamic')] + w[(7, 'dynamic')]
                b = w[(2, 'static')] - 2 * w[(4, 'static')] + w[(7, 'static')]
            t, p = stats.ttest_rel(a, b)
            mrows.append(dict(outcome=outcome, contrast=name, mean_diff=float((a - b).mean()),
                              t=float(t), p=float(p), dz=float((a - b).mean() / (a - b).std(ddof=1))))
    M = pd.DataFrame(mrows); M['q'] = bh(M.p.values)
    R.to_csv(TAB / 'load_shape_tests.tsv', sep='\t', index=False)
    M.to_csv(TAB / 'load_shape_motion_differences.tsv', sep='\t', index=False)
    return R, M


def three_way_rm_abc(Y):
    """Highest-order interaction for a balanced S x A x B x C within design."""
    S, A, B, C = Y.shape
    cm = Y.mean(0)
    sm = Y.mean((1, 2, 3))
    grand = Y.mean()
    mi = cm.mean((1, 2)); mj = cm.mean((0, 2)); mk = cm.mean((0, 1))
    mij = cm.mean(2); mik = cm.mean(1); mjk = cm.mean(0)
    ss_abc = 0.
    for i in range(A):
        for j in range(B):
            for k in range(C):
                r = cm[i, j, k] - mij[i, j] - mik[i, k] - mjk[j, k] + mi[i] + mj[j] + mk[k] - grand
                ss_abc += r ** 2
    ss_abc *= S
    ss_err = 0.
    for s in range(S):
        for i in range(A):
            for j in range(B):
                for k in range(C):
                    r = Y[s, i, j, k] - cm[i, j, k] - sm[s] + grand
                    ss_err += r ** 2
    df1 = (A - 1) * (B - 1) * (C - 1)
    df2 = (S - 1) * df1
    F = (ss_abc / df1) / (ss_err / df2)
    p = stats.f.sf(F, df1, df2)
    return F, p, df1, df2, ss_abc, ss_err


def detection():
    E = pd.read_csv(RUN_EFF, sep='\t').copy()
    E['motion'] = np.where(E.cell.str.startswith('dynamic'), 'dynamic', 'static')
    E['detection'] = np.where(E.cell.str.endswith('missing'), 'missing', 'shape')
    # reconstruct load-2/4/7 condition means from the two non-redundant contrasts
    idx = ['subject', 'run', 'motion', 'detection', 'edge_id', 'target']
    W = E.pivot_table(index=idx, columns='contrast', values='effect').reset_index()
    W['load2'] = 0.
    W['load4'] = W['L4gtL2']
    W['load7'] = W['L4gtL2'] + W['L7gtL4']
    cell = W.groupby(['subject', 'motion', 'detection', 'target'])[['load2', 'load4', 'load7']].mean()
    cell = cell.stack().rename('effect').reset_index()
    # target difference at each load
    v = cell[cell.target.str.contains('V5')].groupby(['subject', 'motion', 'detection', 'contrast']).effect.mean()
    l = cell[~cell.target.str.contains('V5')].groupby(['subject', 'motion', 'detection', 'contrast']).effect.mean()
    td = (v - l).rename('diff').reset_index().rename(columns={'contrast': 'load'})
    td['load'] = td.load.str.replace('load', '').astype(int)
    Y = td.pivot_table(index='subject', columns=['load', 'motion', 'detection'], values='diff')
    loads = [2, 4, 7]; motions = ['static', 'dynamic']; dets = ['missing', 'shape']
    arr = np.stack([np.stack([np.stack([Y[(ld, m, d)].values for d in dets], axis=-1) for m in motions], axis=-1) for ld in loads], axis=1)
    F, p, df1, df2, _, _ = three_way_rm_abc(arr)
    rows = [dict(effect='load x motion x detection', F=float(F), df1=df1, df2=df2, p=float(p))]
    for det in dets:
        sub = td[td.detection.eq(det)]
        a = pg.rm_anova(data=sub, dv='diff', within=['load', 'motion'], subject='subject',
                        detailed=True, correction=True)
        hit = a[a.Source.str.contains('load \\* motion', regex=True)]
        rows.append(dict(effect=f'{det}: load x motion', F=float(hit.F.iloc[0]),
                         df1=float(hit.ddof1.iloc[0]), df2=float(hit.ddof2.iloc[0]),
                         p=float(hit.p_unc.iloc[0])))
    R = pd.DataFrame(rows)
    R.to_csv(TAB / 'detection_tests.tsv', sep='\t', index=False)
    return R


def confounds(out):
    rows = []
    for y in ['B_acc', 'B_dprime', 'B_rt']:
        r, p = stats.pearsonr(out.N_selectivity, out[y])
        rows.append(dict(test=f'N vs {y}', covariate='none', estimate=r, p=p, n=len(out)))
        for cov in ['FD_diff', 'PSC_diff_change', 'order_diff']:
            if cov in out:
                pr, pp = partial_r(out.N_selectivity, out[y], out[cov])
                rows.append(dict(test=f'N vs {y}', covariate=cov, estimate=pr, p=pp, n=len(out)))
    for cov in ['FD_diff', 'PSC_diff_change', 'order_diff']:
        if cov in out:
            m = sm.OLS(out.N_selectivity, sm.add_constant(out[cov])).fit()
            rows.append(dict(test='N intercept', covariate=cov, estimate=float(m.params.iloc[0]),
                             p=float(m.pvalues.iloc[0]), n=int(m.nobs)))
    loo = []
    for s in out.index:
        d = out.drop(s)
        loo.append(stats.pearsonr(d.N_selectivity, d.B_acc)[0])
    rows.append(dict(test='N vs B_acc', covariate='leave-one-subject-out range',
                     estimate=f'{min(loo):.3f} to {max(loo):.3f}', p=np.nan, n=len(out)))
    R = pd.DataFrame(rows)
    R.to_csv(TAB / 'confound_checks.tsv', sep='\t', index=False)
    return R


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    subs = pd.read_csv(SUBJECTS, sep='\t').subject.tolist()
    out, T, _ = subject_table()
    out = psc_target(out)
    out = order_confound(out)
    out = add_fd(out, subs)
    out.to_csv(TAB / 'subject_indices.tsv', sep='\t')
    A = brain_behavior(out)
    R = reliability(T)
    L, M = load_shape()
    D = detection()
    C = confounds(out)
    summary = dict(n_subjects=int(len(out)),
                   N_mean=float(out.N_selectivity.mean()), N_sd=float(out.N_selectivity.std(ddof=1)),
                   associations=A.to_dict(orient='records'), reliability=R.to_dict(orient='records'),
                   load_shape=L.to_dict(orient='records'), load_motion=M.to_dict(orient='records'),
                   detection=D.to_dict(orient='records'), confounds=C.to_dict(orient='records'))
    (OUT / 'numbers.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(A.to_string(index=False)); print(R.to_string(index=False))
    print(L.to_string(index=False)); print(M.to_string(index=False))
    print(D.to_string(index=False)); print(C.to_string(index=False))
    print('done')


if __name__ == '__main__':
    main()
