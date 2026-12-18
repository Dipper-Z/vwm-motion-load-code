#!/usr/bin/env python
"""Static/dynamic 16-edge gPPI simple effects and the dynamic-static difference.

Inputs are the precomputed subject x run x edge gPPI estimates.  No gPPI model is refitted.
Seven-two is the primary step; 4-2 and 7-4 are supplement-only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path('/media/dipper/12Tb/article/glm')
OUT = ROOT / 'revision_20261112/analysis/gppi_static_dynamic_20261112'
SRC = ROOT / 'manuscript_20261010/analysis/brain_behavior_target_diff_20261022/data/core16_subject_run_effects_three_steps.tsv'
CORE = ROOT / 'manuscript_20261010/tables/gppi16_core_network_primary.tsv'
SEEDS = ['L_A7c', 'R_A7c', 'L_A7ip', 'R_A7ip']
TARGETS = ['L_lsOccG', 'R_lsOccG', 'L_V5-MTplus', 'R_V5-MTplus']
TCLASS = {'L_lsOccG': 'lsOccG', 'R_lsOccG': 'lsOccG',
          'L_V5-MTplus': 'V5-MTplus', 'R_V5-MTplus': 'V5-MTplus'}


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    m = len(p)
    q[order] = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def summarize(v):
    v = np.asarray(v, float)
    n = len(v)
    m, sd = v.mean(), v.std(ddof=1)
    se = sd / np.sqrt(n)
    t, p = stats.ttest_1samp(v, 0)
    return dict(n=n, mean=m, sd=sd, se=se, t=t, p=p, dz=m / sd,
                ci_low=m - stats.t.ppf(.975, n - 1) * se,
                ci_high=m + stats.t.ppf(.975, n - 1) * se)


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    m, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    t, p = stats.ttest_rel(a, b)
    return dict(n=n, mean=m, sd=sd, se=se, t=t, p=p, dz=m / sd,
                ci_low=m - stats.t.ppf(.975, n - 1) * se,
                ci_high=m + stats.t.ppf(.975, n - 1) * se)


def main():
    E = pd.read_csv(SRC, sep='\t')
    core = pd.read_csv(CORE, sep='\t')
    edges = [f'{s}__to__{t}' for s in SEEDS for t in TARGETS]
    assert set(edges) == set(core.edge_id), 'edge order mismatch'
    E = E[E.edge_id.isin(edges)].copy()
    E['motion'] = np.where(E.cell.str.startswith('dynamic'), 'dynamic', 'static')
    assert E.subject.nunique() == 55
    wide = (E.groupby(['subject', 'edge_id', 'contrast', 'motion']).effect.mean()
              .unstack(['contrast', 'motion']))
    wide_by_edge = {e: wide.xs(e, level='edge_id') for e in edges}

    rows = []
    for step in ['L7gtL2', 'L4gtL2', 'L7gtL4']:
        for e in edges:
            sub = wide_by_edge[e][step]
            for motion in ['static', 'dynamic']:
                r = summarize(sub[motion])
                rows.append(dict(step=step, edge_id=e,
                                 seed=e.split('__to__')[0], target=e.split('__to__')[1],
                                 motion=motion, **r))
            rows.append(dict(step=step, edge_id=e,
                             seed=e.split('__to__')[0], target=e.split('__to__')[1],
                             motion='dynamic_minus_static', **paired(sub['dynamic'], sub['static'])))
    R = pd.DataFrame(rows)

    # 7-2 main family: the two condition matrices are one 32-test family.
    for step, fam in [('L7gtL2', 'q32'), ('L4gtL2', 'q16'), ('L7gtL4', 'q16')]:
        if step == 'L7gtL2':
            m = R.step.eq(step) & R.motion.isin(['static', 'dynamic'])
            R.loc[m, 'q'] = bh(R.loc[m, 'p'].values)
            R.loc[R.step.eq(step) & R.motion.eq('dynamic_minus_static'), 'q'] = bh(
                R.loc[R.step.eq(step) & R.motion.eq('dynamic_minus_static'), 'p'].values)
        else:
            for motion in ['static', 'dynamic']:
                m = R.step.eq(step) & R.motion.eq(motion)
                R.loc[m, 'q'] = bh(R.loc[m, 'p'].values)
            m = R.step.eq(step) & R.motion.eq('dynamic_minus_static')
            R.loc[m, 'q'] = bh(R.loc[m, 'p'].values)

    R['q_family'] = np.where(R.step.eq('L7gtL2') & R.motion.isin(['static', 'dynamic']), 'q32',
                             np.where(R.motion.eq('dynamic_minus_static'), 'q16_diff', 'q16'))
    R.to_csv(OUT / 'gppi_edges_static_dynamic.tsv', sep='\t', index=False)
    for step in ['L7gtL2', 'L4gtL2', 'L7gtL4']:
        R[R.step.eq(step)].to_csv(OUT / f'gppi_edges_{step}.tsv', sep='\t', index=False)

    # Target difference from the precomputed subject-level table.
    TD = pd.read_csv(ROOT / 'manuscript_20261010/analysis/brain_behavior_target_diff_20261022/data/target_diff_subject_values_L7gtL2.tsv',
                     sep='\t')
    target_rows = []
    for motion in ['static', 'dynamic']:
        d = TD[TD.motion.eq(motion)].groupby('subject').target_diff.mean()
        target_rows.append(dict(level='mean', motion=motion, **summarize(d)))
    for seed in SEEDS:
        d = TD[TD.seed.eq(seed)].pivot_table(index='subject', columns='motion', values='target_diff')
        for motion in ['static', 'dynamic']:
            target_rows.append(dict(level=seed, motion=motion, **summarize(d[motion])))
        target_rows.append(dict(level=seed, motion='dynamic_minus_static',
                                **paired(d['dynamic'], d['static'])))
    d = TD.pivot_table(index='subject', columns='motion', values='target_diff')
    target_rows.append(dict(level='mean', motion='dynamic_minus_static',
                            **paired(d['dynamic'], d['static'])))
    pd.DataFrame(target_rows).to_csv(OUT / 'target_difference_static_dynamic.tsv', sep='\t', index=False)

    # Console / JSON summary
    summary = {}
    for step in ['L7gtL2', 'L4gtL2', 'L7gtL4']:
        for motion in ['static', 'dynamic']:
            s = R[(R.step == step) & (R.motion == motion) & (R.q < .05)]
            summary[f'{step}_{motion}_n_sig'] = int(len(s))
            summary[f'{step}_{motion}_sig_edges'] = s.edge_id.tolist()
    s = R[(R.step == 'L7gtL2') & (R.motion == 'dynamic_minus_static') & (R.q < .05)]
    summary['L7gtL2_diff_n_sig'] = int(len(s))
    summary['L7gtL2_diff_sig_edges'] = s.edge_id.tolist()
    (OUT / 'numbers.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(target_rows).to_string(index=False))


if __name__ == '__main__':
    main()
