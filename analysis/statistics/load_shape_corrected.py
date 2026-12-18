#!/usr/bin/env python
"""Corrected polynomial trend contrasts for loads 2, 4, 7.

The previous (-1, 0, +1) contrast is only 7-2 and is not a linear trend for
unequally spaced loads.  Here the linear contrast is proportional to
(load - mean(load)) = (-7, -1, +8), and the quadratic contrast is the
orthogonal polynomial (3, -5, +2).  Both are normalized before testing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path('/media/dipper/12Tb/article/glm')
OUT = ROOT / 'revision_20261113/analysis/tables'
PROFILES = ROOT / 'manuscript_20261010/analysis/three_load_target_alignment_20261027/tables/subject_gPPI_target_profiles.tsv'
LOADS = [2, 4, 7]
LIN = np.array([-7., -1., 8.]); LIN = LIN / np.linalg.norm(LIN)
QUAD = np.array([3., -5., 2.]); QUAD = QUAD / np.linalg.norm(QUAD)


def bh(p):
    p = np.asarray(p, float); order = np.argsort(p); q = np.empty_like(p); m = len(p)
    q[order] = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def ci95(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean() - h, v.mean() + h


def main():
    P = pd.read_csv(PROFILES, sep='\t')
    P['outcome'] = P.target_type.map({'V5/MT+': 'V5', 'lsOccG': 'lsOccG'})
    wide = P.groupby(['subject', 'motion', 'outcome', 'load']).effect.mean().unstack('load').reset_index()
    d = P.pivot_table(index=['subject', 'motion', 'load'], columns='target_type', values='effect')
    d['diff'] = d['V5/MT+'] - d['lsOccG']
    d = d['diff'].unstack('load').reset_index(); d['outcome'] = 'diff'
    A = pd.concat([wide, d], ignore_index=True)

    rows = []
    for (outcome, motion), g in A.groupby(['outcome', 'motion']):
        g = g.set_index('subject')
        Y = g[LOADS].values
        lin = Y @ LIN; quad = Y @ QUAD
        for name, v in [('linear', lin), ('quadratic', quad)]:
            t, p = stats.ttest_1samp(v, 0)
            lo, hi = ci95(v)
            rows.append(dict(outcome=outcome, motion=motion, trend=name, n=len(v),
                             contrast_mean=float(v.mean()), ci_low=float(lo), ci_high=float(hi),
                             t=float(t), p=float(p), dz=float(v.mean() / v.std(ddof=1))))
    R = pd.DataFrame(rows); R['q'] = bh(R.p.values)
    R.to_csv(OUT / 'load_shape_corrected_tests.tsv', sep='\t', index=False)

    # adjacent-step effects, same units as gPPI
    srows = []
    for (outcome, motion), g in A.groupby(['outcome', 'motion']):
        g = g.set_index('subject')
        for name, a, b in [('4-2', 4, 2), ('7-4', 7, 4), ('7-2', 7, 2)]:
            v = g[a] - g[b]
            t, p = stats.ttest_1samp(v, 0); lo, hi = ci95(v)
            srows.append(dict(outcome=outcome, motion=motion, contrast=name, n=len(v),
                              mean=float(v.mean()), ci_low=float(lo), ci_high=float(hi),
                              t=float(t), p=float(p), dz=float(v.mean() / v.std(ddof=1))))
    S = pd.DataFrame(srows); S['q'] = bh(S.p.values)
    S.to_csv(OUT / 'load_shape_step_tests.tsv', sep='\t', index=False)

    # motion difference on the corrected subject-level contrasts
    mrows = []
    for outcome in ['V5', 'lsOccG', 'diff']:
        w = A[A.outcome.eq(outcome)].set_index(['subject', 'motion'])[LOADS]
        for name, weights in [('linear', LIN), ('quadratic', QUAD)]:
            a = w.xs('dynamic', level='motion').values @ weights
            b = w.xs('static', level='motion').values @ weights
            delta = a - b
            t, p = stats.ttest_rel(a, b); lo, hi = ci95(delta)
            mrows.append(dict(outcome=outcome, contrast=name, n=len(delta),
                              mean_diff=float(delta.mean()), ci_low=float(lo), ci_high=float(hi),
                              t=float(t), p=float(p), dz=float(delta.mean() / delta.std(ddof=1))))
    M = pd.DataFrame(mrows); M['q'] = bh(M.p.values)
    M.to_csv(OUT / 'load_shape_corrected_motion.tsv', sep='\t', index=False)

    print('weights linear', LIN.tolist(), 'quadratic', QUAD.tolist())
    print(R.to_string(index=False)); print(S.to_string(index=False)); print(M.to_string(index=False))


if __name__ == '__main__':
    main()
