#!/usr/bin/env python
"""
Target-specific coupling and behavioural load cost: two planned associations.

Primary question
----------------
Does the same-seed target difference (V5/MT+ minus lsOccG load effect) track
the behavioural load cost, and does the motion-induced change in that target
difference track the motion-induced change in behavioural load cost?

Brain metrics (subject level)
-----------------------------
brain_static / brain_dynamic : target_diff (V5 - lsOccG), averaged over the
                               four seeds, within static / dynamic contexts
brain_mean                   : (static + dynamic) / 2
brain_motion_effect          : dynamic - static

Behaviour metrics (subject level, primary = accuracy)
-----------------------------------------------------
cost_static / cost_dynamic   : accuracy(load2) - accuracy(load7), averaged
                               over the two judgement contexts within motion
cost_mean                    : (static + dynamic) / 2
cost_motion_effect           : dynamic - static

Positive cost = larger load-induced decline. Positive brain value = V5 load
effect more positive than lsOccG.

Planned tests
-------------
A  corr(brain_mean, cost_mean)
B  corr(brain_motion_effect, cost_motion_effect)

Primary family: A and B with accuracy, BH-FDR over 2 tests.
Secondary: the same two tests with d-prime; exploratory: correct RT.
Pearson is primary; Spearman and Huber regression are robustness checks.
Leave-one-out and outlier-excluded correlations are reported.

No 104-edge search, no all-load-step search, no whole-brain GLM-behaviour scan.
"""

from __future__ import annotations

import argparse
import logging
import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.robust.norms import HuberT
from statsmodels.stats.multitest import multipletests

BASE = Path("/media/dipper/12Tb/article/glm")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# Self-contained package: use local data/ when present; otherwise fall back to
# the original project paths. Command-line overrides are available in main().
DEFAULT_BRAIN = BASE / "manuscript_20261010/analysis/context_pathway_20261021/package/target_comparison_20261021/tables/target_diff_subject_values_L7gtL2.tsv"
DEFAULT_CORE = BASE / "manuscript_20261010/analysis/context_pathway_20261021/package/target_comparison_20261021/data/core16_subject_run_effects_three_steps.tsv"
DEFAULT_BEHAV = BASE / "gppi_glm_literature_20261002/outputs/behavior/subject_task_load_endpoints.tsv"

BRAIN_TABLE = DATA / "target_diff_subject_values_L7gtL2.tsv"
CORE_EFFECTS = DATA / "core16_subject_run_effects_three_steps.tsv"
BEHAV_TABLE = DATA / "subject_task_load_endpoints.tsv"
if not BRAIN_TABLE.exists():
    BRAIN_TABLE = DEFAULT_BRAIN
if not CORE_EFFECTS.exists():
    CORE_EFFECTS = DEFAULT_CORE
if not BEHAV_TABLE.exists():
    BEHAV_TABLE = DEFAULT_BEHAV

TABLES = HERE / "tables"
FIGURES = HERE / "figures"
for d in (TABLES, FIGURES):
    d.mkdir(parents=True, exist_ok=True)

RNG_SEED = 20261022
N_BOOT = 10_000

logger = logging.getLogger("brain_behavior")
logger.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(HERE / "run.log", mode="w")):
    h.setFormatter(fmt)
    logger.addHandler(h)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def stable_seed(label: str) -> int:
    return RNG_SEED + zlib.crc32(str(label).encode("utf-8")) % 100_000


def bh_fdr(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def bootstrap_ci_pearson(x, y, label: str, n_boot: int = N_BOOT):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(stable_seed(label))
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb, yb = x[idx], y[idx]
    xb = xb - xb.mean(axis=1, keepdims=True)
    yb = yb - yb.mean(axis=1, keepdims=True)
    num = (xb * yb).sum(axis=1)
    den = np.sqrt((xb * xb).sum(axis=1) * (yb * yb).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = num / den
    vals = vals[np.isfinite(vals)]
    return tuple(np.percentile(vals, [2.5, 97.5])) if len(vals) else (np.nan, np.nan)


def bootstrap_ci_spearman(x, y, label: str, n_boot: int = N_BOOT):
    xr = stats.rankdata(np.asarray(x, dtype=float))
    yr = stats.rankdata(np.asarray(y, dtype=float))
    return bootstrap_ci_pearson(xr, yr, label, n_boot)


def huber_slope(x, y):
    X = sm.add_constant(np.asarray(x, dtype=float))
    fit = sm.RLM(np.asarray(y, dtype=float), X, M=HuberT()).fit()
    return float(fit.params[1]), float(fit.pvalues[1])


def corr_row(x, y, analysis: str, family: str, brain_metric: str, behavior_metric: str) -> dict:
    subject_ids = list(x.index) if hasattr(x, "index") else [str(i) for i in range(len(x))]
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert len(x) == len(y) and len(x) == 55
    assert np.isfinite(x).all() and np.isfinite(y).all()

    r, p = stats.pearsonr(x, y)
    rho, p_s = stats.spearmanr(x, y)
    ci_r = bootstrap_ci_pearson(x, y, f"{analysis}|pearson")
    ci_s = bootstrap_ci_spearman(x, y, f"{analysis}|spearman")
    slope, slope_p = huber_slope(x, y)

    # Leave-one-out influence
    loo = []
    for i in range(len(x)):
        mask = np.ones(len(x), bool)
        mask[i] = False
        if np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
            continue
        loo.append((i, stats.pearsonr(x[mask], y[mask])[0]))
    loo_r = np.array([v for _, v in loo])
    full_r = float(r)
    max_i = int(np.argmax(np.abs(loo_r - full_r)))
    max_subject = str(subject_ids[max_i])
    loo_min, loo_max = float(np.min(loo_r)), float(np.max(loo_r))
    max_change = float(loo_r[max_i] - full_r)

    # Outlier-excluded Pearson (|z| > 3 on either axis)
    zx = (x - np.mean(x)) / np.std(x, ddof=1)
    zy = (y - np.mean(y)) / np.std(y, ddof=1)
    outlier = (np.abs(zx) > 3) | (np.abs(zy) > 3)
    n_out = int(outlier.sum())
    if n_out and (~outlier).sum() > 3:
        r_ex, p_ex = stats.pearsonr(x[~outlier], y[~outlier])
    else:
        r_ex, p_ex = float(r), float(p)

    return {
        "analysis": analysis,
        "family": family,
        "brain_metric": brain_metric,
        "behavior_metric": behavior_metric,
        "n": len(x),
        "pearson_r": float(r),
        "pearson_p": float(p),
        "pearson_ci_low": ci_r[0],
        "pearson_ci_high": ci_r[1],
        "spearman_rho": float(rho),
        "spearman_p": float(p_s),
        "spearman_ci_low": ci_s[0],
        "spearman_ci_high": ci_s[1],
        "huber_slope": slope,
        "huber_p": slope_p,
        "loo_r_min": loo_min,
        "loo_r_max": loo_max,
        "loo_max_change": max_change,
        "loo_max_change_subject": max_subject,
        "n_outliers": n_out,
        "r_excluding_outliers": float(r_ex),
        "p_excluding_outliers": float(p_ex),
    }


def split_half(df: pd.DataFrame, col_a: str, col_b: str, label: str) -> dict:
    a = df[col_a].to_numpy(dtype=float)
    b = df[col_b].to_numpy(dtype=float)
    r, p = stats.pearsonr(a, b)
    return {
        "measure": label,
        "split_a": col_a,
        "split_b": col_b,
        "n": len(df),
        "pearson_r": float(r),
        "p": float(p),
        "spearman_brown": float(2 * r / (1 + r)) if r > -1 else np.nan,
    }


# ---------------------------------------------------------------------------
# Subject-level data
# ---------------------------------------------------------------------------
def compute_tables():
    # Brain: target_diff per subject x seed x motion -> subject x motion
    td = pd.read_csv(BRAIN_TABLE, sep="\t")
    required = {"subject", "seed", "motion", "target_diff"}
    assert required.issubset(td.columns), f"Brain table columns: {td.columns.tolist()}"
    assert len(td) == 55 * 4 * 2, len(td)
    assert td.subject.nunique() == 55
    brain = (
        td.groupby(["subject", "motion"], as_index=False).target_diff.mean()
        .pivot(index="subject", columns="motion", values="target_diff")
        .rename(columns={"static": "brain_static", "dynamic": "brain_dynamic"})
        .reset_index()
    )
    brain["brain_mean"] = brain[["brain_static", "brain_dynamic"]].mean(axis=1)
    brain["brain_motion_effect"] = brain["brain_dynamic"] - brain["brain_static"]

    # Behaviour: subject x cell x load -> subject-level costs
    b = pd.read_csv(BEHAV_TABLE, sep="\t")
    assert len(b) == 55 * 4 * 3, len(b)
    assert b.subject.nunique() == 55
    b = b[["subject", "cell", "load", "accuracy_all_trials", "dprime", "rt_correct_ms"]].copy()
    b["motion"] = np.where(b.cell.str.startswith("dynamic"), "dynamic", "static")
    b["judgment"] = np.where(b.cell.str.contains("missing"), "missing", "shape")

    def cell_wide(metric: str, cost_sign: int) -> pd.DataFrame:
        w = b.pivot_table(index=["subject", "cell", "motion", "judgment"],
                          columns="load", values=metric, aggfunc="mean").reset_index()
        w = w.rename(columns={2: "l2", 4: "l4", 7: "l7"})
        w["cost"] = cost_sign * (w["l7"] - w["l2"])
        return w

    acc = cell_wide("accuracy_all_trials", -1)       # 2 - 7
    dpr = cell_wide("dprime", -1)                    # 2 - 7
    rt = cell_wide("rt_correct_ms", +1)              # 7 - 2

    # Subject-level means within motion (equal weight over missing/shape)
    def subject_costs(w: pd.DataFrame, prefix: str) -> pd.DataFrame:
        s = w.groupby(["subject", "motion"], as_index=False)["cost"].mean()
        wide = s.pivot(index="subject", columns="motion", values="cost").reset_index()
        wide = wide.rename(columns={
            "static": f"{prefix}_static",
            "dynamic": f"{prefix}_dynamic",
        })
        wide[f"{prefix}_mean"] = wide[[f"{prefix}_static", f"{prefix}_dynamic"]].mean(axis=1)
        wide[f"{prefix}_motion_effect"] = wide[f"{prefix}_dynamic"] - wide[f"{prefix}_static"]
        return wide

    acc_sub = subject_costs(acc, "cost")
    dpr_sub = subject_costs(dpr, "dprime_cost")
    rt_sub = subject_costs(rt, "rt_cost")

    # Accuracy at load 2 and 7, within motion
    acc_dist = (
        acc.groupby(["subject", "motion"], as_index=False)[["l2", "l7"]].mean()
        .pivot(index="subject", columns="motion", values=["l2", "l7"])
    )
    acc_dist.columns = [f"{a}_{b}" for a, b in acc_dist.columns]
    acc_dist = acc_dist.reset_index()
    acc_dist["cost_static"] = acc_dist["l2_static"] - acc_dist["l7_static"]
    acc_dist["cost_dynamic"] = acc_dist["l2_dynamic"] - acc_dist["l7_dynamic"]
    acc_dist = acc_dist.rename(columns={
        "l2_static": "acc_static_l2", "l7_static": "acc_static_l7",
        "l2_dynamic": "acc_dynamic_l2", "l7_dynamic": "acc_dynamic_l7",
    })

    subj = brain.merge(acc_sub, on="subject", validate="one_to_one")
    subj = subj.merge(dpr_sub, on="subject", validate="one_to_one")
    subj = subj.merge(rt_sub, on="subject", validate="one_to_one")
    subj = subj.merge(
        acc_dist[["subject", "acc_static_l2", "acc_static_l7",
                  "acc_dynamic_l2", "acc_dynamic_l7"]],
        on="subject", validate="one_to_one",
    )
    assert len(subj) == 55

    primary_cols = [
        "subject", "brain_static", "brain_dynamic", "brain_mean", "brain_motion_effect",
        "cost_static", "cost_dynamic", "cost_mean", "cost_motion_effect",
    ]
    subj[primary_cols].to_csv(TABLES / "subject_level_primary.tsv", sep="\t", index=False)
    acc_dist.to_csv(TABLES / "accuracy_load2_load7.tsv", sep="\t", index=False)
    subj[["subject", "dprime_cost_static", "dprime_cost_dynamic",
          "dprime_cost_mean", "dprime_cost_motion_effect",
          "rt_cost_static", "rt_cost_dynamic", "rt_cost_mean",
          "rt_cost_motion_effect"]].to_csv(
        TABLES / "subject_level_secondary.tsv", sep="\t", index=False)

    # Cell-level accuracy costs for reliability checks
    acc_cell = acc.pivot_table(index="subject", columns="cell", values="cost").reset_index()
    assert len(acc_cell) == 55

    logger.info("subject tables: n=%d; brain static %.4f, dynamic %.4f; cost static %.4f, dynamic %.4f",
                len(subj), subj.brain_static.mean(), subj.brain_dynamic.mean(),
                subj.cost_static.mean(), subj.cost_dynamic.mean())
    return subj, acc_cell, acc_dist


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------
def run_correlations(subj: pd.DataFrame) -> pd.DataFrame:
    # Keep subject index for leave-one-out labels
    d = subj.set_index("subject")
    rows = [
        corr_row(d["brain_mean"], d["cost_mean"],
                 "A: brain_mean ~ cost_mean (accuracy)", "primary_accuracy",
                 "brain_mean", "cost_mean_accuracy"),
        corr_row(d["brain_motion_effect"], d["cost_motion_effect"],
                 "B: brain_motion ~ cost_motion (accuracy)", "primary_accuracy",
                 "brain_motion_effect", "cost_motion_effect_accuracy"),
        corr_row(d["brain_mean"], d["dprime_cost_mean"],
                 "A: brain_mean ~ cost_mean (d-prime)", "secondary_dprime",
                 "brain_mean", "cost_mean_dprime"),
        corr_row(d["brain_motion_effect"], d["dprime_cost_motion_effect"],
                 "B: brain_motion ~ cost_motion (d-prime)", "secondary_dprime",
                 "brain_motion_effect", "cost_motion_effect_dprime"),
        corr_row(d["brain_mean"], d["rt_cost_mean"],
                 "A: brain_mean ~ cost_mean (RT)", "exploratory_rt",
                 "brain_mean", "cost_mean_rt"),
        corr_row(d["brain_motion_effect"], d["rt_cost_motion_effect"],
                 "B: brain_motion ~ cost_motion (RT)", "exploratory_rt",
                 "brain_motion_effect", "cost_motion_effect_rt"),
    ]
    out = pd.DataFrame(rows)
    for family, mask in [
        ("primary_accuracy", out.family == "primary_accuracy"),
        ("secondary_dprime", out.family == "secondary_dprime"),
        ("exploratory_rt", out.family == "exploratory_rt"),
    ]:
        out.loc[mask, "q"] = bh_fdr(out.loc[mask, "pearson_p"])
    out.to_csv(TABLES / "correlation_results.tsv", sep="\t", index=False)
    logger.info("primary results:\n%s", out[out.family == "primary_accuracy"][
        ["analysis", "n", "pearson_r", "pearson_p", "pearson_ci_low", "pearson_ci_high",
         "spearman_rho", "spearman_p", "q", "loo_r_min", "loo_r_max",
         "n_outliers", "r_excluding_outliers"]].to_string(index=False))
    return out


def run_reliability(subj: pd.DataFrame, acc_cell: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Brain split-half: left vs right target hemispheres
    core = pd.read_csv(CORE_EFFECTS, sep="\t")
    core = core[core.contrast == "L7gtL2"].copy()
    core["target_type"] = np.where(core.target.str.contains("V5-MTplus"), "V5", "lsOccG")
    core["target_hemi"] = core.target.str[0]
    core["motion"] = np.where(core.cell.str.startswith("dynamic"), "dynamic", "static")
    g = (core.groupby(["subject", "motion", "target_hemi", "target_type"], as_index=False)
         .effect.mean())
    g = g.pivot_table(index=["subject", "motion", "target_hemi"],
                      columns="target_type", values="effect").reset_index()
    g["target_diff"] = g["V5"] - g["lsOccG"]
    g = g.groupby(["subject", "motion", "target_hemi"], as_index=False).target_diff.mean()
    gh = g.pivot_table(index=["subject", "target_hemi"], columns="motion",
                       values="target_diff").reset_index()
    gh["brain_mean_hemi"] = (gh["static"] + gh["dynamic"]) / 2
    gh["brain_motion_hemi"] = gh["dynamic"] - gh["static"]
    wide = gh.pivot(index="subject", columns="target_hemi",
                    values=["brain_mean_hemi", "brain_motion_hemi"]).reset_index()
    wide.columns = ["subject"] + [f"{a}_{b}" for a, b in wide.columns[1:]]
    rows.append(split_half(wide, "brain_mean_hemi_L", "brain_mean_hemi_R",
                           "brain_mean (left vs right targets)"))
    rows.append(split_half(wide, "brain_motion_hemi_L", "brain_motion_hemi_R",
                           "brain_motion_effect (left vs right targets)"))

    # Behaviour split-half: missing vs shape within motion
    a = acc_cell.copy()
    a["cost_static_missing"] = a["static_missing"]
    a["cost_static_shape"] = a["static_shape"]
    a["cost_dynamic_missing"] = a["dynamic_missing"]
    a["cost_dynamic_shape"] = a["dynamic_shape"]
    a["cost_missing_mean"] = (a["static_missing"] + a["dynamic_missing"]) / 2
    a["cost_shape_mean"] = (a["static_shape"] + a["dynamic_shape"]) / 2
    a["cost_motion_missing"] = a["dynamic_missing"] - a["static_missing"]
    a["cost_motion_shape"] = a["dynamic_shape"] - a["static_shape"]
    rows.append(split_half(a, "cost_static_missing", "cost_static_shape",
                           "cost_static (missing vs shape)"))
    rows.append(split_half(a, "cost_dynamic_missing", "cost_dynamic_shape",
                           "cost_dynamic (missing vs shape)"))
    rows.append(split_half(a, "cost_missing_mean", "cost_shape_mean",
                           "cost_mean (missing vs shape)"))
    rows.append(split_half(a, "cost_motion_missing", "cost_motion_shape",
                           "cost_motion_effect (missing vs shape)"))

    rel = pd.DataFrame(rows)
    rel.to_csv(TABLES / "reliability_checks.tsv", sep="\t", index=False)
    logger.info("reliability:\n%s", rel.to_string(index=False))
    return rel


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_scatter(subj: pd.DataFrame, res: pd.DataFrame, analysis: str, x: str, y: str,
                 xlabel: str, ylabel: str, fname: str):
    row = res[res.analysis.str.startswith(analysis)].iloc[0]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    sns.regplot(data=subj, x=x, y=y, ax=ax,
                scatter_kws={"s": 26, "alpha": 0.75, "color": "#4C72B0"},
                line_kws={"color": "#C44E52", "lw": 1.6})
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    ax.axvline(0, color="grey", lw=0.7, ls=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"Pearson r={row.pearson_r:.2f}, p={row.pearson_p:.3g}, q={row.q:.3g}\n"
        f"Spearman rho={row.spearman_rho:.2f}, p={row.spearman_p:.3g}; n=55",
        fontsize=9,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{fname}.{ext}", dpi=300)
    plt.close(fig)


def plot_accuracy_distribution(subj: pd.DataFrame, acc_dist: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.0))
    for col, motion, color in [("static", "Static", "#4C72B0"),
                               ("dynamic", "Dynamic", "#DD8452")]:
        ax = axes[0, 0] if motion == "Static" else axes[0, 1]
        l2 = acc_dist[f"acc_{col}_l2"].to_numpy()
        l7 = acc_dist[f"acc_{col}_l7"].to_numpy()
        for a, b in zip(l2, l7):
            ax.plot([2, 7], [a * 100, b * 100], color="grey", alpha=0.25, lw=0.8)
        ax.plot([2, 7], [np.mean(l2) * 100, np.mean(l7) * 100],
                color=color, marker="o", lw=2.5, ms=6, label="group mean")
        ax.set_xticks([2, 7])
        ax.set_xlim(1.7, 7.3)
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("Memory load")
        ax.set_title(f"{motion}: mean cost = {np.mean(l2 - l7) * 100:.1f} pp", fontsize=10)
        ax.legend(frameon=False, fontsize=8)

        ax2 = axes[1, 0] if motion == "Static" else axes[1, 1]
        cost = (l2 - l7) * 100
        sns.histplot(cost, bins=12, kde=True, ax=ax2, color=color, alpha=0.45)
        ax2.axvline(np.mean(cost), color=color, lw=1.5)
        ax2.axvline(0, color="grey", lw=0.7, ls=":")
        ax2.set_xlabel("Accuracy cost, load 2 - load 7 (percentage points)")
        ax2.set_ylabel("Participants")
        ax2.set_title(f"{motion}: individual cost distribution", fontsize=10)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"fig_accuracy_load2_load7.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    global BRAIN_TABLE, CORE_EFFECTS, BEHAV_TABLE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain-table", type=Path, default=None)
    parser.add_argument("--core-effects", type=Path, default=None)
    parser.add_argument("--behavior-table", type=Path, default=None)
    args = parser.parse_args()
    if args.brain_table:
        BRAIN_TABLE = args.brain_table
    if args.core_effects:
        CORE_EFFECTS = args.core_effects
    if args.behavior_table:
        BEHAV_TABLE = args.behavior_table
    logger.info("=" * 70)
    logger.info("Brain-behaviour target-difference analysis | n_boot=%d", N_BOOT)
    logger.info("brain table: %s", BRAIN_TABLE)
    logger.info("behaviour table: %s", BEHAV_TABLE)

    subj, acc_cell, acc_dist = compute_tables()
    res = run_correlations(subj)
    rel = run_reliability(subj, acc_cell)

    plot_scatter(subj, res, "A: brain_mean ~ cost_mean (accuracy)",
                 "brain_mean", "cost_mean",
                 "Target difference, mean (V5 - lsOccG; gPPI 7-2)",
                 "Accuracy cost, mean (load 2 - load 7, pp)",
                 "fig_association_A_accuracy")
    plot_scatter(subj, res, "B: brain_motion ~ cost_motion (accuracy)",
                 "brain_motion_effect", "cost_motion_effect",
                 "Target difference, dynamic - static (gPPI 7-2)",
                 "Accuracy cost, dynamic - static (pp)",
                 "fig_association_B_accuracy")
    plot_accuracy_distribution(subj, acc_dist)

    logger.info("Done. Tables: %s | Figures: %s", TABLES, FIGURES)


if __name__ == "__main__":
    main()
