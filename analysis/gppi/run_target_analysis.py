#!/usr/bin/env python
"""
Analysis 1 package: target-type comparison within the same parietal seed.

Question
--------
Within the same parietal seed, is the load effect (7-2) of V5/MT+ different
from that of lsOccG, and is this target-type difference modulated by motion
context?

Design
------
For each participant and seed:
    target_diff = mean(V5 load effect) - mean(lsOccG load effect)
where the load effect is PPI_load7 - PPI_load2, averaged over the two target
hemispheres and over the two cells within each motion condition.

Primary tests
-------------
H1a  target_diff across seeds/motions vs. 0 (one-sample t)
H1b  target_diff dynamic - static (paired t; 2 x 4 RM-ANOVA motion main effect)
H1c  seed differences (RM-ANOVA seed and motion x seed; per-seed follow-up)

The core edges were selected using the 7-2 contrast. The target-type difference
itself is therefore selection-dependent; the motion modulation (dynamic-static)
was not used for selection and is the stronger inferential test.

Usage
-----
python run_target_analysis.py
python run_target_analysis.py --contrast L7gtL2
python run_target_analysis.py --data /path/to/subject_run_effects.tsv
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
import statsmodels
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "core16_subject_run_effects_three_steps.tsv"
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
LOGS = HERE / "logs"
for d in (TABLES, FIGURES, LOGS):
    d.mkdir(parents=True, exist_ok=True)

RNG_SEED = 20261021
N_BOOT = 10_000
CORE_SEEDS = ["L_A7c", "R_A7c", "L_A7ip", "R_A7ip"]
CORE_TARGETS = ["L_lsOccG", "R_lsOccG", "L_V5-MTplus", "R_V5-MTplus"]
CONTRASTS = ["L7gtL2", "L7gtL4", "L4gtL2"]

logger = logging.getLogger("target_comparison")
logger.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOGS / "run.log", mode="w")):
    h.setFormatter(fmt)
    logger.addHandler(h)


# ---------------------------------------------------------------------------
# Statistical helpers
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


def bootstrap_ci_mean(x, label: str, n_boot: int = N_BOOT) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(stable_seed(label))
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def one_sample_row(x, label: str, **extra) -> dict:
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    t, p = stats.ttest_1samp(x, 0.0)
    lo, hi = bootstrap_ci_mean(x, label)
    return {
        "label": label,
        "n": n,
        "mean": m,
        "sd": sd,
        "se": sd / np.sqrt(n),
        "t": float(t),
        "p": float(p),
        "dz": m / sd if sd > 0 else np.nan,
        "ci_low": lo,
        "ci_high": hi,
        **extra,
    }


# ---------------------------------------------------------------------------
# Data and models
# ---------------------------------------------------------------------------
def load_data(path: Path, contrast: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(path, sep="\t")
    needed = {"subject", "run", "cell", "edge_id", "seed", "target", "contrast", "effect"}
    assert needed.issubset(d.columns), f"Missing columns: {needed - set(d.columns)}"
    d = d[(d.contrast == contrast) & d.seed.isin(CORE_SEEDS) & d.target.isin(CORE_TARGETS)].copy()
    d["target_type"] = np.where(d.target.str.contains("V5-MTplus"), "V5", "lsOccG")
    d["target_hemi"] = d.target.str[0]
    d["seed_hemi"] = d.seed.str[0]
    d["seed_type"] = np.where(d.seed.str.contains("A7c"), "A7c", "A7ip")
    d["motion"] = np.where(d.cell.str.startswith("dynamic"), "dynamic", "static")
    d["requirement"] = np.where(d.cell.str.contains("missing"), "missing", "shape")

    expected = 55 * 4 * 16
    assert len(d) == expected, f"Expected {expected} rows, got {len(d)}"
    assert d.subject.nunique() == 55
    assert not d.duplicated(["subject", "edge_id", "cell"]).any()
    logger.info("%s: %d rows, %d subjects, %d edges", contrast, len(d),
                d.subject.nunique(), d.edge_id.nunique())

    # All contrasts are kept for the sensitivity analysis.
    all_d = pd.read_csv(path, sep="\t")
    all_d = all_d[all_d.contrast.isin(CONTRASTS)
                  & all_d.seed.isin(CORE_SEEDS)
                  & all_d.target.isin(CORE_TARGETS)].copy()
    all_d["target_type"] = np.where(all_d.target.str.contains("V5-MTplus"), "V5", "lsOccG")
    all_d["target_hemi"] = all_d.target.str[0]
    all_d["seed_hemi"] = all_d.seed.str[0]
    all_d["seed_type"] = np.where(all_d.seed.str.contains("A7c"), "A7c", "A7ip")
    all_d["motion"] = np.where(all_d.cell.str.startswith("dynamic"), "dynamic", "static")
    all_d["requirement"] = np.where(all_d.cell.str.contains("missing"), "missing", "shape")
    return d, all_d


def target_diff_table(g: pd.DataFrame, average_target_hemi: bool = True) -> pd.DataFrame:
    keys = ["subject", "seed", "motion"]
    if not average_target_hemi:
        keys = ["subject", "seed", "target_hemi", "motion"]
    cell_means = (
        g.groupby(keys + ["target_type"], as_index=False)
        .effect.mean()
        .pivot_table(index=keys, columns="target_type", values="effect")
        .reset_index()
    )
    cell_means = cell_means.rename(columns={"V5": "v5", "lsOccG": "lsoccg"})
    cell_means["target_diff"] = cell_means["v5"] - cell_means["lsoccg"]
    assert cell_means["target_diff"].notna().all()
    return cell_means


def run_rm_anova(td: pd.DataFrame) -> pd.DataFrame:
    aov = pg.rm_anova(
        data=td, dv="target_diff", within=["motion", "seed"],
        subject="subject", detailed=True, correction=True,
    )
    aov["p_corrected"] = aov["p_GG_corr"] if "p_GG_corr" in aov.columns else aov["p_unc"]
    return aov


def target_comparison(g: pd.DataFrame, contrast: str) -> dict:
    td = target_diff_table(g)
    td.to_csv(TABLES / f"target_diff_subject_values_{contrast}.tsv", sep="\t", index=False)

    # H1a: overall target effect
    subj_mean = td.groupby("subject", as_index=False).target_diff.mean()
    h1a = one_sample_row(subj_mean.target_diff, f"{contrast}: target_diff (V5 - lsOccG)")

    # H1b: paired motion modulation, averaged over seeds
    piv = td.pivot_table(index="subject", columns="motion", values="target_diff")
    motion_diff = piv["dynamic"] - piv["static"]
    h1b_paired = one_sample_row(motion_diff, f"{contrast}: target_diff dynamic - static")

    # RM-ANOVA
    aov = run_rm_anova(td)
    aov.insert(0, "contrast", contrast)
    aov.to_csv(TABLES / f"target_comparison_rm_anova_{contrast}.tsv", sep="\t", index=False)

    motion_term = aov[aov.Source == "motion"].iloc[0]
    seed_term = aov[aov.Source == "seed"].iloc[0]
    inter_term = aov[aov.Source == "motion * seed"].iloc[0]

    primary = pd.DataFrame([
        {**h1a, "test": "H1a_target_effect", "contrast": contrast},
        {**h1b_paired, "test": "H1b_paired_motion_modulation", "contrast": contrast},
        {
            "label": f"{contrast}: RM-ANOVA motion main effect (target x motion)",
            "n": 55, "mean": np.nan, "sd": np.nan, "se": np.nan, "t": np.nan,
            "p": float(motion_term["p_unc"]), "dz": np.nan,
            "ci_low": np.nan, "ci_high": np.nan,
            "test": "H1b_motion_x_target_rm_anova", "contrast": contrast,
            "F": float(motion_term["F"]), "df1": float(motion_term["ddof1"]),
            "df2": float(motion_term["ddof2"]),
            "p_corrected": float(motion_term["p_corrected"]),
            "ng2": float(motion_term.get("ng2", np.nan)),
            "eps": float(motion_term.get("eps", np.nan)),
        },
        {
            "label": f"{contrast}: RM-ANOVA seed main effect",
            "n": 55, "mean": np.nan, "sd": np.nan, "se": np.nan, "t": np.nan,
            "p": float(seed_term["p_unc"]), "dz": np.nan,
            "ci_low": np.nan, "ci_high": np.nan,
            "test": "H1c_seed_rm_anova", "contrast": contrast,
            "F": float(seed_term["F"]), "df1": float(seed_term["ddof1"]),
            "df2": float(seed_term["ddof2"]),
            "p_corrected": float(seed_term["p_corrected"]),
            "ng2": float(seed_term.get("ng2", np.nan)),
            "eps": float(seed_term.get("eps", np.nan)),
        },
        {
            "label": f"{contrast}: RM-ANOVA motion x seed",
            "n": 55, "mean": np.nan, "sd": np.nan, "se": np.nan, "t": np.nan,
            "p": float(inter_term["p_unc"]), "dz": np.nan,
            "ci_low": np.nan, "ci_high": np.nan,
            "test": "H1c_motion_x_seed_rm_anova", "contrast": contrast,
            "F": float(inter_term["F"]), "df1": float(inter_term["ddof1"]),
            "df2": float(inter_term["ddof2"]),
            "p_corrected": float(inter_term["p_corrected"]),
            "ng2": float(inter_term.get("ng2", np.nan)),
            "eps": float(inter_term.get("eps", np.nan)),
        },
    ])
    primary.to_csv(TABLES / f"target_comparison_primary_{contrast}.tsv", sep="\t", index=False)

    # Per-seed follow-up
    rows = []
    for seed in CORE_SEEDS:
        sub = td[td.seed == seed]
        p = sub.pivot_table(index="subject", columns="motion", values="target_diff")
        rows.append(one_sample_row(p["static"], f"{seed}: static target_diff",
                                   seed=seed, motion="static", test="target_effect"))
        rows.append(one_sample_row(p["dynamic"], f"{seed}: dynamic target_diff",
                                   seed=seed, motion="dynamic", test="target_effect"))
        rows.append(one_sample_row(p["dynamic"] - p["static"], f"{seed}: motion modulation",
                                   seed=seed, motion="dynamic-static", test="motion_modulation"))
    fu = pd.DataFrame(rows)
    fu.loc[fu.test == "target_effect", "q"] = bh_fdr(fu.loc[fu.test == "target_effect", "p"])
    fu.loc[fu.test == "motion_modulation", "q"] = bh_fdr(fu.loc[fu.test == "motion_modulation", "p"])
    fu.to_csv(TABLES / f"target_comparison_followup_{contrast}.tsv", sep="\t", index=False)

    # Means for plotting
    means = (
        g.groupby(["seed", "target_type", "motion"], as_index=False)
        .effect.agg(["mean", "sem", "count"])
        .reset_index()
    )
    means.to_csv(TABLES / f"target_comparison_means_{contrast}.tsv", sep="\t", index=False)

    logger.info("%s: H1a mean=%.4f p=%.4g dz=%.2f | H1b mean=%.4f p=%.4g dz=%.2f",
                contrast, h1a["mean"], h1a["p"], h1a["dz"],
                h1b_paired["mean"], h1b_paired["p"], h1b_paired["dz"])
    return {"td": td, "aov": aov, "primary": primary, "followup": fu, "means": means}


def target_comparison_sensitivity(all_d: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Target hemisphere split (L vs. R targets), primary contrast L7gtL2
    g = all_d[all_d.contrast == "L7gtL2"]
    for hemi in ["L", "R"]:
        td = target_diff_table(g[g.target_hemi == hemi], average_target_hemi=False)
        subj_mean = td.groupby("subject", as_index=False).target_diff.mean()
        h1a = one_sample_row(subj_mean.target_diff, f"L7gtL2/{hemi} targets: target_diff")
        aov = run_rm_anova(td)
        mt = aov[aov.Source == "motion"].iloc[0]
        rows.append({
            "sensitivity": "target_hemisphere", "level": hemi, "contrast": "L7gtL2",
            "target_effect_mean": h1a["mean"],
            "target_effect_ci_low": h1a["ci_low"], "target_effect_ci_high": h1a["ci_high"],
            "target_effect_t": h1a["t"], "target_effect_p": h1a["p"],
            "target_effect_dz": h1a["dz"],
            "motion_F": float(mt["F"]), "motion_p": float(mt["p_unc"]),
            "motion_p_corrected": float(mt["p_corrected"]),
            "motion_ng2": float(mt.get("ng2", np.nan)),
        })

    # Adjacent load steps
    for contrast in CONTRASTS:
        g = all_d[all_d.contrast == contrast]
        td = target_diff_table(g)
        subj_mean = td.groupby("subject", as_index=False).target_diff.mean()
        h1a = one_sample_row(subj_mean.target_diff, f"{contrast}: target_diff")
        aov = run_rm_anova(td)
        mt = aov[aov.Source == "motion"].iloc[0]
        rows.append({
            "sensitivity": "load_step", "level": contrast, "contrast": contrast,
            "target_effect_mean": h1a["mean"],
            "target_effect_ci_low": h1a["ci_low"], "target_effect_ci_high": h1a["ci_high"],
            "target_effect_t": h1a["t"], "target_effect_p": h1a["p"],
            "target_effect_dz": h1a["dz"],
            "motion_F": float(mt["F"]), "motion_p": float(mt["p_unc"]),
            "motion_p_corrected": float(mt["p_corrected"]),
            "motion_ng2": float(mt.get("ng2", np.nan)),
        })

    sens = pd.DataFrame(rows)
    load_mask = sens.sensitivity == "load_step"
    sens.loc[load_mask, "motion_p_fdr3"] = bh_fdr(sens.loc[load_mask, "motion_p"])
    sens.loc[load_mask, "target_effect_p_fdr3"] = bh_fdr(sens.loc[load_mask, "target_effect_p"])
    sens.to_csv(TABLES / "target_comparison_sensitivity.tsv", sep="\t", index=False)
    return sens


def make_summary(primary: pd.DataFrame, followup: pd.DataFrame, contrast: str) -> pd.DataFrame:
    """A compact, manuscript-friendly summary."""
    rows = []
    h1a = primary[primary.test == "H1a_target_effect"].iloc[0]
    h1b = primary[primary.test == "H1b_paired_motion_modulation"].iloc[0]
    aov_m = primary[primary.test == "H1b_motion_x_target_rm_anova"].iloc[0]
    aov_s = primary[primary.test == "H1c_seed_rm_anova"].iloc[0]
    aov_i = primary[primary.test == "H1c_motion_x_seed_rm_anova"].iloc[0]

    rows.append({
        "test": "H1a target_diff (V5 - lsOccG)",
        "estimate": h1a["mean"], "ci_low": h1a["ci_low"], "ci_high": h1a["ci_high"],
        "statistic": h1a["t"], "df": 54, "p": h1a["p"], "effect_size": h1a["dz"],
        "effect_size_type": "Cohen dz", "q": np.nan,
        "note": "selection-dependent (edges selected on 7-2)",
    })
    rows.append({
        "test": "H1b target_diff dynamic - static",
        "estimate": h1b["mean"], "ci_low": h1b["ci_low"], "ci_high": h1b["ci_high"],
        "statistic": h1b["t"], "df": 54, "p": h1b["p"], "effect_size": h1b["dz"],
        "effect_size_type": "Cohen dz", "q": np.nan,
        "note": "key inferential test; motion was not used for selection",
    })
    rows.append({
        "test": "H1b RM-ANOVA motion (target x motion)",
        "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
        "statistic": aov_m["F"], "df": f"{int(aov_m['df1'])},{int(aov_m['df2'])}",
        "p": aov_m["p_corrected"], "effect_size": aov_m["ng2"],
        "effect_size_type": "generalized eta2", "q": np.nan,
        "note": "2 x 4 RM-ANOVA",
    })
    rows.append({
        "test": "H1c RM-ANOVA seed",
        "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
        "statistic": aov_s["F"], "df": f"{int(aov_s['df1'])},{int(aov_s['df2'])}",
        "p": aov_s["p_corrected"], "effect_size": aov_s["ng2"],
        "effect_size_type": "generalized eta2", "q": np.nan,
        "note": "GG-corrected",
    })
    rows.append({
        "test": "H1c RM-ANOVA motion x seed",
        "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
        "statistic": aov_i["F"], "df": f"{int(aov_i['df1'])},{int(aov_i['df2'])}",
        "p": aov_i["p_corrected"], "effect_size": aov_i["ng2"],
        "effect_size_type": "generalized eta2", "q": np.nan,
        "note": "GG-corrected",
    })
    for _, r in followup.iterrows():
        rows.append({
            "test": r["label"], "estimate": r["mean"], "ci_low": r["ci_low"],
            "ci_high": r["ci_high"], "statistic": r["t"], "df": 54,
            "p": r["p"], "effect_size": r["dz"], "effect_size_type": "Cohen dz",
            "q": r.get("q", np.nan),
            "note": "per-seed follow-up; FDR within family",
        })
    summ = pd.DataFrame(rows)
    summ.insert(0, "contrast", contrast)
    summ.to_csv(TABLES / "target_comparison_summary.tsv", sep="\t", index=False)
    return summ


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_target_comparison(res: dict, contrast: str) -> None:
    td = res["td"].copy()
    means = res["means"].copy()
    td["seed"] = pd.Categorical(td["seed"], categories=CORE_SEEDS, ordered=True)
    means["seed"] = pd.Categorical(means["seed"], categories=CORE_SEEDS, ordered=True)

    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], wspace=0.32, hspace=0.38)
    ax_effects = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                  fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax, seed in zip(ax_effects, CORE_SEEDS):
        sub = means[means.seed == seed]
        sns.pointplot(
            data=sub, x="target_type", y="mean", hue="motion", dodge=0.25,
            markers=["o", "s"], linestyles=["-", "--"], errorbar="se",
            ax=ax, palette={"static": "#4C72B0", "dynamic": "#DD8452"},
            legend=(seed == CORE_SEEDS[0]),
        )
        ax.axhline(0, color="grey", lw=0.8, ls=":")
        ax.set_title(seed, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("gPPI load effect (7-2)" if seed in (CORE_SEEDS[0], CORE_SEEDS[2]) else "")

    ax = fig.add_subplot(gs[:, 2])
    sns.pointplot(
        data=td, x="seed", y="target_diff", hue="motion", dodge=0.25,
        markers=["o", "s"], linestyles=["-", "--"], errorbar="se",
        ax=ax, palette={"static": "#4C72B0", "dynamic": "#DD8452"},
    )
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_title("Target difference (V5 - lsOccG)", fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("target_diff")
    ax.tick_params(axis="x", rotation=20)

    fig.suptitle(f"Target-type comparison within the same seed ({contrast})", fontsize=12)
    fig.subplots_adjust(top=0.90, left=0.07, right=0.98, bottom=0.08)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"fig_target_comparison_{contrast}.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def session_info() -> str:
    import matplotlib, seaborn, pingouin, scipy, numpy
    lines = [
        f"date: {pd.Timestamp.now().isoformat(timespec='seconds')}",
        f"python: {sys.version.replace(chr(10), ' ')}",
        f"platform: {platform.platform()}",
        f"numpy: {numpy.__version__}",
        f"pandas: {pd.__version__}",
        f"scipy: {scipy.__version__}",
        f"statsmodels: {statsmodels.__version__}",
        f"pingouin: {pingouin.__version__}",
        f"matplotlib: {matplotlib.__version__}",
        f"seaborn: {seaborn.__version__}",
        f"RNG_SEED: {RNG_SEED}",
        f"N_BOOT: {N_BOOT}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Core-edge subject-level effects table (default: packaged subset)")
    parser.add_argument("--contrast", default="L7gtL2", choices=CONTRASTS,
                        help="Primary load contrast (default: L7gtL2)")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("Target-type comparison | contrast=%s | n_boot=%d", args.contrast, N_BOOT)
    logger.info("data=%s", args.data)

    g, all_d = load_data(args.data, args.contrast)
    res = target_comparison(g, args.contrast)
    sens = target_comparison_sensitivity(all_d)
    summ = make_summary(res["primary"], res["followup"], args.contrast)
    plot_target_comparison(res, args.contrast)

    (HERE / "session_info.txt").write_text(session_info())
    logger.info("Sensitivity:\n%s", sens.to_string(index=False))
    logger.info("Summary:\n%s", summ.to_string(index=False))
    logger.info("Done. Tables: %s | Figures: %s", TABLES, FIGURES)


if __name__ == "__main__":
    main()
