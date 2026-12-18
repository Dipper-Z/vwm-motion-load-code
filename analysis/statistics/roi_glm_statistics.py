#!/usr/bin/env python
"""8 Core ROIs GLM Activation Extraction & Motion x Load Interaction Analysis.

This script extracts percent signal change (PSC) from precomputed first-level GLM continuous
beta maps (Nilearn float32) within 8 core ROIs (Brainnetome full parcels),
calculates subject-level condition averages, tests load x motion interactions
using Hotelling T2 and RM-ANOVA, performs step-wise t-tests with FDR / Holm corrections,
and aligns the results with core gPPI connectivity effects.

No first-level models or gPPI models are refitted.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE.parent
TABLES = ANALYSIS_DIR / "tables"
FIGURES = ANALYSIS_DIR / "figures"
GLM_DIR = Path("/media/dipper/12Tb/article/glm")
MANUSCRIPT_DIR = GLM_DIR / "manuscript_20261010"

# Inputs
COHORT_PATH = GLM_DIR / "target_spm_glm/derivatives/cohort_60sl.tsv"
ROI_PATH = GLM_DIR / "VWM_block_gPPI_literature_screen_20261010/02_roi_qc/ROI_masks.tsv"
BETA_ROOT = GLM_DIR / "target_spm_glm/derivatives/python_runwise_fwe05_v2/firstlevel"
GPPI_EFFECTS_PATH = GLM_DIR / "VWM_block_gPPI_literature_screen_20261010/04_group/subject_run_effects.tsv"

# Prior validation reference
PRIOR_RUNWISE_TSV = MANUSCRIPT_DIR / "analysis/three_load_target_alignment_20261027/tables/subject_GLM_fullROI_run_estimates.tsv"

ROIS = [
    "L_A7c", "R_A7c", "L_A7ip", "R_A7ip",
    "L_lsOccG", "R_lsOccG", "L_V5-MTplus", "R_V5-MTplus"
]
ROI_LABELS = {
    "L_A7c": "L A7c", "R_A7c": "R A7c",
    "L_A7ip": "L A7ip", "R_A7ip": "R A7ip",
    "L_lsOccG": "L lsOccG", "R_lsOccG": "R lsOccG",
    "L_V5-MTplus": "L V5/MT+", "R_V5-MTplus": "R V5/MT+"
}
ROI_TYPES = {
    "L_A7c": "Seed (Parietal)", "R_A7c": "Seed (Parietal)",
    "L_A7ip": "Seed (Parietal)", "R_A7ip": "Seed (Parietal)",
    "L_lsOccG": "Target (Shape)", "R_lsOccG": "Target (Shape)",
    "L_V5-MTplus": "Target (Motion)", "R_V5-MTplus": "Target (Motion)"
}

CELLS = {
    "run-1": "static_missing",
    "run-2": "static_shape",
    "run-3": "dynamic_missing",
    "run-4": "dynamic_shape"
}
LOADS = [2, 4, 7]

# Styling matching publication aesthetic
BLUE = "#0072B2"      # Static
ORANGE = "#D55E00"    # Dynamic
INK = "#1F2A33"
GREY = "#8D969E"
LIGHT_GREY = "#E0E0E0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hotelling_three_load(wide: pd.DataFrame) -> dict:
    """Omnibus load effect from a subject x [2,4,7] wide table.

    wide: DataFrame with index=subject and columns=[2, 4, 7].
    Uses adjacent changes [4-2, 7-4], yielding F(2, 53) without sphericity assumption.
    """
    wide = wide.loc[:, LOADS]
    assert wide.shape == (55, 3) and np.isfinite(wide.to_numpy()).all()
    delta = np.column_stack([wide[4] - wide[2], wide[7] - wide[4]])
    n = len(delta)
    mean = delta.mean(axis=0)
    covariance = np.cov(delta, rowvar=False, ddof=1)
    t2 = n * mean @ np.linalg.solve(covariance, mean)
    f = (n - 2) * t2 / (2 * (n - 1))
    p = stats.f.sf(f, 2, n - 2)
    return {
        "n": n, "T2": float(t2), "F": float(f), "df1": 2, "df2": n - 2,
        "p": float(p),
        "mean_L4_L2": float(mean[0]), "mean_L7_L4": float(mean[1]),
        "cov_L4_L2": float(covariance[0, 0]), "cov_L7_L4": float(covariance[1, 1]),
        "cov_cross": float(covariance[0, 1])
    }


def one_sample_t(x: pd.Series | np.ndarray) -> dict:
    """One-sample t-test against zero with exact 95% CI and Cohen's dz."""
    x = np.asarray(x, float)
    assert len(x) == 55 and np.isfinite(x).all()
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = float(sd / np.sqrt(n))
    t_val, p_val = stats.ttest_1samp(x, 0)
    margin = float(stats.t.ppf(0.975, n - 1) * se)
    dz = float(mean / sd) if sd > 1e-12 else 0.0
    return {
        "n": n, "mean": mean, "sd": sd, "se": se,
        "t": float(t_val), "df": n - 1, "p": float(p_val), "dz": dz,
        "ci_low": mean - margin, "ci_high": mean + margin
    }


def bh_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    return stats.false_discovery_control(np.asarray(p_values, float), method="bh")


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, float)
    cummax = 0.0
    for rank, idx in enumerate(order):
        pval = p[idx] * (m - rank)
        cummax = max(cummax, pval)
        adj[idx] = min(cummax, 1.0)
    return adj


def extract_or_load_runwise(cohort_subs: list[str]) -> pd.DataFrame:
    """Extract PSC from first-level beta maps or cross-validate against prior extraction."""
    print("--- 1. Extracting / Verifying run-wise 8-ROI estimates ---")
    roi_table = pd.read_csv(ROI_PATH, sep="\t").set_index("roi_id").loc[ROIS].reset_index()
    masks: dict[str, np.ndarray] = {}
    mask_counts: dict[str, int] = {}
    reference = None
    for r in roi_table.itertuples():
        img = nib.load(r.mask)
        data = img.get_fdata(dtype=np.float32) > 0
        if reference is None:
            reference = nib.load(BETA_ROOT / cohort_subs[0] / "run-1/beta_load2_effect_size.nii.gz")
        assert img.shape == reference.shape, f"Shape mismatch for {r.roi_id}"
        assert np.allclose(img.affine, reference.affine, atol=1e-5), f"Affine mismatch for {r.roi_id}"
        assert data.any(), f"Empty mask for {r.roi_id}"
        masks[r.roi_id] = data
        mask_counts[r.roi_id] = int(data.sum())

    rows = []
    manifest_rows = []
    for sub in cohort_subs:
        for run, cell in CELLS.items():
            folder = BETA_ROOT / sub / run
            rest_path = folder / "beta_rest_effect_size.nii.gz"
            rest_img = nib.load(rest_path)
            rest = rest_img.get_fdata(dtype=np.float32)
            manifest_rows.append({"subject": sub, "run": run, "type": "rest", "path": str(rest_path)})
            for load in LOADS:
                path = folder / f"beta_load{load}_effect_size.nii.gz"
                img = nib.load(path)
                manifest_rows.append({"subject": sub, "run": run, "type": f"load{load}", "path": str(path)})
                response = img.get_fdata(dtype=np.float32) - rest
                for roi in ROIS:
                    values = response[masks[roi]]
                    assert np.isfinite(values).all(), (sub, run, load, roi)
                    rows.append({
                        "subject": sub,
                        "run": run,
                        "cell": cell,
                        "motion": "dynamic" if cell.startswith("dynamic") else "static",
                        "requirement": "shape" if "shape" in cell else "missing",
                        "load": load,
                        "roi_id": roi,
                        "task_minus_rest_PSC": float(values.mean()),
                        "n_mask_voxels": mask_counts[roi]
                    })
    df_extracted = pd.DataFrame(rows)
    assert len(df_extracted) == 55 * 4 * 3 * 8 == 5280

    # Cross-check against prior precomputed run-wise table if exists
    if PRIOR_RUNWISE_TSV.exists():
        prior_df = pd.read_csv(PRIOR_RUNWISE_TSV, sep="\t")
        merged = pd.merge(
            df_extracted, prior_df,
            on=["subject", "run", "cell", "load", "roi_id"],
            suffixes=("_new", "_prior")
        )
        assert len(merged) == 5280
        max_diff = np.abs(merged["task_minus_rest_PSC_new"] - merged["task_minus_rest_PSC_prior"]).max()
        print(f"Cross-validation against prior 20261027 table: MATCH (max abs diff = {max_diff:.2e})")
        assert max_diff < 1e-6, "Discrepancy with precomputed runwise PSC table!"
    else:
        print("Prior table not found, proceeding with newly extracted table.")

    df_extracted.to_csv(TABLES / "subject_8roi_psc_runwise.tsv", sep="\t", index=False)
    pd.DataFrame(manifest_rows).to_csv(TABLES / "beta_manifest.tsv", sep="\t", index=False)
    return df_extracted


def compute_subject_conditions(df_runwise: pd.DataFrame) -> pd.DataFrame:
    """Average runs across requirement (missing and shape) within motion condition."""
    print("--- 2. Computing subject-level motion x load condition averages ---")
    cond_df = df_runwise.groupby(
        ["subject", "roi_id", "motion", "load"], as_index=False
    )["task_minus_rest_PSC"].mean()
    assert len(cond_df) == 55 * 8 * 2 * 3 == 2640
    cond_df.to_csv(TABLES / "subject_8roi_psc_conditions.tsv", sep="\t", index=False)
    return cond_df


def compute_condition_summary(cond_df: pd.DataFrame) -> pd.DataFrame:
    """Compute group-level summary for each ROI x motion x load."""
    summary_rows = []
    for (roi, motion, load), g in cond_df.groupby(["roi_id", "motion", "load"]):
        vals = g["task_minus_rest_PSC"].to_numpy()
        n = len(vals)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        se = float(sd / np.sqrt(n))
        margin = float(stats.t.ppf(0.975, n - 1) * se)
        summary_rows.append({
            "roi_id": roi,
            "roi_label": ROI_LABELS[roi],
            "roi_type": ROI_TYPES[roi],
            "motion": motion,
            "load": load,
            "n": n,
            "mean_PSC": mean,
            "sd_PSC": sd,
            "se_PSC": se,
            "ci_low": mean - margin,
            "ci_high": mean + margin
        })
    df_summ = pd.DataFrame(summary_rows).sort_values(["roi_id", "motion", "load"])
    df_summ.to_csv(TABLES / "roi8_glm_condition_summary.tsv", sep="\t", index=False)
    return df_summ


def compute_effects_and_stats(cond_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate load effects (7-2, 7-4, 4-2) per motion, motion modulation (interaction), and omnibus tests."""
    print("--- 3. Performing statistical inference (Hotelling T2, RM-ANOVA, Step-wise tests) ---")

    # 3.1 Subject-level load effects and modulation
    subject_effect_rows = []
    for (sub, roi), g in cond_df.groupby(["subject", "roi_id"]):
        wide = g.pivot(index="motion", columns="load", values="task_minus_rest_PSC")
        sta = wide.loc["static"]
        dyn = wide.loc["dynamic"]

        # Steps
        for hi, lo in [(4, 2), (7, 4), (7, 2)]:
            step_name = f"L{hi}gtL{lo}"
            sta_eff = sta[hi] - sta[lo]
            dyn_eff = dyn[hi] - dyn[lo]
            mod_eff = dyn_eff - sta_eff  # interaction: dynamic increment - static increment
            subject_effect_rows.append({
                "subject": sub,
                "roi_id": roi,
                "step": step_name,
                "static_load_effect": float(sta_eff),
                "dynamic_load_effect": float(dyn_eff),
                "motion_modulation": float(mod_eff)
            })
    df_sub_effects = pd.DataFrame(subject_effect_rows)
    df_sub_effects.to_csv(TABLES / "subject_8roi_motion_by_load_effects.tsv", sep="\t", index=False)

    # 3.2 Omnibus tests (Hotelling T2 & RM-ANOVA)
    omnibus_rows = []
    anova_rows = []
    for roi in ROIS:
        sub_roi = cond_df[cond_df.roi_id == roi]
        # Pivot to subject x load for motion modulation
        # First compute modulation at each load
        piv = sub_roi.pivot(index=["subject", "load"], columns="motion", values="task_minus_rest_PSC").reset_index()
        piv["motion_modulation"] = piv["dynamic"] - piv["static"]
        mod_wide = piv.pivot(index="subject", columns="load", values="motion_modulation")

        # Primary Omnibus: Load x Motion Interaction via Hotelling T2 on [4-2, 7-4]
        ht_res = hotelling_three_load(mod_wide)
        omnibus_rows.append({
            "roi_id": roi,
            "roi_label": ROI_LABELS[roi],
            "roi_type": ROI_TYPES[roi],
            "test": "Hotelling_T2_Load_x_Motion",
            "T2": ht_res["T2"],
            "F": ht_res["F"],
            "df1": ht_res["df1"],
            "df2": ht_res["df2"],
            "p": ht_res["p"],
            "mean_mod_L4_L2": ht_res["mean_L4_L2"],
            "mean_mod_L7_L4": ht_res["mean_L7_L4"]
        })

        # RM-ANOVA crosscheck
        aov = pg.rm_anova(
            data=sub_roi,
            dv="task_minus_rest_PSC",
            within=["motion", "load"],
            subject="subject",
            detailed=True,
            correction=True
        )
        for _, r in aov.iterrows():
            anova_rows.append({
                "roi_id": roi,
                "Source": r["Source"],
                "SS": r.get("SS", np.nan),
                "ddof1": r.get("ddof1", np.nan),
                "ddof2": r.get("ddof2", np.nan),
                "MS": r.get("MS", np.nan),
                "F": r.get("F", np.nan),
                "p_unc": r.get("p_unc", r.get("p-unc", np.nan)),
                "p_GG_corr": r.get("p_GG_corr", r.get("p-GG-corr", np.nan)),
                "eps": r.get("eps", np.nan),
                "ng2": r.get("ng2", np.nan)
            })

    df_omnibus = pd.DataFrame(omnibus_rows)
    df_omnibus["q8_FDR"] = bh_fdr(df_omnibus["p"])
    df_omnibus["p_Holm"] = holm_bonferroni(df_omnibus["p"])
    df_omnibus.to_csv(TABLES / "roi8_glm_omnibus_tests.tsv", sep="\t", index=False)

    df_anova = pd.DataFrame(anova_rows)
    df_anova.to_csv(TABLES / "roi8_glm_rm_anova_crosscheck.tsv", sep="\t", index=False)

    # 3.3 Step-wise statistics (L7gtL2, L7gtL4, L4gtL2)
    step_rows = []
    for roi in ROIS:
        roi_effs = df_sub_effects[df_sub_effects.roi_id == roi]
        for step in ["L7gtL2", "L7gtL4", "L4gtL2"]:
            cur = roi_effs[roi_effs.step == step]
            sta_t = one_sample_t(cur["static_load_effect"])
            dyn_t = one_sample_t(cur["dynamic_load_effect"])
            mod_t = one_sample_t(cur["motion_modulation"])

            step_rows.append({
                "roi_id": roi,
                "roi_label": ROI_LABELS[roi],
                "roi_type": ROI_TYPES[roi],
                "step": step,
                # Static effect
                "static_mean": sta_t["mean"],
                "static_se": sta_t["se"],
                "static_t": sta_t["t"],
                "static_p": sta_t["p"],
                "static_dz": sta_t["dz"],
                "static_ci_low": sta_t["ci_low"],
                "static_ci_high": sta_t["ci_high"],
                # Dynamic effect
                "dynamic_mean": dyn_t["mean"],
                "dynamic_se": dyn_t["se"],
                "dynamic_t": dyn_t["t"],
                "dynamic_p": dyn_t["p"],
                "dynamic_dz": dyn_t["dz"],
                "dynamic_ci_low": dyn_t["ci_low"],
                "dynamic_ci_high": dyn_t["ci_high"],
                # Motion modulation (Interaction)
                "interaction_mean": mod_t["mean"],
                "interaction_se": mod_t["se"],
                "interaction_t": mod_t["t"],
                "interaction_p": mod_t["p"],
                "interaction_dz": mod_t["dz"],
                "interaction_ci_low": mod_t["ci_low"],
                "interaction_ci_high": mod_t["ci_high"]
            })
    df_step_stats = pd.DataFrame(step_rows)

    # Apply FDR within each step for the 8 ROIs
    df_step_stats["interaction_q8_FDR"] = np.nan
    df_step_stats["interaction_p_Holm"] = np.nan
    for step in ["L7gtL2", "L7gtL4", "L4gtL2"]:
        idx = df_step_stats.step == step
        df_step_stats.loc[idx, "interaction_q8_FDR"] = bh_fdr(df_step_stats.loc[idx, "interaction_p"])
        df_step_stats.loc[idx, "interaction_p_Holm"] = holm_bonferroni(df_step_stats.loc[idx, "interaction_p"])

    df_step_stats.to_csv(TABLES / "roi8_glm_step_stats.tsv", sep="\t", index=False)
    return df_sub_effects, df_omnibus, df_step_stats


def align_with_gppi(df_step_stats: pd.DataFrame) -> pd.DataFrame:
    """Compare local GLM activation motion modulation with gPPI connectivity modulation."""
    print("--- 4. Aligning GLM local modulation with gPPI long-range modulation ---")
    g = pd.read_csv(GPPI_EFFECTS_PATH, sep="\t")
    # gPPI 16 core edges
    core_seeds = ["L_A7c", "R_A7c", "L_A7ip", "R_A7ip"]
    core_targets = ["L_lsOccG", "R_lsOccG", "L_V5-MTplus", "R_V5-MTplus"]
    g = g[g.contrast.isin(["PPI_load2", "PPI_load4", "PPI_load7"])
          & g.seed.isin(core_seeds) & g.target.isin(core_targets)].copy()
    g["load"] = g.contrast.str.replace("PPI_load", "", regex=False).astype(int)
    g["motion"] = np.where(g.cell.str.startswith("dynamic"), "dynamic", "static")

    # Average requirements (missing and shape)
    g_subj = g.groupby(["subject", "seed", "target", "motion", "load"], as_index=False)["effect"].mean()

    # Calculate step differences per subject
    g_steps = []
    for (sub, seed, target, motion), grp in g_subj.groupby(["subject", "seed", "target", "motion"]):
        piv = grp.set_index("load")["effect"]
        for hi, lo in [(4, 2), (7, 4), (7, 2)]:
            g_steps.append({
                "subject": sub, "seed": seed, "target": target, "motion": motion,
                "step": f"L{hi}gtL{lo}", "effect": piv[hi] - piv[lo]
            })
    g_step_df = pd.DataFrame(g_steps)

    # Calculate motion modulation for each edge
    g_mod = g_step_df.pivot(index=["subject", "seed", "target", "step"], columns="motion", values="effect").reset_index()
    g_mod["motion_modulation"] = g_mod["dynamic"] - g_mod["static"]

    # Group level gPPI modulation
    g_edge_summary = []
    for (seed, target, step), grp in g_mod.groupby(["seed", "target", "step"]):
        t_res = one_sample_t(grp["motion_modulation"])
        g_edge_summary.append({
            "seed": seed,
            "target": target,
            "edge": f"{ROI_LABELS[seed]} – {ROI_LABELS[target]}",
            "step": step,
            "gppi_mod_mean": t_res["mean"],
            "gppi_mod_se": t_res["se"],
            "gppi_mod_t": t_res["t"],
            "gppi_mod_p": t_res["p"],
            "gppi_mod_dz": t_res["dz"],
            "gppi_mod_ci_low": t_res["ci_low"],
            "gppi_mod_ci_high": t_res["ci_high"]
        })
    df_gppi_edges = pd.DataFrame(g_edge_summary)

    # FDR across 16 edges within step
    df_gppi_edges["gppi_q16"] = np.nan
    for step in ["L7gtL2", "L7gtL4", "L4gtL2"]:
        idx = df_gppi_edges.step == step
        df_gppi_edges.loc[idx, "gppi_q16"] = bh_fdr(df_gppi_edges.loc[idx, "gppi_mod_p"])

    df_gppi_edges.to_csv(TABLES / "gppi16_motion_modulation_summary.tsv", sep="\t", index=False)

    # Alignment table focused on primary step L7gtL2
    # Pair each ROI's local modulation with its associated core connections
    glm_l7l2 = df_step_stats[df_step_stats.step == "L7gtL2"].set_index("roi_id")
    gppi_l7l2 = df_gppi_edges[df_gppi_edges.step == "L7gtL2"]

    comparison_rows = []
    # Parietal seeds
    for seed in core_seeds:
        glm_info = glm_l7l2.loc[seed]
        edges = gppi_l7l2[gppi_l7l2.seed == seed]
        for _, ed in edges.iterrows():
            comparison_rows.append({
                "roi_id": seed,
                "roi_label": ROI_LABELS[seed],
                "roi_type": "Parietal Seed",
                "local_glm_mod_mean": glm_info["interaction_mean"],
                "local_glm_mod_se": glm_info["interaction_se"],
                "local_glm_mod_t": glm_info["interaction_t"],
                "local_glm_mod_p": glm_info["interaction_p"],
                "local_glm_mod_q8": glm_info["interaction_q8_FDR"],
                "connected_partner": ROI_LABELS[ed["target"]],
                "partner_type": ROI_TYPES[ed["target"]],
                "edge_label": ed["edge"],
                "gppi_mod_mean": ed["gppi_mod_mean"],
                "gppi_mod_se": ed["gppi_mod_se"],
                "gppi_mod_t": ed["gppi_mod_t"],
                "gppi_mod_p": ed["gppi_mod_p"],
                "gppi_mod_q16": ed["gppi_q16"],
                "dissociation_type": "Opposite Directions" if (glm_info["interaction_mean"] * ed["gppi_mod_mean"] < 0) else "Same Direction"
            })

    # Visual targets
    for target in core_targets:
        glm_info = glm_l7l2.loc[target]
        edges = gppi_l7l2[gppi_l7l2.target == target]
        for _, ed in edges.iterrows():
            comparison_rows.append({
                "roi_id": target,
                "roi_label": ROI_LABELS[target],
                "roi_type": ROI_TYPES[target],
                "local_glm_mod_mean": glm_info["interaction_mean"],
                "local_glm_mod_se": glm_info["interaction_se"],
                "local_glm_mod_t": glm_info["interaction_t"],
                "local_glm_mod_p": glm_info["interaction_p"],
                "local_glm_mod_q8": glm_info["interaction_q8_FDR"],
                "connected_partner": ROI_LABELS[ed["seed"]],
                "partner_type": ROI_TYPES[ed["seed"]],
                "edge_label": ed["edge"],
                "gppi_mod_mean": ed["gppi_mod_mean"],
                "gppi_mod_se": ed["gppi_mod_se"],
                "gppi_mod_t": ed["gppi_mod_t"],
                "gppi_mod_p": ed["gppi_mod_p"],
                "gppi_mod_q16": ed["gppi_q16"],
                "dissociation_type": "Opposite Directions" if (glm_info["interaction_mean"] * ed["gppi_mod_mean"] < 0) else "Same Direction"
            })

    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv(TABLES / "roi8_glm_vs_gppi_comparison_L7gtL2.tsv", sep="\t", index=False)
    return df_comp


def generate_figures(cond_summary: pd.DataFrame, df_step_stats: pd.DataFrame, df_comp: pd.DataFrame) -> None:
    """Generate publication-ready figures."""
    print("--- 5. Plotting figures ---")

    # -------------------------------------------------------------
    # Figure 1: 8 Core ROIs 3-load Activation Trajectories (Static vs Dynamic)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.8), sharex=True, sharey=True)
    axes = axes.flatten()

    # Desired layout order: Seeds on row 1, Targets on row 2
    plot_order = [
        "L_A7c", "R_A7c", "L_A7ip", "R_A7ip",
        "L_lsOccG", "R_lsOccG", "L_V5-MTplus", "R_V5-MTplus"
    ]

    x_pos = np.array([2, 4, 7])
    for ax, roi in zip(axes, plot_order):
        roi_data = cond_summary[cond_summary.roi_id == roi]

        # Static curve
        sta = roi_data[roi_data.motion == "static"].sort_values("load")
        ax.errorbar(
            x_pos - 0.1, sta["mean_PSC"], yerr=sta["se_PSC"],
            fmt="o-", color=BLUE, lw=1.6, ms=4.5, capsize=2.5,
            label="Static"
        )

        # Dynamic curve
        dyn = roi_data[roi_data.motion == "dynamic"].sort_values("load")
        ax.errorbar(
            x_pos + 0.1, dyn["mean_PSC"], yerr=dyn["se_PSC"],
            fmt="s-", color=ORANGE, lw=1.6, ms=4.5, capsize=2.5,
            label="Dynamic"
        )

        # Annotation of Omnibus F & p
        ax.set_title(f"{ROI_LABELS[roi]}\n({ROI_TYPES[roi]})", pad=6)
        ax.set_xticks([2, 4, 7])
        ax.grid(True, linestyle=":", alpha=0.5, color="#D0D4D9")
        ax.axhline(0, color="#555555", lw=0.6, linestyle="--", alpha=0.7)

    for ax in axes[4:]:
        ax.set_xlabel("Memory Load")
    axes[0].set_ylabel("Activation (PSC relative to rest)")
    axes[4].set_ylabel("Activation (PSC relative to rest)")

    # Legend on top right
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.98), ncol=2)
    fig.suptitle("Core 8 ROIs First-Level GLM Activation Across Memory Loads (N=55)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_core8_glm_trajectories.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / "fig_core8_glm_trajectories.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_core8_glm_trajectories.png/.pdf")

    # -------------------------------------------------------------
    # Figure 2: Dissociation of Local GLM Activation Modulation vs gPPI Connectivity Modulation
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.1, 1.3]})

    # Left: Local GLM interaction (Dynamic minus Static load 7-2 effect)
    l7l2_stats = df_step_stats[df_step_stats.step == "L7gtL2"].copy()
    # Order by ROI groups
    l7l2_stats["sort_order"] = [plot_order.index(r) for r in l7l2_stats["roi_id"]]
    l7l2_stats = l7l2_stats.sort_values("sort_order")

    y_pos = np.arange(len(l7l2_stats))
    colors = [
        "#0072B2" if "V5" in r else ("#D55E00" if "lsOccG" in r else "#333333")
        for r in l7l2_stats["roi_id"]
    ]
    ax1.errorbar(
        l7l2_stats["interaction_mean"], y_pos,
        xerr=l7l2_stats["interaction_se"] * 1.96, # 95% CI
        fmt="o", color=INK, ecolor=INK, elinewidth=1.2, capsize=3, ms=5
    )
    ax1.axvline(0, color="grey", linestyle="--", lw=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(l7l2_stats["roi_label"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Local GLM Modulation: Δ Dynamic − Δ Static (PSC)")
    ax1.set_title("A. Local ROI Load Effect Modulation (Load 7−2)", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)

    # Annotate significance
    for i, (_, row) in enumerate(l7l2_stats.iterrows()):
        q = row["interaction_q8_FDR"]
        sig = "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else "n.s."))
        offset = 0.02 if row["interaction_mean"] >= 0 else -0.02
        ha = "left" if row["interaction_mean"] >= 0 else "right"
        ax1.text(row["interaction_mean"] + offset, i, f"q={q:.3f} ({sig})", va="center", ha=ha, fontsize=6.5)

    # Right: gPPI Key Edges Modulation (Load 7-2)
    # Focus on key representative edges showing the double dissociation
    gppi_sub = pd.read_csv(TABLES / "gppi16_motion_modulation_summary.tsv", sep="\t")
    gppi_l7l2 = gppi_sub[gppi_sub.step == "L7gtL2"].copy()

    # Sort: V5 edges first (positive), then lsOccG edges
    gppi_l7l2["target_type"] = np.where(gppi_l7l2.target.str.contains("V5"), "V5/MT+", "lsOccG")
    gppi_l7l2 = gppi_l7l2.sort_values(["target_type", "gppi_mod_mean"], ascending=[False, True])

    y_pos_g = np.arange(len(gppi_l7l2))
    edge_colors = [ORANGE if "V5" in e else BLUE for e in gppi_l7l2["edge"]]

    ax2.errorbar(
        gppi_l7l2["gppi_mod_mean"], y_pos_g,
        xerr=gppi_l7l2["gppi_mod_se"] * 1.96, # 95% CI
        fmt="o", color=INK, ecolor=INK, elinewidth=1.2, capsize=3, ms=4.5
    )
    ax2.axvline(0, color="grey", linestyle="--", lw=0.8)
    ax2.set_yticks(y_pos_g)
    ax2.set_yticklabels(gppi_l7l2["edge"], fontsize=7)
    ax2.invert_yaxis()
    ax2.set_xlabel("gPPI Modulation: Δ Dynamic − Δ Static (PPI Beta)")
    ax2.set_title("B. Core 16 Edges Connectivity Modulation (Load 7−2)", pad=10)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)

    # Annotate gPPI significance
    for i, (_, row) in enumerate(gppi_l7l2.iterrows()):
        q = row["gppi_q16"]
        sig = "*" if q < 0.05 else ""
        offset = 0.015 if row["gppi_mod_mean"] >= 0 else -0.015
        ha = "left" if row["gppi_mod_mean"] >= 0 else "right"
        ax2.text(row["gppi_mod_mean"] + offset, i, f"q={q:.3f}{sig}", va="center", ha=ha, fontsize=6)

    fig.suptitle("Double Dissociation: Local Cortex Recruitment (Negative Interaction) vs Long-Range Coupling (Positive Modulation)", fontsize=10.5, y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_core8_glm_vs_gppi_dissociation.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / "fig_core8_glm_vs_gppi_dissociation.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_core8_glm_vs_gppi_dissociation.png/.pdf")


def main() -> None:
    start_time = time.time()
    cohort_df = pd.read_csv(COHORT_PATH, sep="\t")
    cohort_subs = cohort_df.loc[cohort_df.include, "subject"].tolist()
    assert len(cohort_subs) == 55

    # Step 1: Run-wise extraction
    df_runwise = extract_or_load_runwise(cohort_subs)

    # Step 2: Conditions (Motion x Load)
    cond_df = compute_subject_conditions(df_runwise)
    cond_summary = compute_condition_summary(cond_df)

    # Step 3: Statistics
    df_sub_effects, df_omnibus, df_step_stats = compute_effects_and_stats(cond_df)

    # Step 4: gPPI Alignment
    df_comp = align_with_gppi(df_step_stats)

    # Step 5: Figures
    generate_figures(cond_summary, df_step_stats, df_comp)

    # Provenance record
    elapsed = time.time() - start_time
    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_subjects": 55,
        "rois": ROIS,
        "n_runs_per_subject": 4,
        "n_loads": 3,
        "elapsed_seconds": round(elapsed, 2),
        "input_files": {
            "cohort": str(COHORT_PATH),
            "roi_masks": str(ROI_PATH),
            "gppi_effects": str(GPPI_EFFECTS_PATH)
        },
        "omnibus_hotelling_summary": df_omnibus.to_dict(orient="records")
    }
    with open(ANALYSIS_DIR / "PROVENANCE.json", "w") as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)
    print(f"--- All steps completed in {elapsed:.1f}s. Artifacts written to {ANALYSIS_DIR} ---")


if __name__ == "__main__":
    main()
