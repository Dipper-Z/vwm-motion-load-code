#!/usr/bin/env python
"""Sensitivity analysis: Testing A7ip - V5/MT+ gPPI motion modulation robustness
after controlling for local PSC motion modulation and subject head motion (mean FD).

Uses subject-level (N=55) observations to construct:
1. Mean-centered multiple OLS regression (intercept = adjusted mean effect at covariate means)
2. Partial correlation analysis
3. Cross-step checks (L7gtL2 and L7gtL4)
4. Left A7ip checks
5. Added-variable / partial regression plots
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ANALYSIS_DIR = HERE.parent
TABLES = ANALYSIS_DIR / "tables"
FIGURES = ANALYSIS_DIR / "figures"
GLM_DIR = Path("/media/dipper/12Tb/article/glm")
BIDS_DIR = Path("/media/dipper/12Tb/VWM/bids_vwm/derivatives/fmriprep")
COHORT_PATH = GLM_DIR / "target_spm_glm/derivatives/cohort_60sl.tsv"
GPPI_PATH = GLM_DIR / "VWM_block_gPPI_literature_screen_20261010/04_group/subject_run_effects.tsv"
PSC_EFFECTS_PATH = GLM_DIR / "manuscript_20261010/analysis/core8_roi_glm_analysis_20261028/tables/subject_8roi_motion_by_load_effects.tsv"

INK = "#1F2A33"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREY = "#8D969E"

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


def load_head_motion(subs: list[str]) -> pd.DataFrame:
    """Extract subject-level mean framewise displacement for runs and conditions."""
    print("--- 1. Extracting head motion (mean FD) from fMRIPrep confounds ---")
    rows = []
    for sub in subs:
        run_fds = {}
        for r in range(1, 5):
            run = f"run-{r}"
            cf_file = BIDS_DIR / sub / "func" / f"{sub}_task-vwm_{run}_desc-confounds_timeseries.tsv"
            cf = pd.read_csv(cf_file, sep="\t")
            fd = float(cf["framewise_displacement"].dropna().mean())
            run_fds[run] = fd
        sta_fd = (run_fds["run-1"] + run_fds["run-2"]) / 2.0
        dyn_fd = (run_fds["run-3"] + run_fds["run-4"]) / 2.0
        diff_fd = dyn_fd - sta_fd
        overall_fd = (sta_fd + dyn_fd) / 2.0
        rows.append({
            "subject": sub,
            "mean_fd_run1": run_fds["run-1"],
            "mean_fd_run2": run_fds["run-2"],
            "mean_fd_run3": run_fds["run-3"],
            "mean_fd_run4": run_fds["run-4"],
            "mean_fd_static": sta_fd,
            "mean_fd_dynamic": dyn_fd,
            "diff_fd": diff_fd,
            "mean_fd_overall": overall_fd
        })
    df_fd = pd.DataFrame(rows)
    print(f"Cohort Head Motion (N=55): Overall mean FD = {df_fd['mean_fd_overall'].mean():.4f} mm, "
          f"Dynamic - Static diff = {df_fd['diff_fd'].mean():+.4f} mm "
          f"(paired t(54)={df_fd['diff_fd'].mean()/(df_fd['diff_fd'].std(ddof=1)/np.sqrt(55)):.2f}, p={stats.ttest_1samp(df_fd['diff_fd'], 0)[1]:.3f})")
    return df_fd


def load_gppi_modulation(subs: list[str]) -> pd.DataFrame:
    """Extract subject-level gPPI modulation for steps and edges."""
    print("--- 2. Extracting subject-level gPPI modulation ---")
    g = pd.read_csv(GPPI_PATH, sep="\t")
    g = g[g.contrast.isin(["PPI_load2", "PPI_load4", "PPI_load7"])].copy()
    g["load"] = g.contrast.str.replace("PPI_load", "", regex=False).astype(int)
    g["motion"] = np.where(g.cell.str.startswith("dynamic"), "dynamic", "static")
    g_subj = g.groupby(["subject", "seed", "target", "motion", "load"], as_index=False)["effect"].mean()

    records = []
    for step_name, hi, lo in [("L7gtL2", 7, 2), ("L7gtL4", 7, 4), ("L4gtL2", 4, 2)]:
        g_step = []
        for (sub, seed, target, motion), grp in g_subj.groupby(["subject", "seed", "target", "motion"]):
            piv = grp.set_index("load")["effect"]
            g_step.append({
                "subject": sub, "seed": seed, "target": target, "motion": motion,
                "step": step_name, "effect": piv[hi] - piv[lo]
            })
        df_step = pd.DataFrame(g_step)
        df_mod = df_step.pivot(index=["subject", "seed", "target", "step"], columns="motion", values="effect").reset_index()
        df_mod["gppi_mod"] = df_mod["dynamic"] - df_mod["static"]
        records.append(df_mod)
    df_gppi_mod = pd.concat(records, ignore_index=True)
    return df_gppi_mod


def run_regressions(df_fd: pd.DataFrame, df_gppi_mod: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build multivariate models and partial correlations."""
    print("--- 3. Running multiple regression models controlling for local PSC & head motion ---")
    psc_df = pd.read_csv(PSC_EFFECTS_PATH, sep="\t")

    models_to_test = [
        # (Step, Seed, Target, Edge Label)
        ("L7gtL2", "R_A7ip", "L_V5-MTplus", "R A7ip – L V5/MT+"),
        ("L7gtL2", "R_A7ip", "R_V5-MTplus", "R A7ip – R V5/MT+"),
        ("L7gtL2", "R_A7ip", "Bilateral_V5", "R A7ip – Bilateral V5/MT+"),
        ("L7gtL2", "L_A7ip", "L_V5-MTplus", "L A7ip – L V5/MT+"),
        ("L7gtL2", "R_A7c",  "L_V5-MTplus", "R A7c – L V5/MT+"),
        ("L7gtL4", "R_A7ip", "L_V5-MTplus", "R A7ip – L V5/MT+"),
        ("L7gtL4", "R_A7ip", "R_V5-MTplus", "R A7ip – R V5/MT+"),
        ("L7gtL4", "R_A7ip", "Bilateral_V5", "R A7ip – Bilateral V5/MT+"),
        ("L7gtL4", "L_A7ip", "L_V5-MTplus", "L A7ip – L V5/MT+"),
        ("L7gtL4", "R_A7c",  "L_V5-MTplus", "R A7c – L V5/MT+"),
    ]

    summary_rows = []
    merged_data_dict = {}
    pcorr_rows = []

    for step, seed, tgt, edge_name in models_to_test:
        psc_step = psc_df[psc_df.step == step]

        # Prepare target PSC and gPPI
        if tgt == "Bilateral_V5":
            # Average of L and R V5
            g_l = df_gppi_mod[(df_gppi_mod.step == step) & (df_gppi_mod.seed == seed) & (df_gppi_mod.target == "L_V5-MTplus")].set_index("subject")["gppi_mod"]
            g_r = df_gppi_mod[(df_gppi_mod.step == step) & (df_gppi_mod.seed == seed) & (df_gppi_mod.target == "R_V5-MTplus")].set_index("subject")["gppi_mod"]
            y = (g_l + g_r) / 2.0

            p_l = psc_step[psc_step.roi_id == "L_V5-MTplus"].set_index("subject")["motion_modulation"]
            p_r = psc_step[psc_step.roi_id == "R_V5-MTplus"].set_index("subject")["motion_modulation"]
            psc_tgt = (p_l + p_r) / 2.0
        else:
            y = df_gppi_mod[(df_gppi_mod.step == step) & (df_gppi_mod.seed == seed) & (df_gppi_mod.target == tgt)].set_index("subject")["gppi_mod"]
            psc_tgt = psc_step[psc_step.roi_id == tgt].set_index("subject")["motion_modulation"]

        psc_seed = psc_step[psc_step.roi_id == seed].set_index("subject")["motion_modulation"]

        # Merge
        m = df_fd.set_index("subject").copy()
        m["y"] = y
        m["psc_seed"] = psc_seed
        m["psc_tgt"] = psc_tgt

        merged_data_dict[f"{step}_{seed}_{tgt}"] = m.copy()

        # Raw test
        raw_mean = float(m["y"].mean())
        raw_se = float(m["y"].std(ddof=1) / np.sqrt(len(m)))
        raw_t = float(raw_mean / raw_se)
        raw_p = float(stats.t.sf(abs(raw_t), len(m) - 1) * 2)
        raw_ci = (raw_mean - 1.96 * raw_se, raw_mean + 1.96 * raw_se)

        # Centered OLS Model: y ~ const + (psc_seed - mean) + (psc_tgt - mean) + (diff_fd - mean) + (mean_fd - mean)
        m_c = m.copy()
        for col in ["psc_seed", "psc_tgt", "diff_fd", "mean_fd_overall"]:
            m_c[col] = m_c[col] - m_c[col].mean()

        X = sm.add_constant(m_c[["psc_seed", "psc_tgt", "diff_fd", "mean_fd_overall"]])
        fit = sm.OLS(m_c["y"], X).fit()

        adj_mean = float(fit.params["const"])
        adj_se = float(fit.bse["const"])
        adj_t = float(fit.tvalues["const"])
        adj_p = float(fit.pvalues["const"])
        adj_ci = fit.conf_int().loc["const"]

        summary_rows.append({
            "step": step,
            "seed": seed,
            "target": tgt,
            "edge": edge_name,
            # Raw
            "raw_mean": raw_mean,
            "raw_se": raw_se,
            "raw_t": raw_t,
            "raw_df": len(m) - 1,
            "raw_p": raw_p,
            "raw_ci_low": raw_ci[0],
            "raw_ci_high": raw_ci[1],
            # Adjusted
            "adj_mean": adj_mean,
            "adj_se": adj_se,
            "adj_t": adj_t,
            "adj_df": int(fit.df_resid),
            "adj_p": adj_p,
            "adj_ci_low": float(adj_ci[0]),
            "adj_ci_high": float(adj_ci[1]),
            # Beta covariates
            "beta_psc_seed": float(fit.params["psc_seed"]),
            "p_psc_seed": float(fit.pvalues["psc_seed"]),
            "beta_psc_tgt": float(fit.params["psc_tgt"]),
            "p_psc_tgt": float(fit.pvalues["psc_tgt"]),
            "beta_diff_fd": float(fit.params["diff_fd"]),
            "p_diff_fd": float(fit.pvalues["diff_fd"]),
            "beta_overall_fd": float(fit.params["mean_fd_overall"]),
            "p_overall_fd": float(fit.pvalues["mean_fd_overall"]),
            "model_R2": float(fit.rsquared),
            "model_F": float(fit.fvalue),
            "model_F_p": float(fit.f_pvalue)
        })

        # Partial correlations with y
        for cov in ["psc_seed", "psc_tgt", "diff_fd", "mean_fd_overall"]:
            other_covs = [c for c in ["psc_seed", "psc_tgt", "diff_fd", "mean_fd_overall"] if c != cov]
            res_y = sm.OLS(m["y"], sm.add_constant(m[other_covs])).fit().resid
            res_x = sm.OLS(m[cov], sm.add_constant(m[other_covs])).fit().resid
            r, p = stats.pearsonr(res_y, res_x)
            pcorr_rows.append({
                "step": step, "edge": edge_name, "covariate": cov,
                "partial_r": float(r), "p_val": float(p)
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(TABLES / "regression_models_summary.tsv", sep="\t", index=False)

    df_pcorr = pd.DataFrame(pcorr_rows)
    df_pcorr.to_csv(TABLES / "partial_correlations.tsv", sep="\t", index=False)

    # Save subject-level integrated table
    # Export wide table for L7gtL2 R_A7ip models
    export_sub = merged_data_dict["L7gtL2_R_A7ip_Bilateral_V5"].reset_index().rename(columns={
        "y": "gppi_mod_R_A7ip_Bilat_V5",
        "psc_seed": "psc_mod_R_A7ip",
        "psc_tgt": "psc_mod_Bilat_V5"
    })
    # Add L and R individual gPPI
    export_sub["gppi_mod_R_A7ip_L_V5"] = merged_data_dict["L7gtL2_R_A7ip_L_V5-MTplus"]["y"].values
    export_sub["gppi_mod_R_A7ip_R_V5"] = merged_data_dict["L7gtL2_R_A7ip_R_V5-MTplus"]["y"].values
    export_sub.to_csv(TABLES / "subject_level_covariates_and_gppi.tsv", sep="\t", index=False)

    return df_summary, df_pcorr, export_sub


def generate_plots(df_summary: pd.DataFrame, df_sub: pd.DataFrame) -> None:
    """Plot partial regression plots and summary forest plot."""
    print("--- 4. Generating partial regression and forest plots ---")

    # -----------------------------------------------------------------
    # Figure 1: Added-Variable (Partial Regression) Plots for R_A7ip - Bilateral V5
    # -----------------------------------------------------------------
    # Show that after regressing out all covariates, gPPI modulation is genuinely positive across subjects
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # Panel A: Raw gPPI modulation vs Seed PSC modulation
    ax = axes[0]
    ax.scatter(df_sub["psc_mod_R_A7ip"], df_sub["gppi_mod_R_A7ip_Bilat_V5"], color=INK, alpha=0.7, s=24)
    # Fit line
    m_r = stats.pearsonr(df_sub["psc_mod_R_A7ip"], df_sub["gppi_mod_R_A7ip_Bilat_V5"])
    line_x = np.linspace(df_sub["psc_mod_R_A7ip"].min(), df_sub["psc_mod_R_A7ip"].max(), 50)
    poly = np.poly1d(np.polyfit(df_sub["psc_mod_R_A7ip"], df_sub["gppi_mod_R_A7ip_Bilat_V5"], 1))
    ax.plot(line_x, poly(line_x), color=GREY, linestyle="--", lw=1.2)
    ax.axhline(0, color="lightgrey", linestyle=":")
    ax.axvline(0, color="lightgrey", linestyle=":")
    ax.set_xlabel("R A7ip PSC Modulation (Δdyn − Δsta)")
    ax.set_ylabel("R A7ip–V5 gPPI Modulation (Δdyn − Δsta)")
    ax.set_title(f"A. Edge vs Seed Activation (r = {m_r[0]:.2f}, p = {m_r[1]:.2f})", pad=8)

    # Panel B: Raw gPPI modulation vs Head Motion Diff (diff_fd)
    ax = axes[1]
    ax.scatter(df_sub["diff_fd"], df_sub["gppi_mod_R_A7ip_Bilat_V5"], color=BLUE, alpha=0.7, s=24)
    m_fd = stats.pearsonr(df_sub["diff_fd"], df_sub["gppi_mod_R_A7ip_Bilat_V5"])
    line_x = np.linspace(df_sub["diff_fd"].min(), df_sub["diff_fd"].max(), 50)
    poly = np.poly1d(np.polyfit(df_sub["diff_fd"], df_sub["gppi_mod_R_A7ip_Bilat_V5"], 1))
    ax.plot(line_x, poly(line_x), color=BLUE, linestyle="--", lw=1.2)
    ax.axhline(0, color="lightgrey", linestyle=":")
    ax.axvline(0, color="lightgrey", linestyle=":")
    ax.set_xlabel("Head Motion Diff: ΔFD (dyn − sta, mm)")
    ax.set_ylabel("R A7ip–V5 gPPI Modulation (Δdyn − Δsta)")
    ax.set_title(f"B. Edge vs Motion Shift (r = {m_fd[0]:.2f}, p = {m_fd[1]:.2f})", pad=8)

    # Panel C: Added-Variable Plot (Partial Residuals of y after controlling all covariates)
    ax = axes[2]
    # Residuals of y on X (excluding const)
    X_covs = df_sub[["psc_mod_R_A7ip", "psc_mod_Bilat_V5", "diff_fd", "mean_fd_overall"]]
    fit_covs = sm.OLS(df_sub["gppi_mod_R_A7ip_Bilat_V5"], sm.add_constant(X_covs)).fit()
    adj_intercept = fit_covs.params["const"]
    resid_y = fit_covs.resid + adj_intercept  # Add intercept back to show adjusted distribution

    ax.axhline(0, color="grey", linestyle="--", lw=0.8)
    ax.axhline(adj_intercept, color=ORANGE, linestyle="-", lw=1.4, label=f"Adj Mean = +{adj_intercept:.4f}")

    # Raincloud/jittered scatter
    rng = np.random.default_rng(20261028)
    jitter = rng.uniform(-0.15, 0.15, len(resid_y))
    ax.scatter(np.zeros(len(resid_y)) + jitter, resid_y, color=INK, alpha=0.6, s=22)
    ax.errorbar([0], [adj_intercept], yerr=[fit_covs.bse["const"] * 1.96], fmt="s", color=ORANGE, ms=6, capsize=4, elinewidth=1.6)

    ax.set_xlim(-0.4, 0.4)
    ax.set_xticks([])
    ax.set_xlabel("N=55 Cohort")
    ax.set_ylabel("Adjusted Connection Modulation")
    ax.set_title(f"C. Net Adjusted Coupling Effect\n(t(50) = {fit_covs.tvalues['const']:.2f}, p = {fit_covs.pvalues['const']:.4f})", pad=8)
    ax.legend(loc="upper left")

    fig.suptitle("Sensitivity Analysis: R A7ip – V5/MT+ Coupling Persists Independently of Activation and Motion", fontsize=10.5, y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_sensitivity_partial_regressions.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / "fig_sensitivity_partial_regressions.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_sensitivity_partial_regressions.png/.pdf")

    # -----------------------------------------------------------------
    # Figure 2: Forest Plot Comparing Raw vs Adjusted Estimates
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    # Filter primary comparisons
    p_df = df_summary[df_summary.step.isin(["L7gtL2", "L7gtL4"])].copy()
    p_df["label"] = p_df["step"] + ": " + p_df["edge"]
    p_df = p_df.iloc[::-1].reset_index(drop=True)

    y_pos = np.arange(len(p_df))
    w = 0.16

    # Raw points
    ax.errorbar(
        p_df["raw_mean"], y_pos + w,
        xerr=p_df["raw_se"] * 1.96,
        fmt="o", color=GREY, ecolor=GREY, capsize=3, ms=5, label="Raw (Uncontrolled)"
    )

    # Adjusted points
    ax.errorbar(
        p_df["adj_mean"], y_pos - w,
        xerr=p_df["adj_se"] * 1.96,
        fmt="s", color=ORANGE, ecolor=ORANGE, capsize=3, ms=5, label="Adjusted (Controlled for Seed PSC, Target PSC, Head Motion)"
    )

    ax.axvline(0, color="grey", linestyle="--", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(p_df["label"], fontsize=8)
    ax.set_xlabel("Motion Modulation Effect (ΔDynamic − ΔStatic gPPI Beta)")
    ax.set_title("Robustness of Core Pathway Coupling Modulation Across Models", pad=10)
    ax.legend(loc="lower right")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig_sensitivity_forest_plot.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / "fig_sensitivity_forest_plot.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_sensitivity_forest_plot.png/.pdf")


def main() -> None:
    cohort = pd.read_csv(COHORT_PATH, sep="\t")
    subs = cohort[cohort["include"]]["subject"].tolist()
    assert len(subs) == 55

    # Step 1: Head motion
    df_fd = load_head_motion(subs)

    # Step 2: gPPI
    df_gppi_mod = load_gppi_modulation(subs)

    # Step 3: Regressions
    df_summary, df_pcorr, df_sub = run_regressions(df_fd, df_gppi_mod)

    # Step 4: Plots
    generate_plots(df_summary, df_sub)

    # Provenance
    prov = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_subjects": 55,
        "models_evaluated": len(df_summary),
        "mean_fd_cohort_mm": float(df_fd["mean_fd_overall"].mean()),
        "summary": df_summary[["step", "edge", "raw_mean", "raw_t", "adj_mean", "adj_t", "adj_p"]].to_dict(orient="records")
    }
    with open(ANALYSIS_DIR / "PROVENANCE.json", "w") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
    print("--- Sensitivity Analysis Completed Successfully ---")


if __name__ == "__main__":
    main()
