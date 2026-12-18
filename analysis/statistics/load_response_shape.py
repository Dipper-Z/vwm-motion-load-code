#!/usr/bin/env python
"""Three-load target trajectories and same-ROI GLM/gPPI alignment.

New work is limited to group-level summaries/tests of precomputed estimates and ROI-means
read from precomputed first-level GLM beta images. No first-level GLM/gPPI is refitted.

Primary inferential question
----------------------------
In the group-level target-type model: load (3) x motion (2) x target type (2).
After within-seed V5/MT+ minus lsOccG subtraction: load (3) x motion (2).
The primary test is a one-sample Hotelling T2 on each participant's two adjacent
changes in dynamic-minus-static target difference: [4-2, 7-4]. Thus F(2,53)
uses all three loads and does not assume sphericity. Pairwise steps are follow-ups.
"""
from __future__ import annotations

import hashlib
import json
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
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
GLM = HERE.parents[2]
MANUSCRIPT = HERE.parents[1]
GPPI_PATH = GLM / "VWM_block_gPPI_literature_screen_20261010/04_group/subject_run_effects.tsv"
ROI_PATH = GLM / "VWM_block_gPPI_literature_screen_20261010/02_roi_qc/ROI_masks.tsv"
COHORT_PATH = GLM / "target_spm_glm/derivatives/cohort_60sl.tsv"
BETA_ROOT = GLM / "target_spm_glm/derivatives/python_runwise_fwe05_v2/firstlevel"
OLD_TARGET_DIFF = MANUSCRIPT / "analysis/context_pathway_20261021/tables/target_diff_subject_values_L7gtL2.tsv"
OLD_STEP_STATS = MANUSCRIPT / "analysis/context_pathway_20261021/tables/target_comparison_sensitivity.tsv"

ROIS = ["L_A7c", "R_A7c", "L_A7ip", "R_A7ip",
        "L_lsOccG", "R_lsOccG", "L_V5-MTplus", "R_V5-MTplus"]
SEEDS = ROIS[:4]
TARGETS = ROIS[4:]
CELLS = {"run-1": "static_missing", "run-2": "static_shape",
         "run-3": "dynamic_missing", "run-4": "dynamic_shape"}
LOADS = [2, 4, 7]
BLUE, ORANGE, INK, GREY, GRID = "#0072B2", "#D55E00", "#1F2A33", "#8D969E", "#EDF0F3"
MOTION_COLOR = {"static": BLUE, "dynamic": ORANGE}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
    "xtick.major.size": 2.5, "ytick.major.size": 0,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "legend.frameon": False, "savefig.facecolor": "white",
})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_table(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TABLES / name, sep="\t", index=False)


def summary(df: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    out = df.groupby(keys, as_index=False)[value].agg(n="count", mean="mean", sd="std")
    out["se"] = out.sd / np.sqrt(out.n)
    margin = stats.t.ppf(.975, out.n - 1) * out.se
    out["ci_low"] = out["mean"] - margin
    out["ci_high"] = out["mean"] + margin
    return out


def one_sample(x: pd.Series | np.ndarray) -> dict:
    x = np.asarray(x, float)
    assert len(x) == 55 and np.isfinite(x).all()
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    se = sd / np.sqrt(n)
    t, p = stats.ttest_1samp(x, 0)
    margin = stats.t.ppf(.975, n - 1) * se
    return dict(n=n, mean=mean, sd=sd, se=se, t=t, p=p, dz=mean / sd,
                ci_low=mean - margin, ci_high=mean + margin)


def hotelling_three_load(wide: pd.DataFrame) -> dict:
    """Omnibus load effect from a subject x [2,4,7] wide table."""
    wide = wide.loc[:, LOADS]
    assert wide.shape == (55, 3) and np.isfinite(wide.to_numpy()).all()
    delta = np.column_stack([wide[4] - wide[2], wide[7] - wide[4]])
    n = len(delta)
    mean = delta.mean(axis=0)
    covariance = np.cov(delta, rowvar=False, ddof=1)
    t2 = n * mean @ np.linalg.solve(covariance, mean)
    f = (n - 2) * t2 / (2 * (n - 1))
    return dict(n=n, T2=t2, F=f, df1=2, df2=n - 2,
                p=stats.f.sf(f, 2, n - 2),
                mean_L4_L2=mean[0], mean_L7_L4=mean[1],
                cov_L4_L2=covariance[0, 0], cov_L7_L4=covariance[1, 1],
                cov_cross=covariance[0, 1])


def bh(p: pd.Series) -> np.ndarray:
    return stats.false_discovery_control(p.to_numpy(float), method="bh")


def load_gppi() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g = pd.read_csv(GPPI_PATH, sep="\t")
    g = g[g.contrast.isin([f"PPI_load{x}" for x in LOADS])
          & g.seed.isin(SEEDS) & g.target.isin(TARGETS)].copy()
    g["load"] = g.contrast.str.replace("PPI_load", "", regex=False).astype(int)
    g["motion"] = np.where(g.cell.str.startswith("dynamic"), "dynamic", "static")
    g["requirement"] = np.where(g.cell.str.contains("missing"), "missing", "shape")
    g["target_type"] = np.where(g.target.str.contains("V5-MTplus"), "V5/MT+", "lsOccG")
    g["target_hemi"] = g.target.str[0]
    assert len(g) == 55 * 4 * 3 * 16
    assert not g.duplicated(["subject", "cell", "load", "edge_id"]).any()
    assert np.isfinite(g.effect).all()

    # Equal weighting: requirement cells and bilateral targets within each seed.
    seed_target = (g.groupby(["subject", "seed", "motion", "load", "target_type"],
                             as_index=False).effect.mean())
    assert len(seed_target) == 55 * 4 * 2 * 3 * 2
    save_table(seed_target, "subject_gPPI_seed_target_profiles.tsv")

    # Overall target curves average the same four seeds within participant.
    target = (seed_target.groupby(["subject", "motion", "load", "target_type"],
                                  as_index=False).effect.mean())
    assert len(target) == 55 * 2 * 3 * 2
    save_table(target, "subject_gPPI_target_profiles.tsv")
    save_table(summary(target, ["target_type", "motion", "load"], "effect"),
               "gPPI_target_profile_summary.tsv")

    seed_diff = seed_target.pivot(index=["subject", "seed", "motion", "load"],
                                  columns="target_type", values="effect").reset_index()
    seed_diff["target_diff"] = seed_diff["V5/MT+"] - seed_diff["lsOccG"]
    assert len(seed_diff) == 55 * 4 * 2 * 3
    save_table(seed_diff, "subject_target_diff_by_seed.tsv")

    primary = (seed_diff.groupby(["subject", "motion", "load"], as_index=False)
               .target_diff.mean())
    assert len(primary) == 55 * 2 * 3
    save_table(primary, "subject_target_diff_primary.tsv")
    save_table(summary(primary, ["motion", "load"], "target_diff"),
               "target_diff_profile_summary.tsv")
    return g, seed_diff, primary


def extract_full_roi_glm() -> pd.DataFrame:
    """Read precomputed PSC betas using exactly the gPPI full-parcel masks."""
    cohort = pd.read_csv(COHORT_PATH, sep="\t")
    included = cohort.include.astype(str).str.lower().isin(["1", "true"])
    subjects = cohort.loc[included, "subject"].tolist()
    assert len(subjects) == len(set(subjects)) == 55
    roi_table = pd.read_csv(ROI_PATH, sep="\t").set_index("roi_id").loc[ROIS].reset_index()

    masks: dict[str, np.ndarray] = {}
    mask_counts = {}
    reference = None
    for r in roi_table.itertuples():
        img = nib.load(r.mask)
        data = img.get_fdata(dtype=np.float32) > 0
        if reference is None:
            reference = nib.load(BETA_ROOT / subjects[0] / "run-1/beta_load2_effect_size.nii.gz")
        assert img.shape == reference.shape, (r.roi_id, img.shape, reference.shape)
        assert np.allclose(img.affine, reference.affine, atol=1e-5), r.roi_id
        assert data.any(), r.roi_id
        masks[r.roi_id] = data
        mask_counts[r.roi_id] = int(data.sum())

    rows = []
    source_files = []
    for subject in subjects:
        for run, cell in CELLS.items():
            folder = BETA_ROOT / subject / run
            rest_path = folder / "beta_rest_effect_size.nii.gz"
            rest_img = nib.load(rest_path)
            assert rest_img.shape == reference.shape
            assert np.allclose(rest_img.affine, reference.affine, atol=1e-5)
            rest = rest_img.get_fdata(dtype=np.float32)
            source_files.append(rest_path)
            for load in LOADS:
                path = folder / f"beta_load{load}_effect_size.nii.gz"
                img = nib.load(path)
                assert img.shape == reference.shape
                assert np.allclose(img.affine, reference.affine, atol=1e-5)
                response = img.get_fdata(dtype=np.float32) - rest
                source_files.append(path)
                for roi in ROIS:
                    values = response[masks[roi]]
                    assert np.isfinite(values).all(), (subject, run, load, roi)
                    rows.append(dict(subject=subject, run=run, cell=cell, load=load,
                                     roi_id=roi, task_minus_rest_PSC=float(values.mean()),
                                     n_mask_voxels=mask_counts[roi]))
    out = pd.DataFrame(rows)
    assert len(out) == 55 * 4 * 3 * 8
    assert not out.duplicated(["subject", "run", "load", "roi_id"]).any()
    save_table(out, "subject_GLM_fullROI_run_estimates.tsv")
    pd.DataFrame([dict(path=str(p), sha256=sha256(p)) for p in source_files]).to_csv(
        TABLES / "GLM_beta_input_manifest.tsv", sep="\t", index=False)
    return out


def align_glm(glm: pd.DataFrame) -> pd.DataFrame:
    glm["motion"] = np.where(glm.cell.str.startswith("dynamic"), "dynamic", "static")
    glm["target_type"] = np.select(
        [glm.roi_id.str.contains("V5-MTplus"), glm.roi_id.str.contains("lsOccG")],
        ["V5/MT+", "lsOccG"], default="seed")
    save_table(summary(glm, ["roi_id", "motion", "load"], "task_minus_rest_PSC"),
               "GLM_fullROI_profile_summary.tsv")

    target = (glm[glm.target_type.ne("seed")]
              .groupby(["subject", "motion", "load", "target_type"], as_index=False)
              .task_minus_rest_PSC.mean())
    assert len(target) == 55 * 2 * 3 * 2
    save_table(target, "subject_GLM_target_profiles.tsv")
    save_table(summary(target, ["target_type", "motion", "load"], "task_minus_rest_PSC"),
               "GLM_target_profile_summary.tsv")
    return target


def inferential_models(seed_diff: pd.DataFrame, primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Dynamic-static target difference at each load; averaging seeds matches prior H1b.
    motion = primary.pivot(index=["subject", "load"], columns="motion", values="target_diff").reset_index()
    motion["motion_modulation"] = motion.dynamic - motion.static
    save_table(motion, "subject_motion_modulation_by_load.tsv")
    motion_wide = motion.pivot(index="subject", columns="load", values="motion_modulation")
    primary_interaction = hotelling_three_load(motion_wide)
    primary_interaction.update(
        test="load_x_motion_on_target_diff",
        group_level_term="load_x_motion_x_target_type",
        role="PRIMARY_three_load_omnibus",
        interpretation="Does motion amplification of V5/MT+ minus lsOccG vary across loads 2,4,7?")

    # Target-by-load is secondary because the core network was defined using load 7-2.
    mean_motion = primary.groupby(["subject", "load"], as_index=False).target_diff.mean()
    target_load = hotelling_three_load(mean_motion.pivot(index="subject", columns="load", values="target_diff"))
    target_load.update(test="load_on_target_diff", group_level_term="load_x_target_type",
                       role="SECONDARY_selection_dependent",
                       interpretation="Does the V5/MT+ minus lsOccG difference vary across loads?")
    omnibus = pd.DataFrame([primary_interaction, target_load])
    save_table(omnibus, "omnibus_three_load_tests.tsv")

    # Independent conventional RM-ANOVA parameterization; retained for checking, not a second claim.
    aov = pg.rm_anova(data=primary, dv="target_diff", within=["load", "motion"],
                      subject="subject", detailed=True, correction=True)
    aov.insert(0, "role", "computational_crosscheck_not_separate_claim")
    save_table(aov, "rm_anova_computational_crosscheck.tsv")

    # Per-seed omnibus consistency, four follow-up tests in one BH family.
    seed_rows = []
    for seed in SEEDS:
        s = seed_diff[seed_diff.seed.eq(seed)]
        m = s.pivot(index=["subject", "load"], columns="motion", values="target_diff").reset_index()
        m["motion_modulation"] = m.dynamic - m.static
        w = m.pivot(index="subject", columns="load", values="motion_modulation")
        seed_rows.append(dict(seed=seed, role="FOLLOWUP_per_seed", **hotelling_three_load(w)))
    seed_omnibus = pd.DataFrame(seed_rows)
    seed_omnibus["q4"] = bh(seed_omnibus.p)
    save_table(seed_omnibus, "seed_omnibus_followup.tsv")

    # Decompose the omnibus into the three already-established load steps.
    rows = []
    for hi, lo in [(4, 2), (7, 4), (7, 2)]:
        td = primary.pivot(index=["subject", "motion"], columns="load", values="target_diff").reset_index()
        td["load_effect"] = td[hi] - td[lo]
        target_effect = td.groupby("subject").load_effect.mean()
        mod = td.pivot(index="subject", columns="motion", values="load_effect")
        motion_effect = mod.dynamic - mod.static
        rows.append(dict(contrast=f"{hi}-{lo}", test="target_effect",
                         role="FOLLOWUP_selection_dependent", **one_sample(target_effect)))
        rows.append(dict(contrast=f"{hi}-{lo}", test="motion_modulation",
                         role="FOLLOWUP_of_primary_omnibus", **one_sample(motion_effect)))
    follow = pd.DataFrame(rows)
    follow["q3_within_test"] = np.nan
    for test in follow.test.unique():
        ix = follow.index[follow.test.eq(test)]
        follow.loc[ix, "q3_within_test"] = bh(follow.loc[ix, "p"])
    save_table(follow, "load_step_followup.tsv")
    return omnibus, follow


def verify_reproduction(seed_diff: pd.DataFrame, follow: pd.DataFrame) -> dict:
    old = pd.read_csv(OLD_TARGET_DIFF, sep="\t")
    new72 = seed_diff.pivot(index=["subject", "seed", "motion"], columns="load", values="target_diff").reset_index()
    new72["target_diff"] = new72[7] - new72[2]
    chk = old.merge(new72[["subject", "seed", "motion", "target_diff"]],
                    on=["subject", "seed", "motion"], suffixes=("_old", "_new"), validate="one_to_one")
    max_target_diff_error = float(np.max(np.abs(chk.target_diff_old - chk.target_diff_new)))

    old_steps = pd.read_csv(OLD_STEP_STATS, sep="\t")
    old_steps = old_steps[old_steps.sensitivity.eq("load_step")]
    comparisons = []
    for r in old_steps.itertuples():
        step = r.contrast.replace("L", "").replace("gt", "-")
        # Explicit mapping avoids string-format ambiguity (L7gtL2 -> 7-2).
        step = {"L7gtL2": "7-2", "L7gtL4": "7-4", "L4gtL2": "4-2"}[r.contrast]
        new_target = follow[(follow.contrast.eq(step)) & follow.test.eq("target_effect")].iloc[0]
        new_motion = follow[(follow.contrast.eq(step)) & follow.test.eq("motion_modulation")].iloc[0]
        comparisons.append(dict(contrast=step,
            target_mean_abs_error=abs(new_target["mean"] - r.target_effect_mean),
            target_t_abs_error=abs(new_target.t - r.target_effect_t),
            target_p_abs_error=abs(new_target.p - r.target_effect_p),
            motion_t_squared_vs_F_abs_error=abs(new_motion.t ** 2 - r.motion_F),
            motion_p_abs_error=abs(new_motion.p - r.motion_p)))
    comp = pd.DataFrame(comparisons)
    # The old table does not retain motion means; motion t^2=F and p provide exact checks.
    save_table(comp, "reproduction_checks.tsv")
    checks = {
        "target_diff_7minus2_max_abs_error": max_target_diff_error,
        "target_step_mean_max_abs_error": float(comp.target_mean_abs_error.max()),
        "target_step_t_max_abs_error": float(comp.target_t_abs_error.max()),
        "target_step_p_max_abs_error": float(comp.target_p_abs_error.max()),
        "motion_step_t_squared_vs_F_max_abs_error": float(comp.motion_t_squared_vs_F_abs_error.max()),
        "motion_step_p_max_abs_error": float(comp.motion_p_abs_error.max()),
    }
    checks["all_reproduction_checks_pass"] = bool(
        max_target_diff_error < 1e-12 and comp.target_mean_abs_error.max() < 1e-12
        and comp.target_t_abs_error.max() < 1e-10 and comp.target_p_abs_error.max() < 1e-12
        and comp.motion_t_squared_vs_F_abs_error.max() < 1e-9 and comp.motion_p_abs_error.max() < 1e-12)
    assert checks["all_reproduction_checks_pass"], checks
    return checks


def style_axis(ax, ylabel: str, ylim: tuple[float, float] | None = None) -> None:
    ax.set(xlim=(1.3, 7.7), xticks=LOADS, xlabel="Memory load", ylabel=ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.axhline(0, color="#C3CAD1", lw=.55, zorder=0)
    ax.grid(axis="y", color=GRID, lw=.5, zorder=-2)


def shared_limits(df: pd.DataFrame, pad=.12) -> tuple[float, float]:
    lo = (df["mean"] - df.se).min()
    hi = (df["mean"] + df.se).max()
    span = hi - lo
    return min(0, lo) - pad * span, max(0, hi) + pad * span


def plot_profile(ax, data: pd.DataFrame, value: str, label=False) -> None:
    for motion in ["static", "dynamic"]:
        d = data[data.motion.eq(motion)].set_index("load").loc[LOADS]
        ax.errorbar(LOADS, d["mean"], yerr=d.se, color=MOTION_COLOR[motion],
                    marker="o", ms=3.6, lw=1.25, capsize=2.2,
                    label=motion.capitalize() if label else None, zorder=3)


def save_figure(fig, name: str) -> None:
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=450, facecolor="white")
    plt.close(fig)


def make_figures(gppi_target: pd.DataFrame, glm_target: pd.DataFrame,
                 primary: pd.DataFrame, omnibus: pd.DataFrame) -> None:
    gp = pd.read_csv(TABLES / "gPPI_target_profile_summary.tsv", sep="\t")
    td = pd.read_csv(TABLES / "target_diff_profile_summary.tsv", sep="\t")
    gl = pd.read_csv(TABLES / "GLM_target_profile_summary.tsv", sep="\t")
    key = omnibus[omnibus.role.eq("PRIMARY_three_load_omnibus")].iloc[0]

    fig = plt.figure(figsize=(183 / 25.4, 66 / 25.4), facecolor="white")
    raw_lim = shared_limits(gp)
    for k, target_type in enumerate(["V5/MT+", "lsOccG"]):
        ax = fig.add_axes([.075 + k * .315, .22, .245, .62])
        plot_profile(ax, gp[gp.target_type.eq(target_type)], "effect", label=k == 0)
        style_axis(ax, "gPPI coefficient", raw_lim)
        ax.set_title(target_type, loc="left", fontweight="bold", pad=7)
        fig.text(.020 + k * .315, .95, chr(97 + k), fontsize=9, fontweight="bold", va="top")
        if k == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(0, 1.02), handlelength=1.4)
    ax = fig.add_axes([.705, .22, .245, .62])
    plot_profile(ax, td, "target_diff")
    style_axis(ax, "Target difference")
    ax.set_title("V5/MT+ − lsOccG", loc="left", fontweight="bold", pad=7)
    ptext = f"{key.p:.1e}" if key.p < .001 else f"{key.p:.3f}".lstrip("0")
    ax.text(.03, .98, f"Load × motion\n$F$(2, 53) = {key.F:.2f}, $p$ = {ptext}",
            transform=ax.transAxes, va="top", fontsize=6.3, color=GREY, linespacing=1.4)
    fig.text(.650, .95, "c", fontsize=9, fontweight="bold", va="top")
    fig.text(.5, .055,
             "N = 55 · bilateral targets, four parietal seeds and two judgement requirements equally weighted within participant · mean ± between-participant SEM",
             ha="center", fontsize=6.2, color=GREY)
    save_figure(fig, "fig01_three_load_gPPI_target_trajectories")

    # Same four full-parcel occipital targets in both modalities; units remain distinct.
    fig = plt.figure(figsize=(150 / 25.4, 116 / 25.4), facecolor="white")
    glm_lim = shared_limits(gl)
    gppi_lim = shared_limits(gp)
    for row, target_type in enumerate(["V5/MT+", "lsOccG"]):
        for col, (d, value, modality, ylab, ylim) in enumerate([
                (gl, "task_minus_rest_PSC", "GLM activation", "PSC vs rest", glm_lim),
                (gp, "effect", "gPPI coupling", "gPPI coefficient", gppi_lim)]):
            ax = fig.add_axes([.115 + col * .465, .575 - row * .445, .355, .305])
            plot_profile(ax, d[d.target_type.eq(target_type)], value, label=row == 0)
            style_axis(ax, ylab, ylim)
            ax.set_title(f"{target_type} · {modality}", loc="left", fontweight="bold", pad=6)
            if row == 0 and col == 0:
                ax.legend(loc="upper left", bbox_to_anchor=(0, 1.03), handlelength=1.4)
            fig.text(.025 + col * .465, .955 - row * .445, chr(97 + row * 2 + col),
                     fontsize=9, fontweight="bold", va="top")
    fig.text(.5, .025,
             "Same full-parcel base Brainnetome masks; gPPI retains its run-wise valid-voxel QC · N = 55 · mean ± between-participant SEM\n"
             "GLM and gPPI use different units; ROI curves are descriptive and do not add independent activation or cross-metric inference",
             ha="center", va="bottom", fontsize=6.1, color=GREY, linespacing=1.45)
    save_figure(fig, "fig02_same_fullROI_GLM_gPPI_profiles")


def main() -> None:
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    _, seed_diff, primary = load_gppi()
    gppi_target = pd.read_csv(TABLES / "subject_gPPI_target_profiles.tsv", sep="\t")
    glm = extract_full_roi_glm()
    glm_target = align_glm(glm)
    omnibus, follow = inferential_models(seed_diff, primary)
    reproduction = verify_reproduction(seed_diff, follow)
    make_figures(gppi_target, glm_target, primary, omnibus)

    key = omnibus[omnibus.role.eq("PRIMARY_three_load_omnibus")].iloc[0]
    provenance = {
        "analysis": "three-load target trajectories and same-full-ROI GLM/gPPI profiles",
        "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_VERIFIED",
        "n_subjects": 55,
        "loads": LOADS,
        "task_weights": "equal requirement cells, bilateral targets and four seeds within participant as applicable",
        "primary_test": key.to_dict(),
        "glm_refitted": False,
        "gppi_refitted": False,
        "glm_new_computation": "ROI means from precomputed beta_load PSC minus beta_rest PSC using full gPPI masks",
        "gppi_new_computation": "group-level target differences, Hotelling omnibus tests and descriptive curves only",
        "roi_spatial_range": "same full-parcel base Brainnetome masks for GLM and gPPI; no activation clipping; gPPI retains its original run-wise brain-mask and finite/nonzero-variance voxel QC",
        "glm_roi_inference": "descriptive; no new ROI p values and no independent activation claim",
        "selection_boundary": "target-by-load remains selection-dependent; motion modulation was not used to select core edges",
        "reproduction_checks": reproduction,
        "inputs": [
            dict(path=str(p), sha256=sha256(p)) for p in
            [GPPI_PATH, ROI_PATH, COHORT_PATH, OLD_TARGET_DIFF, OLD_STEP_STATS, Path(__file__)]
        ],
        "beta_input_manifest": str(TABLES / "GLM_beta_input_manifest.tsv"),
        "figures": [str(p) for p in sorted(FIGURES.glob("*.pdf"))],
    }
    (HERE / "PROVENANCE.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    print(json.dumps({"status": provenance["status"], "primary": key.to_dict(),
                      "reproduction": reproduction}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
