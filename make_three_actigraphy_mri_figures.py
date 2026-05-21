from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.patches import Ellipse, Circle, FancyBboxPatch, Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import statsmodels.api as sm


ROOT = Path(r"C:\shared\acc")
OUT = ROOT / "cross_dataset_results"


FIG1_FILES = [
    OUT / "hypothesis_nhanes_pca_loadings.csv",
    OUT / "rest_axis_nhanes_pc2_loadings.csv",
    OUT / "rest_axis_nhanes_external_associations.csv",
    OUT / "capture24_behavior_broad_composites_correlations.csv",
    OUT / "capture24_behavior_broad_composites_anova.csv",
    OUT / "rest_axis_obf_subject_scores.csv",
    OUT / "rest_axis_obf_cohort_summary.csv",
    OUT / "falsification_obf_rest_axis_vs_ra_group_separation.csv",
    OUT / "hypothesis_score_correlation_matrices.csv",
    OUT / "nhanes_phenotypes_applied_to_npj_ds_brain_merged.csv",
    OUT / "hypothesis_projected_scores_npj_ds_brain_merged.csv",
]

FIG2_FILES = [
    OUT / "combined_zscore_ra_curv_subject_table.csv",
    OUT / "falsification_ra_curv_models.csv",
    OUT / "falsification_leave_one_out_ra_curv.csv",
    OUT / "falsification_influence_ra_curv.csv",
    OUT / "falsification_ra_specificity_global_metrics.csv",
    OUT / "hypothesis_scores_vs_global_brain.csv",
    OUT / "hypothesis_joint_pooled_models.csv",
    OUT / "circadian_metrics_vs_global_brain_merged.csv",
    OUT / "hypothesis_projected_scores_npj_ds_brain_merged.csv",
]

FIG3_FILES = [
    OUT / "pooled_ra_vs_roi_meancurv_68_results.csv",
    OUT / "pooled_ra_vs_roi_meancurv_68_fdr_sig.csv",
    OUT / "refined_hypothesis_roi_followup_results.csv",
    OUT / "pooled_core_features_vs_roi_pial68_results.csv",
    OUT / "pooled_core_features_vs_roi_pial68_fdr_sig.csv",
    OUT / "hypothesis_score_correlation_matrices.csv",
    OUT / "pooled_ra_vs_roi_meancurv_68_merged.csv",
]


COL = {
    "ra": "#1b9e77",
    "rest2": "#d95f02",
    "act": "#7570b3",
    "npj": "#1f77b4",
    "ds": "#ff7f0e",
    "pooled": "#222222",
    "gray": "#7f7f7f",
    "lgray": "#d9d9d9",
    "dgray": "#4d4d4d",
    "none": "#d9d9d9",
    "overlap": "#6a3d9a",
}


ROI_ORDER = [
    "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform",
    "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
    "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis",
    "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
    "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
    "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula",
]

BASE_COORDS_LAT = {
    "frontalpole": (0.86, 0.02),
    "rostralmiddlefrontal": (0.64, 0.28),
    "caudalmiddlefrontal": (0.55, 0.16),
    "superiorfrontal": (0.52, 0.56),
    "lateralorbitofrontal": (0.58, -0.26),
    "medialorbitofrontal": (0.44, -0.36),
    "parsorbitalis": (0.50, -0.16),
    "parstriangularis": (0.47, 0.04),
    "parsopercularis": (0.40, -0.01),
    "precentral": (0.31, 0.10),
    "postcentral": (0.15, 0.08),
    "paracentral": (0.18, 0.46),
    "caudalanteriorcingulate": (0.24, 0.18),
    "rostralanteriorcingulate": (0.28, 0.01),
    "insula": (0.28, -0.10),
    "superiorparietal": (-0.03, 0.46),
    "inferiorparietal": (0.00, 0.22),
    "supramarginal": (0.07, 0.10),
    "precuneus": (-0.12, 0.16),
    "posteriorcingulate": (-0.18, 0.06),
    "isthmuscingulate": (-0.28, -0.14),
    "lateraloccipital": (-0.48, 0.18),
    "cuneus": (-0.56, 0.34),
    "lingual": (-0.54, -0.08),
    "pericalcarine": (-0.64, 0.06),
    "bankssts": (-0.08, 0.01),
    "superiortemporal": (-0.01, -0.06),
    "middletemporal": (-0.12, -0.20),
    "inferiortemporal": (-0.16, -0.42),
    "fusiform": (-0.26, -0.46),
    "parahippocampal": (-0.36, -0.56),
    "entorhinal": (-0.30, -0.62),
    "temporalpole": (0.17, -0.28),
    "transversetemporal": (0.11, -0.06),
}

BASE_COORDS_MED = {
    "frontalpole": (0.70, 0.02),
    "rostralmiddlefrontal": (0.55, 0.25),
    "caudalmiddlefrontal": (0.40, 0.18),
    "superiorfrontal": (0.42, 0.54),
    "lateralorbitofrontal": (0.58, -0.24),
    "medialorbitofrontal": (0.34, -0.32),
    "parsorbitalis": (0.48, -0.14),
    "parstriangularis": (0.48, 0.04),
    "parsopercularis": (0.38, -0.02),
    "precentral": (0.22, 0.12),
    "postcentral": (0.04, 0.10),
    "paracentral": (0.04, 0.48),
    "caudalanteriorcingulate": (0.10, 0.18),
    "rostralanteriorcingulate": (0.18, 0.00),
    "insula": (0.20, -0.14),
    "superiorparietal": (-0.18, 0.46),
    "inferiorparietal": (-0.18, 0.18),
    "supramarginal": (-0.09, 0.08),
    "precuneus": (-0.20, 0.20),
    "posteriorcingulate": (-0.22, 0.03),
    "isthmuscingulate": (-0.34, -0.16),
    "lateraloccipital": (-0.52, 0.16),
    "cuneus": (-0.52, 0.34),
    "lingual": (-0.48, -0.10),
    "pericalcarine": (-0.62, 0.04),
    "bankssts": (-0.05, -0.01),
    "superiortemporal": (-0.04, -0.08),
    "middletemporal": (-0.06, -0.24),
    "inferiortemporal": (-0.12, -0.42),
    "fusiform": (-0.22, -0.48),
    "parahippocampal": (-0.28, -0.56),
    "entorhinal": (-0.22, -0.62),
    "temporalpole": (0.02, -0.34),
    "transversetemporal": (0.04, -0.08),
}


def check_files(files: Iterable[Path]) -> None:
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required input files:\n" + "\n".join(missing))


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.8,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def add_panel_letter(ax, letter: str):
    ax.text(-0.12, 1.05, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top", ha="left")


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.2e}"


def fmt_num(x: float) -> str:
    return f"{x:.3f}"


def text_box(ax, text: str, loc: str = "upper left"):
    x = 0.03 if "left" in loc else 0.97
    ha = "left" if "left" in loc else "right"
    y = 0.97 if "upper" in loc else 0.03
    va = "top" if "upper" in loc else "bottom"
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))


def zscore_within(df: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[f"{col}_z"] = out.groupby(by)[col].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    return out


def fit_ols(df: pd.DataFrame, y: str, xcols: list[str]):
    sub = df[[y] + xcols].dropna().copy()
    X = sm.add_constant(sub[xcols], has_constant="add")
    model = sm.OLS(sub[y], X).fit()
    return model, sub


def reg_line_ci(ax, x, y, color, lw=1.8, alpha_fill=0.15):
    sub = pd.DataFrame({"x": x, "y": y}).dropna().sort_values("x")
    X = sm.add_constant(sub["x"], has_constant="add")
    fit = sm.OLS(sub["y"], X).fit()
    xx = np.linspace(sub["x"].min(), sub["x"].max(), 200)
    pred = fit.get_prediction(sm.add_constant(pd.DataFrame({"x": xx}), has_constant="add")).summary_frame()
    ax.plot(xx, pred["mean"], color=color, lw=lw, zorder=3)
    ax.fill_between(xx, pred["mean_ci_lower"].to_numpy(), pred["mean_ci_upper"].to_numpy(), color=color, alpha=alpha_fill, zorder=2)
    return fit


def coefficient_ci(beta: float, tval: float) -> tuple[float, float]:
    if tval == 0 or pd.isna(beta) or pd.isna(tval):
        return np.nan, np.nan
    se = abs(beta / tval)
    return beta - 1.96 * se, beta + 1.96 * se


def make_permutation_distribution(df: pd.DataFrame, n_perm: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = df[["dataset", "global_MeanCurv_z", "relative_amplitude_z", "age_z", "male", "dataset_ds006131"]].dropna().copy()
    vals = []
    for i in range(n_perm):
        perm = base.copy()
        for dataset, idx in perm.groupby("dataset").groups.items():
            arr = perm.loc[idx, "relative_amplitude_z"].to_numpy().copy()
            rng.shuffle(arr)
            perm.loc[idx, "relative_amplitude_z"] = arr
        fit, _ = fit_ols(perm, "global_MeanCurv_z", ["relative_amplitude_z", "age_z", "male", "dataset_ds006131"])
        vals.append({"perm_index": i, "beta_ra": float(fit.params["relative_amplitude_z"]), "t_ra": float(fit.tvalues["relative_amplitude_z"])})
    return pd.DataFrame(vals)


def parse_corr_matrix(path: Path, vars_keep: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    pooled = df[df["dataset"] == "pooled"].copy()
    pooled = pooled.set_index("row")
    mat = pooled[vars_keep].loc[vars_keep]
    return mat


def hemisphere_coords(hemi: str, view: str) -> dict[str, tuple[float, float]]:
    base = BASE_COORDS_LAT if view == "lateral" else BASE_COORDS_MED
    coords = {}
    for roi, (x, y) in base.items():
        if hemi == "lh":
            coords[roi] = (x, y)
        else:
            coords[roi] = (-x, y)
    return coords


def draw_parcel_montage(fig, subspec, values: dict[str, float], sig_rois: set[str], title: str,
                        letter: str | None, cmap="RdBu_r", vmin=-0.45, vmax=0.45,
                        categorical=False, legend=False, subtitle=None):
    container = fig.add_subplot(subspec)
    container.axis("off")
    if letter:
        add_panel_letter(container, letter)
    container.set_title(title, fontsize=10, fontweight="bold", pad=4)
    if subtitle:
        container.text(0.02, 0.96, subtitle, transform=container.transAxes, fontsize=8, va="top", ha="left")

    gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=subspec, wspace=0.02, hspace=0.02)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    views = [("lh", "lateral"), ("lh", "medial"), ("rh", "lateral"), ("rh", "medial")]
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax) if not categorical else None
    cmap_obj = plt.get_cmap(cmap) if not categorical else ListedColormap([COL["none"], COL["ra"], COL["rest2"], COL["overlap"]])

    for ax, (hemi, view) in zip(axes, views):
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.9, 0.9)
        ax.set_aspect("equal")
        ax.axis("off")
        outline = Ellipse((0, 0), width=1.8, height=1.45, facecolor="white", edgecolor=COL["dgray"], lw=0.8)
        ax.add_patch(outline)
        coords = hemisphere_coords(hemi, view)
        for roi in ROI_ORDER:
            key = f"{hemi}_aparc_pial__{roi}"
            if key not in values:
                continue
            x, y = coords[roi]
            val = values[key]
            if categorical:
                face = val
                edge = COL["dgray"] if val != COL["none"] else "white"
            else:
                if pd.isna(val):
                    face = "#efefef"
                    edge = "white"
                else:
                    face = cmap_obj(norm(val))
                    edge = "black" if key in sig_rois else "white"
            circ = Circle((x, y), radius=0.09, facecolor=face, edgecolor=edge, lw=0.9 if key in sig_rois and not categorical else 0.5)
            ax.add_patch(circ)

    if not categorical:
        cax = inset_axes(container, width="70%", height="4%", loc="lower center", borderpad=1.5)
        smap = mpl.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        cb = fig.colorbar(smap, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7, length=2)
        cb.outline.set_linewidth(0.6)
    elif legend:
        handles = [
            Patch(facecolor=COL["none"], edgecolor="none", label="none"),
            Patch(facecolor=COL["ra"], edgecolor="none", label="RA-only"),
            Patch(facecolor=COL["rest2"], edgecolor="none", label="nh_pc2-only"),
            Patch(facecolor=COL["overlap"], edgecolor="none", label="overlap"),
        ]
        container.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=8)
    return container, axes


def build_fig1():
    check_files(FIG1_FILES)
    loadings = pd.read_csv(OUT / "hypothesis_nhanes_pca_loadings.csv")
    rest_load = pd.read_csv(OUT / "rest_axis_nhanes_pc2_loadings.csv")
    ext = pd.read_csv(OUT / "rest_axis_nhanes_external_associations.csv")
    c24corr = pd.read_csv(OUT / "capture24_behavior_broad_composites_correlations.csv")
    c24anova = pd.read_csv(OUT / "capture24_behavior_broad_composites_anova.csv")
    obf_scores = pd.read_csv(OUT / "rest_axis_obf_subject_scores.csv")
    obf_sep = pd.read_csv(OUT / "falsification_obf_rest_axis_vs_ra_group_separation.csv")
    pooled_scores = pd.read_csv(OUT / "hypothesis_projected_scores_npj_ds_brain_merged.csv")
    feat_merged = pd.read_csv(OUT / "nhanes_phenotypes_applied_to_npj_ds_brain_merged.csv")
    heat_src = feat_merged.merge(
        pooled_scores[["dataset", "subject", "nh_pc1", "nh_pc2", "activation_score"]],
        on=["dataset", "subject"],
        how="left",
    )

    fig = plt.figure(figsize=(14.0, 10.5), constrained_layout=False)
    gs = GridSpec(3, 4, figure=fig, left=0.06, right=0.985, top=0.965, bottom=0.07, wspace=0.42, hspace=0.50, height_ratios=[1.00, 1.00, 0.85])

    # A
    ax = fig.add_subplot(gs[0, 0:2]); add_panel_letter(ax, "A"); style_axis(ax)
    ax.set_title("NHANES latent axes")
    order = ["active_hour_value", "active_quiet_amplitude", "m10_mean", "daytime_mean",
             "relative_amplitude", "quietest_hour_value", "l5_mean", "nighttime_mean", "hourly_entropy"]
    sub = loadings.set_index("feature").loc[order].reset_index()
    y = np.arange(len(sub))
    ax.barh(y + 0.18, sub["pc1_loading"], height=0.34, color=COL["act"], edgecolor="white", linewidth=0.6, label="nh_pc1")
    ax.barh(y - 0.18, sub["pc2_loading"], height=0.34, color=COL["rest2"], edgecolor="white", linewidth=0.6, label="nh_pc2")
    ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Loading")
    lim = max(abs(sub["pc1_loading"]).max(), abs(sub["pc2_loading"]).max()) * 1.15
    ax.set_xlim(-lim, lim)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")

    # B
    ax = fig.add_subplot(gs[0, 2:4]); add_panel_letter(ax, "B")
    ax.set_title("Relationship among core actigraphy scores")
    heat_vars = ["relative_amplitude", "nh_pc2", "activation_score", "nh_pc1", "quietest_hour_value", "l5_mean", "daytime_mean", "nighttime_mean"]
    corr_df = heat_src[heat_vars].corr()
    im = ax.imshow(corr_df.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(range(len(heat_vars)))
    ax.set_yticks(range(len(heat_vars)))
    ax.set_xticklabels(heat_vars, rotation=45, ha="right")
    ax.set_yticklabels(heat_vars)
    for i in range(len(heat_vars)):
        for j in range(len(heat_vars)):
            val = corr_df.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black")
    ax.set_xticks(np.arange(-.5, len(heat_vars), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(heat_vars), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    cax = inset_axes(ax, width="4%", height="85%", loc="center right", borderpad=2)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7)

    # C
    ax = fig.add_subplot(gs[1, 0:2]); add_panel_letter(ax, "C"); style_axis(ax)
    ax.set_title("External correlates of the rest axis (NHANES)")
    keep = ["BMXWAIST", "BMXBMI", "obesity", "sleep_hours", "diabetes_yes", "phq9_total", "depression_positive"]
    labels = {
        "BMXWAIST": "waist", "BMXBMI": "BMI", "obesity": "obesity",
        "sleep_hours": "sleep_hours", "diabetes_yes": "diabetes_yes",
        "phq9_total": "phq9_total", "depression_positive": "depression_positive",
    }
    sub = ext[ext["variable"].isin(keep)].copy()
    sub["plot_effect"] = np.where(sub["type"] == "binary", np.log(sub["or_per_sd"]), sub["beta_score_z"])
    sub["label"] = sub["variable"].map(labels)
    sub = sub.reindex(sub["plot_effect"].abs().sort_values(ascending=False).index)
    y = np.arange(len(sub))
    colors = [COL["rest2"] if v > 0 else COL["ra"] for v in sub["plot_effect"]]
    ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=0)
    ax.scatter(sub["plot_effect"], y, s=26, c=colors, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.set_xlabel("Standardized effect (or log OR)")
    ax.set_ylim(-0.5, len(sub) - 0.5)
    ax.invert_yaxis()
    for yi, (_, r) in zip(y, sub.iterrows()):
        extra = f"OR={r['or_per_sd']:.3f}" if pd.notna(r["or_per_sd"]) else ""
        ax.text(ax.get_xlim()[1] if np.isfinite(ax.get_xlim()[1]) else 0, yi, "", alpha=0)  # stabilize
        ax.text(sub["plot_effect"].max() + 0.03, yi, f"p={fmt_p(r['p_score'])} {extra}".strip(), fontsize=7, va="center")
    ax.set_xlim(min(-0.45, sub["plot_effect"].min() - 0.08), max(0.45, sub["plot_effect"].max() + 0.38))

    # D
    ax = fig.add_subplot(gs[1, 2:4]); add_panel_letter(ax, "D"); style_axis(ax)
    ax.set_title("Behavioral interpretation in CAPTURE-24")
    order = ["wake_active_total", "wake_domestic", "wake_sedentary", "wake_ambulatory", "sleep_fraction"]
    sub = c24corr[c24corr["measure"].isin(order) & c24corr["axis"].isin(["nh_pc2", "activation_score"])].copy()
    y = np.arange(len(order))
    ypos = {m: i for i, m in enumerate(order)}
    ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=0)
    for axis_name, color, delta in [("nh_pc2", COL["rest2"], -0.12), ("activation_score", COL["act"], 0.12)]:
        d = sub[sub["axis"] == axis_name]
        ax.scatter(d["spearman_rho"], [ypos[m] + delta for m in d["measure"]], s=26, color=color, zorder=3, label=axis_name)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Spearman ρ")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    for m in ["wake_active_total", "wake_domestic", "wake_sedentary"]:
        d = sub[sub["measure"] == m]
        if len(d):
            row = d.iloc[np.argmin(d["p_value"].values)]
            ax.text(0.02 if row["spearman_rho"] < 0 else row["spearman_rho"] + 0.02, ypos[m] - 0.22, f"p={fmt_p(row['p_value'])}", fontsize=7)

    # E
    ax = fig.add_subplot(gs[2, 0]); add_panel_letter(ax, "E"); style_axis(ax)
    ax.set_title("RA is related to, but not identical with, activation")
    x = pooled_scores["relative_amplitude"]
    yv = pooled_scores["activation_score"]
    ax.scatter(x, yv, s=18, color=COL["lgray"], edgecolor="none", alpha=0.65)
    reg_line_ci(ax, x, yv, COL["ra"], lw=1.8, alpha_fill=0.12)
    r = np.corrcoef(x, yv)[0, 1]
    p = sm.OLS(yv, sm.add_constant(x)).fit().pvalues.iloc[1]
    text_box(ax, f"r = {fmt_num(r)}\np = {fmt_p(p)}", "upper left")
    ax.set_xlabel("Relative amplitude")
    ax.set_ylabel("Activation score")

    # F
    ax = fig.add_subplot(gs[2, 1]); add_panel_letter(ax, "F"); style_axis(ax)
    ax.set_title("Wake active total by phenotype")
    c24sub = pd.read_csv(OUT / "capture24_behavior_subject_table_with_composites.csv")
    ph_order = ["globally_low", "intermediate_1", "intermediate_2"]
    vals = [c24sub.loc[c24sub["phenotype_name"] == ph, "wake_active_total"].dropna() for ph in ph_order]
    bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#bdbdbd", COL["act"], COL["ra"]]):
        patch.set(facecolor=color, alpha=0.65, edgecolor=COL["dgray"], linewidth=0.6)
    for i, arr in enumerate(vals, start=1):
        jitter = np.random.default_rng(100 + i).normal(i, 0.06, size=len(arr))
        ax.scatter(jitter, arr, s=18, color="black", alpha=0.45, edgecolor="none")
    arow = c24anova[c24anova["measure"] == "wake_active_total"].iloc[0]
    text_box(ax, f"F = {fmt_num(arow['f_stat'])}\np = {fmt_p(arow['p_value'])}", "upper left")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(ph_order, rotation=18, ha="right")
    ax.set_ylabel("Wake active total")

    # G
    ax = fig.add_subplot(gs[2, 2]); add_panel_letter(ax, "G"); style_axis(ax)
    ax.set_title("Projected rest axis does not separate OBF cohorts")
    cohorts = ["adhd", "clinical", "control", "depression", "schizophrenia"]
    vals = [obf_scores.loc[obf_scores["cohort"] == c, "nh_pc2"].dropna() for c in cohorts]
    bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False)
    for patch in bp["boxes"]:
        patch.set(facecolor=COL["lgray"], alpha=0.8, edgecolor=COL["dgray"], linewidth=0.6)
    for i, arr in enumerate(vals, start=1):
        jitter = np.random.default_rng(200 + i).normal(i, 0.06, size=len(arr))
        ax.scatter(jitter, arr, s=18, color="black", alpha=0.35, edgecolor="none")
    sep = obf_sep[obf_sep["metric"] == "nh_pc2"].iloc[0]
    text_box(ax, f"F = {fmt_num(sep['F'])}\np = {fmt_p(sep['p'])}\nη² = {fmt_num(sep['eta2'])}", "upper left")
    ax.set_xticks(range(1, len(cohorts) + 1))
    ax.set_xticklabels(cohorts, rotation=18, ha="right")
    ax.set_ylabel("Projected nh_pc2")

    # H
    ax = fig.add_subplot(gs[2, 3]); add_panel_letter(ax, "H"); style_axis(ax)
    ax.set_title("Raw RA also shows no OBF cohort separation")
    vals = [obf_scores.loc[obf_scores["cohort"] == c, "relative_amplitude"].dropna() for c in cohorts]
    bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False)
    for patch in bp["boxes"]:
        patch.set(facecolor=COL["lgray"], alpha=0.8, edgecolor=COL["dgray"], linewidth=0.6)
    for i, arr in enumerate(vals, start=1):
        jitter = np.random.default_rng(300 + i).normal(i, 0.06, size=len(arr))
        ax.scatter(jitter, arr, s=18, color="black", alpha=0.35, edgecolor="none")
    sep = obf_sep[obf_sep["metric"] == "relative_amplitude"].iloc[0]
    text_box(ax, f"F = {fmt_num(sep['F'])}\np = {fmt_p(sep['p'])}\nη² = {fmt_num(sep['eta2'])}", "upper left")
    ax.set_xticks(range(1, len(cohorts) + 1))
    ax.set_xticklabels(cohorts, rotation=18, ha="right")
    ax.set_ylabel("Relative amplitude")

    png = OUT / "Figure1_rest_axis_definition.png"
    pdf = OUT / "Figure1_rest_axis_definition.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf], FIG1_FILES


def build_fig2():
    check_files(FIG2_FILES)
    circ = pd.read_csv(OUT / "circadian_metrics_vs_global_brain_merged.csv")
    combined = pd.read_csv(OUT / "combined_zscore_ra_curv_subject_table.csv")
    models = pd.read_csv(OUT / "falsification_ra_curv_models.csv")
    loo = pd.read_csv(OUT / "falsification_leave_one_out_ra_curv.csv")
    infl = pd.read_csv(OUT / "falsification_influence_ra_curv.csv")
    spec = pd.read_csv(OUT / "falsification_ra_specificity_global_metrics.csv")
    merged = pd.read_csv(OUT / "hypothesis_projected_scores_npj_ds_brain_merged.csv")
    merged = zscore_within(merged, "dataset", ["global_MeanCurv", "relative_amplitude", "age", "activation_score"])
    merged["dataset_ds006131"] = (merged["dataset"] == "ds006131").astype(float)

    perm_path = OUT / "falsification_permutation_distribution.csv"
    perm_df = make_permutation_distribution(merged, n_perm=2000, seed=42)
    perm_df.to_csv(perm_path, index=False)

    fig = plt.figure(figsize=(14.0, 10.5), constrained_layout=False)
    gs = GridSpec(3, 4, figure=fig, left=0.06, right=0.985, top=0.965, bottom=0.07, wspace=0.42, hspace=0.50, height_ratios=[1.00, 1.00, 0.85])

    # A NPJ raw
    ax = fig.add_subplot(gs[0, 0:2]); add_panel_letter(ax, "A"); style_axis(ax)
    ax.set_title("NPJ: RA predicts global mean curvature")
    d = circ[circ["dataset"] == "npj"].copy()
    ax.scatter(d["relative_amplitude"], d["global_MeanCurv"], s=18, color=COL["npj"], alpha=0.75, edgecolor="none")
    reg_line_ci(ax, d["relative_amplitude"], d["global_MeanCurv"], COL["npj"], lw=1.8, alpha_fill=0.15)
    fit, _ = fit_ols(d, "global_MeanCurv", ["relative_amplitude", "age", "male"])
    text_box(ax, f"β = {fmt_num(fit.params['relative_amplitude'])}\np = {fmt_p(fit.pvalues['relative_amplitude'])}", "upper left")
    ax.set_xlabel("Relative amplitude")
    ax.set_ylabel("Global mean curvature")

    # B ds raw
    ax = fig.add_subplot(gs[0, 2:4]); add_panel_letter(ax, "B"); style_axis(ax)
    ax.set_title("ds006131: same directional effect")
    d = circ[circ["dataset"] == "ds006131"].copy()
    d["male"] = d["male"].fillna((d["sex"] == "M").astype(float))
    ax.scatter(d["relative_amplitude"], d["global_MeanCurv"], s=18, color=COL["ds"], alpha=0.75, edgecolor="none")
    reg_line_ci(ax, d["relative_amplitude"], d["global_MeanCurv"], COL["ds"], lw=1.8, alpha_fill=0.15)
    fit, _ = fit_ols(d, "global_MeanCurv", ["relative_amplitude", "age", "male"])
    text_box(ax, f"β = {fmt_num(fit.params['relative_amplitude'])}\np = {fmt_p(fit.pvalues['relative_amplitude'])}", "upper left")
    ax.set_xlabel("Relative amplitude")
    ax.set_ylabel("Global mean curvature")

    # C pooled z
    ax = fig.add_subplot(gs[1, 0:2]); add_panel_letter(ax, "C"); style_axis(ax)
    ax.set_title("Pooled within-dataset z-scored association")
    for ds, color, label in [("npj", COL["npj"], "NPJ"), ("ds006131", COL["ds"], "ds006131")]:
        dd = combined[combined["dataset"] == ds]
        ax.scatter(dd["ra_z_within_dataset"], dd["curv_z_within_dataset"], s=18, color=color, alpha=0.8, edgecolor="none", label=label)
    reg_line_ci(ax, combined["ra_z_within_dataset"], combined["curv_z_within_dataset"], COL["pooled"], lw=2.0, alpha_fill=0.10)
    base = models[models["model"] == "baseline"].iloc[0]
    r = np.corrcoef(combined["ra_z_within_dataset"], combined["curv_z_within_dataset"])[0, 1]
    from scipy.stats import spearmanr
    rho, pr = spearmanr(combined["ra_z_within_dataset"], combined["curv_z_within_dataset"])
    text_box(ax, f"r = {fmt_num(r)}\nρ = {fmt_num(rho)}\nβ = {fmt_num(base['beta_ra'])}\np = {fmt_p(base['p_ra'])}\nn = {len(combined)}", "upper left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.72))
    ax.set_xlabel("RA (within-dataset z-score)")
    ax.set_ylabel("Global mean curvature (within-dataset z-score)")

    # D adjusted pooled coefficients
    ax = fig.add_subplot(gs[1, 2]); add_panel_letter(ax, "D"); style_axis(ax)
    ax.set_title("Adjusted pooled model")
    fit, _ = fit_ols(merged, "global_MeanCurv_z", ["relative_amplitude_z", "age_z", "male", "dataset_ds006131"])
    rows = []
    lab_map = {"relative_amplitude_z": "RA", "age_z": "age", "male": "male", "dataset_ds006131": "dataset(ds006131)"}
    for key in ["relative_amplitude_z", "age_z", "male", "dataset_ds006131"]:
        lo, hi = fit.conf_int().loc[key]
        rows.append({"label": lab_map[key], "beta": fit.params[key], "lo": lo, "hi": hi, "color": COL["ra"] if key == "relative_amplitude_z" else COL["gray"]})
    coef = pd.DataFrame(rows).iloc[::-1]
    y = np.arange(len(coef))
    ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=0)
    ax.hlines(y, coef["lo"], coef["hi"], color=coef["color"], lw=1.2)
    ax.scatter(coef["beta"], y, s=26, c=coef["color"], zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(coef["label"]); ax.set_xlabel("Standardized β")

    # E specificity
    ax = fig.add_subplot(gs[1, 3]); add_panel_letter(ax, "E"); style_axis(ax)
    ax.set_title("Specificity to curvature")
    order = ["global_MeanCurv", "gray_fraction", "global_GrayVol", "global_ThickAvg"]
    sub = spec.set_index("brain_metric").loc[order].reset_index().iloc[::-1]
    y = np.arange(len(sub))
    ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=0)
    cols = [COL["ra"] if m == "global_MeanCurv" else COL["gray"] for m in sub["brain_metric"]]
    ax.hlines(y, 0, sub["beta_ra"], color=cols, lw=1.2)
    ax.scatter(sub["beta_ra"], y, s=26, c=cols, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(sub["brain_metric"]); ax.set_xlabel("RA effect (β)")
    for yi, (_, rrow) in zip(y, sub.iterrows()):
        ax.text(max(sub["beta_ra"].max(), 0) + 0.04, yi, f"p={fmt_p(rrow['p_ra'])}", fontsize=7, va="center")

    # F permutation null
    ax = fig.add_subplot(gs[2, 0]); add_panel_letter(ax, "F"); style_axis(ax)
    ax.set_title("Permutation test")
    ax.hist(perm_df["beta_ra"], bins=32, color=COL["lgray"], edgecolor=COL["dgray"], linewidth=0.6)
    ax.axvline(base["beta_ra"], color=COL["rest2"], lw=1.8)
    emp_p = (np.sum(np.abs(perm_df["t_ra"]) >= abs(base["t_ra"])) + 1) / (len(perm_df) + 1)
    text_box(ax, f"empirical p = {fmt_p(emp_p)}", "upper right")
    ax.set_xlabel("Permuted β for RA")
    ax.set_ylabel("Count")

    # G leave-one-out
    ax = fig.add_subplot(gs[2, 1]); add_panel_letter(ax, "G"); style_axis(ax)
    ax.set_title("Leave-one-out stability")
    ax.plot(loo["left_out_index"], loo["beta"], color=COL["gray"], lw=1.0)
    ax.scatter(loo["left_out_index"], loo["beta"], s=10, color=COL["gray"], edgecolor="none")
    ax.axhline(base["beta_ra"], color=COL["pooled"], lw=1.5)
    ax.fill_between(loo["left_out_index"], loo["beta"].min(), loo["beta"].max(), color=COL["lgray"], alpha=0.3)
    text_box(ax, f"β range = {fmt_num(loo['beta'].min())} to {fmt_num(loo['beta'].max())}\np range = {fmt_p(loo['p'].min())} to {fmt_p(loo['p'].max())}", "upper left")
    ax.set_xlabel("Omitted subject")
    ax.set_ylabel("Leave-one-out β")

    # H partial residual
    ax = fig.add_subplot(gs[2, 2:4]); add_panel_letter(ax, "H"); style_axis(ax)
    ax.set_title("RA effect survives daytime activation")
    covars = ["age_z", "male", "dataset_ds006131", "activation_score_z"]
    fit_x, sx = fit_ols(merged, "relative_amplitude_z", covars)
    fit_y, sy = fit_ols(merged, "global_MeanCurv_z", covars)
    common = merged[["relative_amplitude_z", "global_MeanCurv_z"] + covars].dropna().copy()
    rx = fit_ols(common, "relative_amplitude_z", covars)[0].resid
    ry = fit_ols(common, "global_MeanCurv_z", covars)[0].resid
    ax.scatter(rx, ry, s=18, color=COL["gray"], alpha=0.65, edgecolor="none")
    reg_line_ci(ax, rx, ry, COL["ra"], lw=1.8, alpha_fill=0.10)
    add_fit, _ = fit_ols(merged, "global_MeanCurv_z", ["relative_amplitude_z", "activation_score_z", "age_z", "male", "dataset_ds006131"])
    text_box(ax, f"β_RA = {fmt_num(add_fit.params['relative_amplitude_z'])}\np = {fmt_p(add_fit.pvalues['relative_amplitude_z'])}", "upper left")
    ax.set_xlabel("Residualized RA")
    ax.set_ylabel("Residualized global mean curvature")

    png = OUT / "Figure2_ra_curvature_killshot.png"
    pdf = OUT / "Figure2_ra_curvature_killshot.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    used = FIG2_FILES + [perm_path]
    return [png, pdf], used


def build_fig3():
    check_files(FIG3_FILES)
    ra_res = pd.read_csv(OUT / "pooled_ra_vs_roi_meancurv_68_results.csv")
    ra_sig = pd.read_csv(OUT / "pooled_ra_vs_roi_meancurv_68_fdr_sig.csv")
    refined = pd.read_csv(OUT / "refined_hypothesis_roi_followup_results.csv")
    core = pd.read_csv(OUT / "pooled_core_features_vs_roi_pial68_results.csv")
    core_sig = pd.read_csv(OUT / "pooled_core_features_vs_roi_pial68_fdr_sig.csv")
    merged_roi = pd.read_csv(OUT / "pooled_ra_vs_roi_meancurv_68_merged.csv")

    nh2 = refined[(refined["score"] == "nh_pc2") & (refined["metric_family"] == "MeanCurv")].copy()
    ra_map = {r["roi"].replace("__MeanCurv", ""): r["beta_ra_z"] for _, r in ra_res.iterrows()}
    nh2_map = {r["roi"].replace("__MeanCurv", ""): r["beta_score_z"] for _, r in nh2.iterrows()}
    ra_sig_set = set(ra_sig["roi"].str.replace("__MeanCurv", "", regex=False).tolist())
    nh2_sig_set = set(nh2.loc[nh2["q_value_bh"] < 0.05, "roi"].str.replace("__MeanCurv", "", regex=False).tolist())

    overlap_colors = {}
    for hemi in ["lh", "rh"]:
        for roi in ROI_ORDER:
            key = f"{hemi}_aparc_pial__{roi}"
            in_ra = key in ra_sig_set
            in_nh = key in nh2_sig_set
            if in_ra and in_nh:
                overlap_colors[key] = COL["overlap"]
            elif in_ra:
                overlap_colors[key] = COL["ra"]
            elif in_nh:
                overlap_colors[key] = COL["rest2"]
            else:
                overlap_colors[key] = COL["none"]

    ranked = ra_res[["roi", "beta_ra_z", "q_ra"]].merge(
        nh2[["roi", "beta_score_z", "q_value_bh"]], on="roi", how="inner"
    ).sort_values("beta_ra_z", ascending=False).reset_index(drop=True)

    fig = plt.figure(figsize=(14.5, 10.7), constrained_layout=False)
    gs = GridSpec(3, 4, figure=fig, left=0.05, right=0.985, top=0.965, bottom=0.07, wspace=0.30, hspace=0.42, height_ratios=[1.05, 1.05, 0.82])

    draw_parcel_montage(fig, gs[0, 0:2], ra_map, ra_sig_set, "RA  cortical mean curvature", "A",
                        subtitle=f"{len(ra_sig_set)}/68 ROIs FDR-significant")
    draw_parcel_montage(fig, gs[0, 2:4], nh2_map, nh2_sig_set, "Rest-disorganization axis  cortical mean curvature", "B",
                        subtitle=f"{int((nh2['q_value_bh'] < 0.05).sum())}/68 ROIs FDR-significant")
    draw_parcel_montage(fig, gs[1, 0:2], overlap_colors, set(), "Overlap of significant curvature signatures", "C",
                        categorical=True, legend=True)

    # D ranked
    ax = fig.add_subplot(gs[1, 2:4]); add_panel_letter(ax, "D"); style_axis(ax)
    ax.set_title("Ranked ROI effects on mean curvature")
    x = np.arange(1, len(ranked) + 1)
    ax.axhline(0, color="#bdbdbd", lw=0.8, zorder=0)
    ax.plot(x, ranked["beta_ra_z"], color=COL["ra"], lw=1.0, alpha=0.9)
    ax.plot(x, ranked["beta_score_z"], color=COL["rest2"], lw=1.0, alpha=0.9)
    ax.scatter(x, ranked["beta_ra_z"], s=np.where(ranked["q_ra"] < 0.05, 28, 18), facecolors=np.where(ranked["q_ra"] < 0.05, COL["ra"], "white"), edgecolors=COL["ra"], linewidths=0.9, zorder=3, label="RA")
    ax.scatter(x, ranked["beta_score_z"], s=np.where(ranked["q_value_bh"] < 0.05, 28, 18), facecolors=np.where(ranked["q_value_bh"] < 0.05, COL["rest2"], "white"), edgecolors=COL["rest2"], linewidths=0.9, zorder=3, label="nh_pc2")
    ax.set_xlabel("ROI rank")
    ax.set_ylabel("β for MeanCurv")
    ax.legend(frameon=False, loc="upper right")

    # E example ROI
    for panel, subspec, roi_name, letter in [
        ("LH middle temporal", gs[2, 0], "lh_aparc_pial__middletemporal__MeanCurv", "E"),
        ("LH inferior temporal", gs[2, 1], "lh_aparc_pial__inferiortemporal__MeanCurv", "F"),
    ]:
        ax = fig.add_subplot(subspec); add_panel_letter(ax, letter); style_axis(ax)
        ax.set_title(f"Example ROI: {panel}")
        dd = merged_roi[["dataset", "relative_amplitude", roi_name]].dropna().copy()
        dd = zscore_within(dd, "dataset", ["relative_amplitude", roi_name])
        for ds, color in [("npj", COL["npj"]), ("ds006131", COL["ds"])]:
            sub = dd[dd["dataset"] == ds]
            ax.scatter(sub["relative_amplitude_z"], sub[f"{roi_name}_z"], s=18, color=color, alpha=0.8, edgecolor="none")
        reg_line_ci(ax, dd["relative_amplitude_z"], dd[f"{roi_name}_z"], COL["pooled"], lw=1.8, alpha_fill=0.10)
        row = ra_res[ra_res["roi"] == roi_name].iloc[0]
        text_box(ax, f"β = {fmt_num(row['beta_ra_z'])}\np = {fmt_p(row['p_ra'])}\nq = {fmt_p(row['q_ra'])}", "upper left")
        ax.set_xlabel("RA z-score")
        ax.set_ylabel(panel + " MeanCurv z-score")

    # G activation thickness signature
    ax = fig.add_subplot(gs[2, 2]); add_panel_letter(ax, "G"); style_axis(ax)
    ax.set_title("Activation primarily maps to thickness")
    sel = [
        ("daytime_mean", "lh_aparc_pial__paracentral__ThickAvg"),
        ("daytime_mean", "lh_aparc_pial__parsopercularis__ThickAvg"),
        ("m10_mean", "lh_aparc_pial__parsopercularis__ThickAvg"),
        ("m10_mean", "lh_aparc_pial__paracentral__ThickAvg"),
        ("active_hour_value", "lh_aparc_pial__parsopercularis__ThickAvg"),
    ]
    rows = []
    for feat, roi in sel:
        rr = core[(core["feature"] == feat) & (core["roi"] == roi) & (core["metric_family"] == "ThickAvg")]
        if len(rr):
            rr = rr.iloc[0]
            lo, hi = coefficient_ci(rr["beta_feature_z"], rr["t_feature"])
            rows.append({
                "label": f"{feat}  {roi.split('__')[2]}",
                "beta": rr["beta_feature_z"], "lo": lo, "hi": hi,
                "sig": rr["q_value_bh"] < 0.05
            })
    rdf = pd.DataFrame(rows).iloc[::-1]
    y = np.arange(len(rdf))
    ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=0)
    ax.hlines(y, rdf["lo"], rdf["hi"], color=COL["act"], lw=1.2)
    ax.scatter(rdf["beta"], y, s=26, facecolors=np.where(rdf["sig"], COL["act"], "white"), edgecolors=COL["act"], linewidths=1.0)
    ax.set_yticks(y); ax.set_yticklabels(rdf["label"]); ax.set_xlabel("β for ThickAvg")

    # H conceptual
    ax = fig.add_subplot(gs[2, 3]); add_panel_letter(ax, "H")
    ax.set_title("Two-axis interpretation")
    ax.axis("off")
    left_box = FancyBboxPatch((0.02, 0.58), 0.40, 0.20, boxstyle="round,pad=0.02", fc="white", ec=COL["ra"], lw=1.2)
    mid_box = FancyBboxPatch((0.52, 0.58), 0.34, 0.20, boxstyle="round,pad=0.02", fc="white", ec=COL["ra"], lw=1.2)
    ax.add_patch(left_box); ax.add_patch(mid_box)
    ax.text(0.22, 0.68, "Rest organization\n(RA, quiet nights,\nlow entropy)", ha="center", va="center", fontsize=9, color=COL["ra"])
    ax.text(0.69, 0.68, "Cortical geometry\nMeanCurv signature", ha="center", va="center", fontsize=9, color=COL["ra"])
    ax.annotate("", xy=(0.52, 0.68), xytext=(0.42, 0.68), arrowprops=dict(arrowstyle="->", color=COL["ra"], lw=1.5))
    left_box2 = FancyBboxPatch((0.02, 0.18), 0.40, 0.20, boxstyle="round,pad=0.02", fc="white", ec=COL["act"], lw=1.2)
    mid_box2 = FancyBboxPatch((0.52, 0.18), 0.34, 0.20, boxstyle="round,pad=0.02", fc="white", ec=COL["act"], lw=1.2)
    ax.add_patch(left_box2); ax.add_patch(mid_box2)
    ax.text(0.22, 0.28, "Daytime activation\n(m10, daytime_mean)", ha="center", va="center", fontsize=9, color=COL["act"])
    ax.text(0.69, 0.28, "Cortical morphology\nThickness signature", ha="center", va="center", fontsize=9, color=COL["act"])
    ax.annotate("", xy=(0.52, 0.28), xytext=(0.42, 0.28), arrowprops=dict(arrowstyle="->", color=COL["act"], lw=1.5))

    png = OUT / "Figure3_spatial_dissociation.png"
    pdf = OUT / "Figure3_spatial_dissociation.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf], FIG3_FILES


def main():
    apply_style()
    outputs = []
    for builder in [build_fig1, build_fig2, build_fig3]:
        files, inputs = builder()
        outputs.append((files, inputs))
    for files, inputs in outputs:
        for f in files:
            print(str(f))
        print("INPUTS USED:")
        for p in inputs:
            print(str(p))


if __name__ == "__main__":
    main()
