from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from theme1_figure_common_submission import (
    LH_SURF,
    OUTDIR,
    RESULTS2,
    RH_SURF,
    add_grouped_barplot,
    add_shared_colorbar,
    build_global_corr_table,
    build_profile_from_subject,
    corr_stats,
    dkt_profile_to_aparc_surface_map,
    draw_surface,
    profile_to_aparc_surface_map,
)


COLORS = {
    "ACC quiet hour": "#0b6e69",
    "Gravity inter-night": "#b24c63",
    "RA": "#c9792b",
    "IS": "#7a5ea6",
}


def family_stats(profiles: dict[str, pd.DataFrame], order: list[str]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    stats_lines = []
    groups = ["pial curv", "thick", "vol"]
    for group in groups:
        merged = None
        for pred in order:
            sub = profiles[f"{pred}|{group}"][["brain_feature", "r"]].copy()
            sub["abs_r"] = sub["r"].abs()
            sub = sub[["brain_feature", "abs_r"]].rename(columns={"abs_r": pred})
            merged = sub if merged is None else merged.merge(sub, on="brain_feature", how="inner")
            rows.append({"predictor": pred, "group": group, "value": float(sub[pred].mean()), "color": COLORS[pred]})
        try:
            p_fried = float(friedmanchisquare(*[merged[p].to_numpy(dtype=float) for p in order]).pvalue)
        except Exception:
            p_fried = np.nan
        try:
            p_ag = float(wilcoxon(merged["ACC quiet hour"], merged["Gravity inter-night"]).pvalue)
        except Exception:
            p_ag = np.nan
        stats_lines.append(f"{group}: F={p_fried:.2g}, ACC-G={p_ag:.2g}")
    return pd.DataFrame(rows), stats_lines


def add_independence_scatter(ax, indep: pd.DataFrame):
    n, r, p = corr_stats(indep, "still_run_max_fraction_abs", "qh_grav_instability_mean_nights")
    xx = indep["still_run_max_fraction_abs"].to_numpy(dtype=float)
    yy = indep["qh_grav_instability_mean_nights"].to_numpy(dtype=float)
    ax.scatter(xx, yy, s=28, alpha=0.78, color="#505050", edgecolor="none")
    m, b = np.polyfit(xx, yy, 1)
    xr = np.linspace(xx.min(), xx.max(), 100)
    ax.plot(xr, m * xr + b, color="black", lw=1.7)
    ymin, ymax = yy.min(), yy.max()
    yr = ymax - ymin if ymax > ymin else 1.0
    ax.set_ylim(ymin - 0.08 * yr, ymax + 0.16 * yr)
    ax.set_title("A  ACC and gravity capture partially independent nighttime structure", loc="left", fontweight="bold", fontsize=10, pad=8)
    ax.set_xlabel("ACC quiet-hour still-run fraction")
    ax.set_ylabel("Gravity inter-night instability")
    ax.text(
        0.03,
        0.97,
        f"n = {n}\nr = {r:.3f}\np = {p:.3g}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "black", "lw": 0.6},
    )
    ax.grid(False)


def add_global_specialization(ax, global_corr: pd.DataFrame, pred_order: list[str]):
    targets = ["global_MeanCurv", "lh_MeanCurv", "rh_MeanCurv", "global_GrayVol", "lh_GrayVol", "rh_GrayVol"]
    labels = ["Global\nCurv", "LH\nCurv", "RH\nCurv", "Global\nVol", "LH\nVol", "RH\nVol"]
    x = np.arange(len(targets))
    for pred in pred_order:
        sub = global_corr[global_corr["predictor"] == pred].set_index("target").loc[targets].reset_index()
        ax.plot(x, sub["r"], marker="o", ms=5.0, lw=1.8, color=COLORS[pred], label=pred)
        for xx0, rr, qq in zip(x, sub["r"], sub["q"]):
            if np.isfinite(qq) and qq < 0.05:
                ax.scatter(xx0, rr, s=60, facecolor=COLORS[pred], edgecolor="black", linewidth=0.6, zorder=3)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.65, 0.74)
    ax.set_ylabel("Correlation (r)")
    ax.set_title("B  Secondary comparison: curvature vs volume specialization", loc="left", fontweight="bold", fontsize=10, pad=8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(False)


def add_double_dissociation(ax, profiles: dict[str, pd.DataFrame]):
    rois = ["lh_aparc_pial__precuneus__MeanCurv", "rh_aparc_DKTatlas__caudalanteriorcingulate__GrayVol"]
    roi_labels = ["LH precuneus\nMeanCurv", "RH caudal ACC\nGrayVol"]
    pred_order = ["ACC quiet hour", "Gravity inter-night", "RA", "IS"]
    x = np.arange(len(rois))
    width = 0.18
    for i, pred in enumerate(pred_order):
        vals = []
        for roi in rois:
            if roi.endswith("__MeanCurv"):
                prof = profiles[f"{pred}|pial curv"]
            else:
                prof = profiles[f"{pred}|vol"]
            vals.append(float(prof.loc[prof["brain_feature"] == roi, "r"].iloc[0]))
        ax.bar(x + (i - 1.5) * width, vals, width=width, color=COLORS[pred], label=pred)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(roi_labels)
    ax.set_ylim(-0.65, 0.74)
    ax.set_ylabel("Correlation (r)")
    ax.set_title("C  ROI-level contrast between ACC and gravity", loc="left", fontweight="bold", fontsize=10, pad=8)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.grid(False)


def main() -> None:
    quiet_feat = pd.read_csv(RESULTS2 / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    inter_feat = pd.read_csv(RESULTS2 / "canonical_quiet_hour_10_inter_night_metrics_by_subject.csv")
    rai = pd.read_csv(RESULTS2 / "ra_is_by_subject.csv")
    brain_all = pd.read_csv(RESULTS2 / "all_freesurfer_numeric_features_by_subject.csv")
    global_brain = pd.read_csv(RESULTS2 / "global_aparc_pial_cortical_metrics_by_subject.csv")

    pial_curv_cols = sorted([c for c in brain_all.columns if "aparc_pial" in c and c.endswith("__MeanCurv")])
    dkt_thick_cols = sorted([c for c in brain_all.columns if "aparc_DKTatlas" in c and c.endswith("__ThickAvg")])
    dkt_vol_cols = sorted([c for c in brain_all.columns if "aparc_DKTatlas" in c and c.endswith("__GrayVol")])

    predictors = [
        {"label": "ACC quiet hour", "df": quiet_feat[["subject", "still_run_max_fraction_abs"]].copy(), "xcol": "still_run_max_fraction_abs"},
        {"label": "Gravity inter-night", "df": inter_feat[["subject", "qh_grav_instability_mean_nights"]].copy(), "xcol": "qh_grav_instability_mean_nights"},
        {"label": "RA", "df": rai[["subject", "relative_amplitude"]].copy(), "xcol": "relative_amplitude"},
        {"label": "IS", "df": rai[["subject", "interdaily_stability"]].copy(), "xcol": "interdaily_stability"},
    ]
    pred_order = [p["label"] for p in predictors]
    global_targets = ["global_MeanCurv", "lh_MeanCurv", "rh_MeanCurv", "global_GrayVol", "lh_GrayVol", "rh_GrayVol"]
    global_corr = build_global_corr_table(predictors, global_brain, global_targets)

    profiles: dict[str, pd.DataFrame] = {}
    for pred in predictors:
        profiles[f"{pred['label']}|pial curv"] = build_profile_from_subject(pred["df"], pred["xcol"], brain_all, pial_curv_cols, pred["label"])
        profiles[f"{pred['label']}|thick"] = build_profile_from_subject(pred["df"], pred["xcol"], brain_all, dkt_thick_cols, pred["label"])
        profiles[f"{pred['label']}|vol"] = build_profile_from_subject(pred["df"], pred["xcol"], brain_all, dkt_vol_cols, pred["label"])

    summary_df, stats_lines = family_stats(profiles, pred_order)
    hit_df = pd.DataFrame(
        [
            {"predictor": pred, "group": grp, "value": int((profiles[f'{pred}|{grp}']['q'] < 0.05).sum()), "color": COLORS[pred]}
            for pred in pred_order
            for grp in ["pial curv", "vol"]
        ]
    )

    ra_surf_lh, ra_surf_rh = profile_to_aparc_surface_map(profiles["RA|pial curv"])
    grav_surf_lh, grav_surf_rh = dkt_profile_to_aparc_surface_map(profiles["Gravity inter-night|vol"])
    indep = quiet_feat[["subject", "still_run_max_fraction_abs"]].merge(inter_feat[["subject", "qh_grav_instability_mean_nights"]], on="subject", how="inner")

    fig = plt.figure(figsize=(21.0, 13.8), facecolor="white")
    outer = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 0.95, 1.22], height_ratios=[1.05, 0.90], wspace=0.28, hspace=0.26)

    axA = fig.add_subplot(outer[0, 0])
    axB = fig.add_subplot(outer[0, 1])
    axC = fig.add_subplot(outer[0, 2])
    axD = fig.add_subplot(outer[1, 0:2])
    axE = fig.add_subplot(outer[1, 2])
    surf_grid = outer[1, 3].subgridspec(2, 2, wspace=0.02, hspace=0.14)
    surf_grid2 = outer[0, 3].subgridspec(2, 2, wspace=0.02, hspace=0.14)

    add_independence_scatter(axA, indep)
    add_global_specialization(axB, global_corr, pred_order)
    add_double_dissociation(axC, profiles)

    add_grouped_barplot(axD, summary_df, "D  Family-level specialization", "Mean |r| across ROIs", ylim=(0, 0.40))
    axD.text(
        0.02,
        0.98,
        "\n".join(stats_lines),
        transform=axD.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "black", "lw": 0.6},
    )

    add_grouped_barplot(axE, hit_df, "E  FDR-significant hits by family", "q < 0.05 ROI count", ylim=(0, max(40, hit_df["value"].max() + 4)))

    surf_views = [("lh", 180, 0), ("lh", 0, 0), ("rh", 0, 0), ("rh", 180, 0)]
    surf_titles_top = ["F  RA vs pial curvature\nLH lat", "LH med", "RH lat", "RH med"]
    surf_titles_bot = ["G  Supporting gravity map: cingulate GrayVol\nLH lat", "LH med", "RH lat", "RH med"]
    surf_axes = []
    for i, (hemi, azim, elev) in enumerate(surf_views):
        ax = fig.add_subplot(surf_grid2[i // 2, i % 2], projection="3d")
        surf_axes.append(ax)
        draw_surface(ax, LH_SURF if hemi == "lh" else RH_SURF, ra_surf_lh if hemi == "lh" else ra_surf_rh, azim, elev, surf_titles_top[i], zoom=0.72)
    for i, (hemi, azim, elev) in enumerate(surf_views):
        ax = fig.add_subplot(surf_grid[i // 2, i % 2], projection="3d")
        surf_axes.append(ax)
        draw_surface(ax, LH_SURF if hemi == "lh" else RH_SURF, grav_surf_lh if hemi == "lh" else grav_surf_rh, azim, elev, surf_titles_bot[i], zoom=0.72)
    add_shared_colorbar(fig, surf_axes[-1])

    fig.suptitle("Figure 3. Supporting result: gravity captures complementary nighttime microstructure", y=0.992, fontweight="bold", fontsize=15)

    out_base = OUTDIR / "Figure3_updated"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
