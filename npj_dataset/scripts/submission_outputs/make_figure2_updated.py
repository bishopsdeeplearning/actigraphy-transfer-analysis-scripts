from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, pearsonr, wilcoxon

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
    draw_surface,
    profile_to_aparc_surface_map,
)


COLORS = {
    "ACC quiet hour": "#0b6e69",
    "Most active-hour control": "#b6b6b6",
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
            p_qa = float(wilcoxon(merged["ACC quiet hour"], merged["Most active-hour control"]).pvalue)
        except Exception:
            p_qa = np.nan
        try:
            p_qr = float(wilcoxon(merged["ACC quiet hour"], merged["RA"]).pvalue)
        except Exception:
            p_qr = np.nan
        try:
            p_qi = float(wilcoxon(merged["ACC quiet hour"], merged["IS"]).pvalue)
        except Exception:
            p_qi = np.nan
        stats_lines.append(f"{group}: F={p_fried:.2g}, Q-A={p_qa:.2g}, Q-RA={p_qr:.2g}, Q-IS={p_qi:.2g}")
    return pd.DataFrame(rows), stats_lines


def add_global_panel(ax, global_corr: pd.DataFrame, pred_order: list[str]):
    global_targets = ["global_MeanCurv", "lh_MeanCurv", "rh_MeanCurv"]
    x = np.arange(len(global_targets))
    width = 0.18
    for i, pred in enumerate(pred_order):
        sub = global_corr[global_corr["predictor"] == pred].set_index("target").loc[global_targets].reset_index()
        xpos = x + (i - 1.5) * width
        ax.plot(xpos, sub["r"], marker="o", ms=5.2, lw=1.8, color=COLORS[pred], label=pred)
        for xx, rr, qq in zip(xpos, sub["r"], sub["q"]):
            if np.isfinite(qq) and qq < 0.05:
                ax.scatter(xx, rr, s=62, facecolor=COLORS[pred], edgecolor="black", linewidth=0.6, zorder=3)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Global", "LH", "RH"])
    ax.set_ylim(-0.65, 0.74)
    ax.set_ylabel("Correlation with pial MeanCurv")
    ax.set_title("A  Quiet-hour ACC shows the strongest global curvature association", loc="left", fontweight="bold", fontsize=10, pad=8)
    lines = []
    for pred in pred_order:
        row = global_corr[(global_corr["predictor"] == pred) & (global_corr["target"] == "global_MeanCurv")].iloc[0]
        lines.append(f"{pred}: r={row['r']:.2f}, q={row['q']:.2g}")
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "black", "lw": 0.6},
    )
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(False)


def add_mini_scatter(ax, df: pd.DataFrame, xcol: str, ycol: str, label: str, color: str, show_ylabel: bool = False):
    sub = df[[xcol, ycol]].dropna().copy()
    xx = sub[xcol].to_numpy(dtype=float)
    yy = sub[ycol].to_numpy(dtype=float)
    ax.scatter(xx, yy, s=18, alpha=0.7, color=color, edgecolor="none")
    if len(sub) >= 3 and np.nanstd(xx) > 0 and np.nanstd(yy) > 0:
        m, b = np.polyfit(xx, yy, 1)
        xr = np.linspace(xx.min(), xx.max(), 100)
        ax.plot(xr, m * xr + b, color=color, lw=1.3)
        r, p = pearsonr(xx, yy)
    else:
        r, p = np.nan, np.nan
    ymin, ymax = np.nanmin(yy), np.nanmax(yy)
    yr = ymax - ymin if np.isfinite(ymax - ymin) and (ymax - ymin) > 0 else 1.0
    ax.set_ylim(ymin - 0.08 * yr, ymax + 0.18 * yr)
    ax.set_title(label, fontsize=8.2, pad=4)
    ax.text(0.03, 0.97, f"r={r:.2f}\np={p:.2g}", transform=ax.transAxes, ha="left", va="top", fontsize=6.8)
    ax.tick_params(labelsize=7)
    if not show_ylabel:
        ax.set_ylabel("")
    ax.grid(False)


def add_roi_slot(fig, subspec, predictors: list[dict], brain_all: pd.DataFrame, roi: str, panel_title: str):
    sg = subspec.subgridspec(2, 2, wspace=0.18, hspace=0.24)
    axes = [fig.add_subplot(sg[i, j]) for i in range(2) for j in range(2)]
    for ax, pred in zip(axes, predictors):
        merged = pred["df"][["subject", pred["xcol"]]].merge(brain_all[["subject", roi]], on="subject", how="inner")
        add_mini_scatter(ax, merged, pred["xcol"], roi, pred["label"], COLORS[pred["label"]], show_ylabel=ax in (axes[0], axes[2]))
        ax.set_xlabel("")
    axes[0].set_title(f"{panel_title}\n{predictors[0]['label']}", loc="left", fontweight="bold", fontsize=9.2, pad=10)
    axes[1].set_title(predictors[1]["label"], fontsize=8.2, pad=4)
    axes[2].set_title(predictors[2]["label"], fontsize=8.2, pad=4)
    axes[3].set_title(predictors[3]["label"], fontsize=8.2, pad=4)
    axes[2].set_xlabel("Predictor")
    axes[3].set_xlabel("Predictor")
    axes[1].set_yticklabels([])
    axes[3].set_yticklabels([])
    ylabel = roi.split("__")[1].replace("rostralmiddlefrontal", "rostral midfrontal")
    axes[0].set_ylabel(ylabel)
    axes[2].set_ylabel(ylabel)
    return axes


def main() -> None:
    quiet_feat = pd.read_csv(RESULTS2 / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    active_feat = pd.read_csv(RESULTS2 / "most_active_hour_acc_defensible_metrics_by_subject.csv")
    rai = pd.read_csv(RESULTS2 / "ra_is_by_subject.csv")
    brain_all = pd.read_csv(RESULTS2 / "all_freesurfer_numeric_features_by_subject.csv")
    global_brain = pd.read_csv(RESULTS2 / "global_aparc_pial_cortical_metrics_by_subject.csv")

    pial_curv_cols = sorted([c for c in brain_all.columns if "aparc_pial" in c and c.endswith("__MeanCurv")])
    dkt_thick_cols = sorted([c for c in brain_all.columns if "aparc_DKTatlas" in c and c.endswith("__ThickAvg")])
    dkt_vol_cols = sorted([c for c in brain_all.columns if "aparc_DKTatlas" in c and c.endswith("__GrayVol")])

    predictors = [
        {"label": "ACC quiet hour", "df": quiet_feat[["subject", "still_run_max_fraction_abs"]].copy(), "xcol": "still_run_max_fraction_abs"},
        {"label": "Most active-hour control", "df": active_feat[["subject", "still_run_max_fraction_abs"]].copy(), "xcol": "still_run_max_fraction_abs"},
        {"label": "RA", "df": rai[["subject", "relative_amplitude"]].copy(), "xcol": "relative_amplitude"},
        {"label": "IS", "df": rai[["subject", "interdaily_stability"]].copy(), "xcol": "interdaily_stability"},
    ]
    pred_order = [p["label"] for p in predictors]
    global_targets = ["global_MeanCurv", "lh_MeanCurv", "rh_MeanCurv"]
    global_corr = build_global_corr_table(predictors, global_brain, global_targets)

    profiles: dict[str, pd.DataFrame] = {}
    for pred in predictors:
        profiles[f"{pred['label']}|pial curv"] = build_profile_from_subject(pred["df"], pred["xcol"], brain_all, pial_curv_cols, pred["label"])
        profiles[f"{pred['label']}|thick"] = build_profile_from_subject(pred["df"], pred["xcol"], brain_all, dkt_thick_cols, pred["label"])
        profiles[f"{pred['label']}|vol"] = build_profile_from_subject(pred["df"], pred["xcol"], brain_all, dkt_vol_cols, pred["label"])

    summary_df, stats_lines = family_stats(profiles, pred_order)

    hit_df = pd.DataFrame(
        [{"predictor": pred, "group": "pial curv", "value": int((profiles[f'{pred}|pial curv']['q'] < 0.05).sum()), "color": COLORS[pred]} for pred in pred_order]
    )
    ecdf_vals = {pred: np.sort(profiles[f"{pred}|pial curv"]["r"].abs().dropna().to_numpy(dtype=float)) for pred in pred_order}
    surf_lh, surf_rh = profile_to_aparc_surface_map(profiles["ACC quiet hour|pial curv"])

    fig = plt.figure(figsize=(18.5, 13.2), facecolor="white")
    outer = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.18], height_ratios=[1.15, 0.86], wspace=0.28, hspace=0.26)

    axA = fig.add_subplot(outer[0, 0])
    add_global_panel(axA, global_corr, pred_order)

    add_roi_slot(fig, outer[0, 1], predictors, brain_all, "lh_aparc_pial__precuneus__MeanCurv", "B  Precuneus exemplar")
    add_roi_slot(fig, outer[0, 2], predictors, brain_all, "lh_aparc_pial__rostralmiddlefrontal__MeanCurv", "C  Frontal exemplar")

    axD = fig.add_subplot(outer[1, 0])
    add_grouped_barplot(axD, summary_df, "D  Family-level comparison", "Mean |r| across ROIs", ylim=(0, 0.40))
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

    mid = outer[1, 1].subgridspec(2, 1, height_ratios=[0.56, 0.44], hspace=0.32)
    axE = fig.add_subplot(mid[0, 0])
    add_grouped_barplot(axE, hit_df, "E  Curvature-family FDR discoveries", "q < 0.05 ROI count", ylim=(0, max(40, hit_df["value"].max() + 4)))
    axF = fig.add_subplot(mid[1, 0])
    for pred in pred_order:
        vals = ecdf_vals[pred]
        yy = np.arange(1, len(vals) + 1) / len(vals)
        axF.plot(vals, yy, lw=1.8, color=COLORS[pred], label=pred)
    axF.set_xlim(0, 0.65)
    axF.set_ylim(0, 1.02)
    axF.set_xlabel("|correlation|")
    axF.set_ylabel("ECDF")
    axF.set_title("F  ROI-wise curvature effect-size distributions", loc="left", fontweight="bold", fontsize=10)
    axF.grid(False)
    axF.legend(frameon=False, fontsize=6.8, loc="lower right")

    surf_container = outer[1, 2].subgridspec(2, 2, wspace=0.02, hspace=0.02)
    surf_titles = ["G  Quiet-hour ACC vs pial curvature\nLH lateral", "LH medial", "RH lateral", "RH medial"]
    surf_views = [("lh", 180, 0), ("lh", 0, 0), ("rh", 0, 0), ("rh", 180, 0)]
    surf_axes = []
    for i, (hemi, azim, elev) in enumerate(surf_views):
        ax = fig.add_subplot(surf_container[i // 2, i % 2], projection="3d")
        surf_axes.append(ax)
        draw_surface(ax, LH_SURF if hemi == "lh" else RH_SURF, surf_lh if hemi == "lh" else surf_rh, azim, elev, surf_titles[i], zoom=0.72)
    add_shared_colorbar(fig, surf_axes[-1])

    fig.suptitle("Figure 2. Primary result: quiet-hour accelerometry microstructure outperforms circadian summary metrics for cortical geometry", y=0.992, fontweight="bold", fontsize=15.5)

    out_base = OUTDIR / "Figure2_updated"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
