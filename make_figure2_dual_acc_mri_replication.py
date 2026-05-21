from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.colors import to_hex
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd
import seaborn as sns


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"
FSAVERAGE = Path(r"C:\shared\smartwatch_data\t1s\fsaverage")

MERGED = OUT_DIR / "circadian_metrics_vs_global_brain_merged.csv"
POOLED_SUBJECTS = OUT_DIR / "combined_zscore_ra_curv_subject_table.csv"
POOLED_SUMMARY = OUT_DIR / "combined_zscore_ra_curv_summary.csv"
MODEL_TABLE = OUT_DIR / "circadian_vs_global_brain_age_sex_models.csv"
ROI_RESULTS = OUT_DIR / "pooled_ra_vs_roi_meancurv_68_results.csv"

FIG_PNG = OUT_DIR / "Figure2_dual_ACCMRI_cohort_replication.png"
FIG_PDF = OUT_DIR / "Figure2_dual_ACCMRI_cohort_replication.pdf"

DATASET_COLORS = {"npj": "#1f5a91", "ds006131": "#c43d2f"}
POOLED_COLOR = "#222222"


def add_round_box(ax, xy, width, height, title, body_lines, facecolor, edgecolor="#333333", title_color="white"):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=edgecolor,
        facecolor=facecolor,
        alpha=0.95,
        transform=ax.transAxes,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + 0.03 * width,
        xy[1] + height - 0.18 * height,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color=title_color,
        weight="bold",
    )
    body = "\n".join(body_lines)
    ax.text(
        xy[0] + 0.03 * width,
        xy[1] + height - 0.35 * height,
        body,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="white" if np.mean(colors.to_rgb(facecolor)) < 0.55 else "black",
        linespacing=1.4,
    )


def extract_roi_name(roi_col: str) -> tuple[str, str]:
    hemi = roi_col[:2]
    roi = roi_col.split("__")[1]
    return hemi, roi


def build_vertex_values(hemi: str, roi_betas: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coords, faces = fsio.read_geometry(str(FSAVERAGE / "surf" / f"{hemi}.inflated"))
    labels, ctab, names = fsio.read_annot(str(FSAVERAGE / "label" / f"{hemi}.aparc.annot"))
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]
    label_to_name = {ctab[i, -1]: names[i] for i in range(len(names))}

    vertex_values = np.full(len(labels), np.nan, dtype=float)
    sig_masks: dict[str, np.ndarray] = {}
    for label_id, name in label_to_name.items():
        mask = labels == label_id
        if name in roi_betas:
            vertex_values[mask] = roi_betas[name]
            sig_masks[name] = mask
    return coords, faces, labels, vertex_values, sig_masks


def boundary_points(coords: np.ndarray, faces: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mixed = mask[faces].sum(axis=1)
    boundary_faces = faces[(mixed > 0) & (mixed < 3)]
    if len(boundary_faces) == 0:
        return np.empty((0, 3))
    verts = np.unique(boundary_faces.ravel())
    return coords[verts]


def draw_surface(ax, hemi: str, roi_beta_map: dict[str, float], sig_rois: set[str], cmap, norm, title: str):
    coords, faces, labels, vertex_values, sig_masks = build_vertex_values(hemi, roi_beta_map)
    valid = np.isfinite(vertex_values)
    fill_value = 0.0 if not valid.any() else np.nanmean(vertex_values[valid])
    vertex_values = np.where(np.isfinite(vertex_values), vertex_values, fill_value)
    face_values = vertex_values[faces].mean(axis=1)
    face_colors = cmap(norm(face_values))

    poly = Poly3DCollection(coords[faces], facecolors=face_colors, edgecolors="none", linewidths=0)
    ax.add_collection3d(poly)

    for roi in sig_rois:
        if roi not in sig_masks:
            continue
        pts = boundary_points(coords, faces, sig_masks[roi])
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.2, c="black", alpha=0.75)

    ax.set_title(title, fontsize=10, pad=2)
    ax.set_axis_off()
    ax.view_init(elev=8, azim=180 if hemi == "lh" else 0)
    max_range = (coords.max(axis=0) - coords.min(axis=0)).max() / 2
    mid = coords.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)


def main() -> None:
    sns.set_theme(style="whitegrid", context="talk")

    merged = pd.read_csv(MERGED)
    pooled_subjects = pd.read_csv(POOLED_SUBJECTS)
    pooled_summary = pd.read_csv(POOLED_SUMMARY).iloc[0]
    model_table = pd.read_csv(MODEL_TABLE)
    roi_results = pd.read_csv(ROI_RESULTS).sort_values(["p_ra", "roi"]).reset_index(drop=True)

    merged["ra_z_within_dataset"] = merged.groupby("dataset")["relative_amplitude"].transform(lambda s: (s - s.mean()) / s.std(ddof=0))

    forest = model_table[
        (model_table["brain_metric"] == "global_MeanCurv")
        & (model_table["circadian_metric"] == "relative_amplitude")
    ].copy()
    pooled_row = {
        "dataset": "pooled",
        "beta_circ_z": float(pooled_summary["reg_beta_ra_z"]),
        "p_circ": float(pooled_summary["reg_p_ra"]),
        "t_circ": float(pooled_summary["reg_t_ra"]),
    }
    forest = pd.concat([forest, pd.DataFrame([pooled_row])], ignore_index=True)
    forest["se"] = forest["beta_circ_z"].abs() / forest["t_circ"].abs()
    forest["ci_low"] = forest["beta_circ_z"] - 1.96 * forest["se"]
    forest["ci_high"] = forest["beta_circ_z"] + 1.96 * forest["se"]
    forest["label"] = forest["dataset"].map({"npj": "NPJ", "ds006131": "ds006131", "pooled": "Pooled"})

    top15 = roi_results.head(15).copy()
    top15["roi_short"] = (
        top15["roi"]
        .str.replace("_aparc_pial__", " ", regex=False)
        .str.replace("__MeanCurv", "", regex=False)
        .str.replace("lh_", "L ", regex=False)
        .str.replace("rh_", "R ", regex=False)
    )
    top15["is_sig"] = top15["q_ra"] < 0.05

    roi_beta_map = {"lh": {}, "rh": {}}
    sig_rois_by_hemi = {"lh": set(), "rh": set()}
    sig_roi_names = set()
    for _, row in roi_results.iterrows():
        hemi, roi = extract_roi_name(row["roi"])
        roi_beta_map[hemi][roi] = float(row["beta_ra_z"])
        if float(row["q_ra"]) < 0.05:
            sig_rois_by_hemi[hemi].add(roi)
            sig_roi_names.add(row["roi"])

    vmax = float(np.nanmax(np.abs(roi_results["beta_ra_z"])))
    norm = colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = cm.get_cmap("RdBu_r")

    fig = plt.figure(figsize=(19, 14))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.1, 1.0, 1.45], width_ratios=[1.2, 1.2, 1.0, 1.1], hspace=0.34, wspace=0.32)

    # Panel A
    axA = fig.add_subplot(gs[0, 0:2])
    axA.set_axis_off()
    axA.set_title("A  Dataset schematic", loc="left", fontsize=15, fontweight="bold", pad=10)
    add_round_box(
        axA,
        (0.02, 0.18),
        0.34,
        0.58,
        "NPJ smartwatch + MRI",
        [
            "n = 50 / 52",
            "raw smartwatch ACC / PPG / gravity",
            "FreeSurfer cortical metrics",
        ],
        facecolor="#2a6f97",
    )
    add_round_box(
        axA,
        (0.40, 0.18),
        0.34,
        0.58,
        "ds006131 GeneActiv + MRI",
        [
            "n = 42 / 49 usable actigraphy, 51 MRI",
            "raw wrist actigraphy",
            "FreeSurfer cortical metrics",
        ],
        facecolor="#c44536",
    )
    add_round_box(
        axA,
        (0.78, 0.24),
        0.20,
        0.46,
        "Shared harmonized model",
        [
            "within-dataset z-scoring",
            "RA / circadian robustness",
            "cortical mean curvature",
            "covariates: age, sex, dataset",
        ],
        facecolor="#e9ecef",
        title_color="black",
    )
    for start in [(0.36, 0.47), (0.74, 0.47)]:
        arrow = FancyArrowPatch(
            start,
            (0.78, 0.47),
            transform=axA.transAxes,
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=1.5,
            color="#444444",
        )
        axA.add_patch(arrow)

    # Panel B
    subgsB = gs[0, 2:4].subgridspec(1, 2, wspace=0.30)
    axB1 = fig.add_subplot(subgsB[0, 0])
    axB2 = fig.add_subplot(subgsB[0, 1])
    axB1.set_title("B  RA distributions / harmonization", loc="left", fontsize=15, fontweight="bold", pad=10)
    sns.violinplot(data=merged, x="dataset", y="relative_amplitude", palette=DATASET_COLORS, ax=axB1, inner="box", cut=0)
    axB1.set_xlabel("")
    axB1.set_ylabel("Raw RA")
    axB1.set_xticklabels(["NPJ RA", "ds006131 RA"])
    axB1.grid(True, axis="y", alpha=0.25)

    sns.violinplot(data=merged, x="dataset", y="ra_z_within_dataset", palette=DATASET_COLORS, ax=axB2, inner="box", cut=0)
    axB2.axhline(0, color="#555555", linestyle="--", linewidth=1)
    axB2.set_xlabel("")
    axB2.set_ylabel("Within-dataset z-scored RA")
    axB2.set_xticklabels(["NPJ z-RA", "ds006131 z-RA"])
    axB2.grid(True, axis="y", alpha=0.25)

    # Panel C
    axC = fig.add_subplot(gs[1, 0:2])
    axC.set_title("C  Main global result", loc="left", fontsize=15, fontweight="bold", pad=10)
    for dataset, color in DATASET_COLORS.items():
        sub = pooled_subjects[pooled_subjects["dataset"] == dataset]
        axC.scatter(sub["ra_z_within_dataset"], sub["curv_z_within_dataset"], s=42, alpha=0.75, color=color, label=dataset)
        coef = np.polyfit(sub["ra_z_within_dataset"], sub["curv_z_within_dataset"], 1)
        xs = np.linspace(sub["ra_z_within_dataset"].min(), sub["ra_z_within_dataset"].max(), 100)
        axC.plot(xs, coef[0] * xs + coef[1], color=color, alpha=0.35, linewidth=2)
    coef_all = np.polyfit(pooled_subjects["ra_z_within_dataset"], pooled_subjects["curv_z_within_dataset"], 1)
    xs = np.linspace(pooled_subjects["ra_z_within_dataset"].min(), pooled_subjects["ra_z_within_dataset"].max(), 200)
    axC.plot(xs, coef_all[0] * xs + coef_all[1], color=POOLED_COLOR, linewidth=3)
    axC.set_xlabel("RA z-score")
    axC.set_ylabel("Global cortical mean curvature z-score")
    axC.legend(frameon=False, title="")
    axC.grid(True, alpha=0.25)
    txt = (
        f"pooled r = {pooled_summary['pearson_r']:.3f}, p = {pooled_summary['pearson_p']:.4f}\n"
        f"adjusted beta = +{pooled_summary['reg_beta_ra_z']:.3f}, p = {pooled_summary['reg_p_ra']:.4f}\n"
        f"n = {int(pooled_summary['n'])}"
    )
    axC.text(0.03, 0.97, txt, transform=axC.transAxes, ha="left", va="top", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#777777", alpha=0.92))

    # Panel D
    axD = fig.add_subplot(gs[1, 2])
    axD.set_title("D  Cohort-specific effect direction", loc="left", fontsize=15, fontweight="bold", pad=10)
    forest = forest.set_index("label").loc[["NPJ", "ds006131", "Pooled"]].reset_index()
    y = np.arange(len(forest))[::-1]
    colors_f = [DATASET_COLORS["npj"], DATASET_COLORS["ds006131"], POOLED_COLOR]
    for i, row in forest.iterrows():
        axD.plot([row["ci_low"], row["ci_high"]], [y[i], y[i]], color=colors_f[i], linewidth=2)
        axD.scatter(row["beta_circ_z"], y[i], color=colors_f[i], s=70, zorder=3)
        axD.text(row["ci_high"] + 0.01, y[i], f"p={row['p_circ']:.3g}", va="center", fontsize=10)
    axD.axvline(0, color="#555555", linestyle="--", linewidth=1)
    axD.set_yticks(y)
    axD.set_yticklabels(forest["label"])
    axD.set_xlabel("Beta for RA -> global MeanCurv")
    axD.set_ylim(-0.6, len(y) - 0.4)
    axD.grid(True, axis="x", alpha=0.25)

    # Panel E
    outerE = gs[1:, 2].subgridspec(2, 1, height_ratios=[12, 1], hspace=0.05)
    subgsE = outerE[0].subgridspec(1, 2, wspace=0.0)
    axE_lh = fig.add_subplot(subgsE[0, 0], projection="3d")
    axE_rh = fig.add_subplot(subgsE[0, 1], projection="3d")
    axE_lh.text2D(-0.08, 1.05, "E  Regional cortical map", transform=axE_lh.transAxes, fontsize=15, fontweight="bold")
    draw_surface(axE_lh, "lh", roi_beta_map["lh"], sig_rois_by_hemi["lh"], cmap, norm, "Left lateral")
    draw_surface(axE_rh, "rh", roi_beta_map["rh"], sig_rois_by_hemi["rh"], cmap, norm, "Right lateral")
    cax = fig.add_subplot(outerE[1, 0])
    smap = ScalarMappable(norm=norm, cmap=cmap)
    smap.set_array([])
    cb = fig.colorbar(smap, cax=cax, orientation="horizontal")
    cb.set_label("Pooled RA -> ROI MeanCurv beta")

    # Panel F
    axF = fig.add_subplot(gs[1:, 3])
    axF.set_title("F  Ranked ROI plot", loc="left", fontsize=15, fontweight="bold", pad=10)
    y = np.arange(len(top15))
    axF.hlines(y, 0, top15["beta_ra_z"], color=np.where(top15["is_sig"], "#222222", "#888888"), linewidth=2)
    axF.scatter(top15["beta_ra_z"], y, c=np.where(top15["is_sig"], "#d62828", "#555555"), s=np.where(top15["is_sig"], 55, 38), zorder=3)
    axF.axvline(0, color="#555555", linestyle="--", linewidth=1)
    axF.set_yticks(y)
    axF.set_yticklabels(top15["roi_short"], fontsize=9)
    axF.invert_yaxis()
    axF.set_xlabel("Beta")
    axF.grid(True, axis="x", alpha=0.25)
    for yi, (_, row) in zip(y, top15.iterrows()):
        lab = f"q={row['q_ra']:.3f}" if row["is_sig"] else f"p={row['p_ra']:.3g}"
        axF.text(row["beta_ra_z"] + 0.01, yi, lab, va="center", fontsize=8)

    fig.suptitle(
        "Figure 2. Dual ACC-MRI cohort replication of circadian robustness and cortical morphology",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.008,
        "Message: the RA-curvature link replicates in direction across two independent actigraphy+MRI cohorts, survives harmonization, and localizes to specific cortical parcels.",
        ha="center",
        fontsize=11,
    )

    fig.savefig(FIG_PNG, dpi=320, bbox_inches="tight")
    fig.savefig(FIG_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {FIG_PNG}")
    print(f"Saved: {FIG_PDF}")


if __name__ == "__main__":
    main()
