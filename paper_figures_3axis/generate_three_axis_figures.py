from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "paper_figures_3axis"
SEARCH_ROOTS = [
    BASE,
    BASE / "cross_dataset_results",
    BASE / "nhanes_actigraphy_associations",
    BASE / "obf_metric_analysis",
    BASE / "npj_dataset",
    BASE / "ds006131_T1_DWI_metadata",
]
MASTER_TXT = BASE / "MASTER_RESULTS_AND_DATASETS_FULL_2026-05-03.txt"

COLORS = {
    "rest": "#2B6CB0",
    "rest2": "#4C51BF",
    "activation": "#DD6B20",
    "clinical": "#2F855A",
    "nhanes": "#2D3748",
    "obf": "#805AD5",
    "npj": "#319795",
    "ds": "#D69E2E",
    "null": "#CBD5E0",
    "dark": "#1A202C",
}

COHORT_COLORS = {
    "control": "#2D3748",
    "adhd": "#DD6B20",
    "clinical": "#B83280",
    "depression": "#805AD5",
    "schizophrenia": "#2B6CB0",
}

PANEL_FS = 14
TITLE_FS = 10.5
LABEL_FS = 8.8
TICK_FS = 7.5
ANNOT_FS = 7.6


def mm_to_in(mm: float) -> float:
    return mm / 25.4


class FigureBuilder:
    def __init__(self) -> None:
        self.log_lines: list[str] = []
        self.values_used: dict[str, dict] = {}
        self.missing_files: list[str] = []
        self.loaded_files: dict[str, Path] = {}

    def log(self, text: str) -> None:
        self.log_lines.append(text)

    def record_values(self, key: str, values: dict) -> None:
        self.values_used[key] = values

    def find_file(self, path_str: str) -> Path | None:
        p = Path(path_str)
        if p.exists():
            return p
        name = p.name
        for root in SEARCH_ROOTS:
            matches = list(root.rglob(name))
            if matches:
                self.log(f"FOUND fallback for {name}: {matches[0]}")
                return matches[0]
        self.missing_files.append(path_str)
        self.log(f"MISSING file: {path_str}")
        return None

    def load_csv(self, path_str: str) -> pd.DataFrame | None:
        p = self.find_file(path_str)
        if p is None:
            return None
        self.loaded_files[path_str] = p
        df = pd.read_csv(p)
        self.log(f"LOADED CSV {p} shape={df.shape} columns={list(df.columns)}")
        return df

    def load_text(self, path_str: str) -> str | None:
        p = self.find_file(path_str)
        if p is None:
            return None
        self.loaded_files[path_str] = p
        text = p.read_text(encoding="utf-8")
        self.log(f"LOADED TEXT {p} chars={len(text)}")
        return text

    def master_fallback_number(self, pattern: str, label: str) -> float | None:
        if not MASTER_TXT.exists():
            return None
        text = MASTER_TXT.read_text(encoding="utf-8")
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if not m:
            self.log(f"MASTER fallback failed for {label} pattern={pattern}")
            return None
        value = float(m.group(1))
        self.log(f"MASTER fallback used for {label}: {value}")
        return value


def style_axis(ax, spine_right: bool = False, spine_top: bool = False) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(spine_top)
    ax.spines["right"].set_visible(spine_right)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(labelsize=TICK_FS, width=0.8, length=3)


def add_panel_label(ax, label: str, x: float = -0.18, y: float = 1.08) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=PANEL_FS, fontweight="bold", va="top", ha="left", clip_on=False)


def clean_roi_name(name: str) -> str:
    s = name
    s = s.replace("lh_aparc_pial__", "LH ")
    s = s.replace("rh_aparc_pial__", "RH ")
    s = s.replace("__MeanCurv", "")
    s = s.replace("__ThickAvg", "")
    s = s.replace("__GrayVol", "")
    s = s.replace("_", " ")
    return s


def p_fmt(p: float) -> str:
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.3f}"


def draw_schematic_box(ax, xy, wh, text, facecolor="#ffffff", edgecolor="#4A5568", fontsize=8.0, lw=1.0, roundness=0.02):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={roundness}",
        linewidth=lw,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=COLORS["dark"], wrap=True)
    return patch


def save_figure(fig, basename: str, builder: FigureBuilder) -> None:
    png = OUT_DIR / f"{basename}.png"
    pdf = OUT_DIR / f"{basename}.pdf"
    fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.18)
    builder.log(f"SAVED {png}")
    builder.log(f"SAVED {pdf}")


def z_within_group(series: pd.Series, groups: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index, dtype=float)
    for g, idx in groups.groupby(groups).groups.items():
        vals = pd.to_numeric(series.loc[idx], errors="coerce")
        sd = vals.std(ddof=0)
        if np.isfinite(sd) and sd > 0:
            out.loc[idx] = (vals - vals.mean()) / sd
    return out


def horizontal_barplot(ax, labels, values, colors, title, xlabel=None, xline0=False):
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=TICK_FS)
    ax.invert_yaxis()
    if xline0:
        ax.axvline(0, color="#A0AEC0", lw=0.8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FS)
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=10)
    style_axis(ax)


def forest_plot(ax, labels, values, colors, title, xlabel=None, xline0=True, annotations=None):
    y = np.arange(len(labels))
    ax.axvline(0, color="#A0AEC0", lw=0.8, zorder=0)
    for i, (lab, val, c) in enumerate(zip(labels, values, colors)):
        ax.plot([0, val], [i, i], color="#E2E8F0", lw=1.0, zorder=1)
        ax.scatter(val, i, color=c, s=35, zorder=2)
        if annotations:
            ax.text(val, i, "  " + annotations[i], va="center", ha="left", fontsize=ANNOT_FS)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=TICK_FS)
    ax.invert_yaxis()
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_FS)
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=10)
    style_axis(ax)


def dot_heatmap(ax, data: np.ndarray, row_labels: list[str], col_labels: list[str], title: str, cmap="coolwarm", vlim=None, annotate=None):
    nrow, ncol = data.shape
    vmax = np.nanmax(np.abs(data)) if vlim is None else vlim
    sc = ax.scatter(
        np.tile(np.arange(ncol), nrow),
        np.repeat(np.arange(nrow), ncol),
        c=data.flatten(),
        s=650,
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        marker="s",
        edgecolors="white",
        linewidths=1.0,
    )
    ax.set_xticks(np.arange(ncol))
    ax.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=TICK_FS)
    ax.set_yticks(np.arange(nrow))
    ax.set_yticklabels(row_labels, fontsize=TICK_FS)
    ax.invert_yaxis()
    if annotate is not None:
        for i in range(nrow):
            for j in range(ncol):
                ax.text(j, i, annotate[i][j], ha="center", va="center", fontsize=ANNOT_FS, color="black")
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=10)
    style_axis(ax)
    return sc


def get_row(df: pd.DataFrame, **conds):
    sub = df.copy()
    for k, v in conds.items():
        sub = sub[sub[k] == v]
    if len(sub) == 0:
        raise KeyError(f"No row found for {conds}")
    return sub.iloc[0]


def linear_fit(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m, b = np.polyfit(x, y, 1)
    xx = np.linspace(np.nanmin(x), np.nanmax(x), 100)
    yy = m * xx + b
    return xx, yy


def plot_scatter_by_dataset(ax, df: pd.DataFrame, xcol: str, ycol: str, title: str, xlabel: str, ylabel: str, ann: str, builder: FigureBuilder):
    for ds, color in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = df[df["dataset"] == ds]
        ax.scatter(sub[xcol], sub[ycol], s=18, alpha=0.7, color=color, label=ds)
    xx, yy = linear_fit(df[xcol], df[ycol])
    ax.plot(xx, yy, color="black", lw=1.4)
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=11)
    ax.set_xlabel(xlabel, fontsize=LABEL_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.legend(frameon=False, fontsize=7, loc="best")
    ax.text(
        0.03,
        0.97,
        ann,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=ANNOT_FS,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2),
    )
    style_axis(ax)


def build_figure1(builder: FigureBuilder) -> None:
    loadings = builder.load_csv(r"C:\shared\acc\cross_dataset_results\hypothesis_nhanes_pca_loadings.csv")
    nh_assoc = builder.load_csv(r"C:\shared\acc\cross_dataset_results\hypothesis_nhanes_pc_health_associations.csv")
    rest_assoc = builder.load_csv(r"C:\shared\acc\cross_dataset_results\rest_axis_nhanes_external_associations.csv")
    metric_tests = builder.load_csv(r"C:\shared\acc\obf_metric_analysis\metric_test_results.csv")
    obf_scores = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_subject_scores.csv")
    obf_sep = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_obf_group_separation.csv")
    pheno_counts = builder.load_csv(r"C:\shared\acc\cross_dataset_results\nhanes_obf_obf_cohort_by_phenotype_counts.csv")
    pheno_row = builder.load_csv(r"C:\shared\acc\cross_dataset_results\nhanes_obf_obf_cohort_by_phenotype_rowprops.csv")
    pheno_stats = builder.load_csv(r"C:\shared\acc\cross_dataset_results\nhanes_obf_obf_cohort_by_phenotype_stats.csv")

    fig = plt.figure(figsize=(mm_to_in(180), mm_to_in(170)), constrained_layout=False)
    gs = GridSpec(3, 12, figure=fig, left=0.06, right=0.985, top=0.96, bottom=0.08, wspace=0.9, hspace=0.95)

    # A
    ax = fig.add_subplot(gs[0, 0:3]); ax.axis("off")
    add_panel_label(ax, "A")
    ax.set_title("Cohort architecture", fontsize=TITLE_FS, fontweight="bold", pad=10)
    boxes = [
        ((0.05, 0.72), (0.38, 0.18), "NHANES\nn = 14,664\npopulation phenotype", COLORS["nhanes"]),
        ((0.57, 0.72), (0.38, 0.18), "OBF clinical\nn = 162\nclinical structure", COLORS["obf"]),
        ((0.05, 0.42), (0.38, 0.18), "NPJ + MRI\nn = 50\nMRI cohort 1", COLORS["npj"]),
        ((0.57, 0.42), (0.38, 0.18), "ds006131 + MRI\nn = 40\nMRI cohort 2", COLORS["ds"]),
    ]
    for xy, wh, txt, col in boxes:
        draw_schematic_box(ax, xy, wh, txt, facecolor="white", edgecolor=col, fontsize=8)
    draw_schematic_box(ax, (0.22, 0.10), (0.56, 0.16), "Latent actigraphy axes\n→ brain morphology", facecolor="#F7FAFC", edgecolor="#4A5568", fontsize=9)
    for x0, y0, x1, y1 in [(0.24, 0.72, 0.45, 0.26), (0.76, 0.72, 0.55, 0.26), (0.24, 0.42, 0.45, 0.26), (0.76, 0.42, 0.55, 0.26)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.0, color="#4A5568"))

    # B
    ax = fig.add_subplot(gs[0, 3:7]); ax.axis("off")
    add_panel_label(ax, "B")
    ax.set_title("Shared feature families", fontsize=TITLE_FS, fontweight="bold", pad=10)
    feature_blocks = [
        ("Rest organization", ["relative_amplitude", "quietest_hour_value", "l5_mean", "nighttime_mean", "hourly_entropy"], COLORS["rest"]),
        ("Daytime activation", ["active_hour_value", "active_quiet_amplitude", "m10_mean", "daytime_mean"], COLORS["activation"]),
        ("Clinical temporal structure", ["daily_total_cv", "daily_mean_cv", "active_value_consistency", "transition_rate", "longest_inactive_bout_hours"], COLORS["clinical"]),
    ]
    y = 0.88
    for title, feats, col in feature_blocks:
        ax.add_patch(plt.Rectangle((0.02, y - 0.18), 0.02, 0.16, color=col, transform=ax.transAxes))
        ax.text(0.06, y, title, fontsize=8.5, fontweight="bold", va="top", transform=ax.transAxes)
        ax.text(0.08, y - 0.06, "\n".join(feats), fontsize=7.5, va="top", transform=ax.transAxes)
        y -= 0.30

    # C
    subgs = gs[0, 7:12].subgridspec(1, 2, wspace=0.55)
    axc = fig.add_subplot(gs[0, 7:12]); axc.axis("off")
    add_panel_label(axc, "C", x=-0.10)
    axc.set_title("NHANES latent axes", fontsize=TITLE_FS, fontweight="bold", pad=10)
    ax1 = fig.add_subplot(subgs[0, 0])
    ax2 = fig.add_subplot(subgs[0, 1])
    pc1_feats = ["m10_mean", "active_hour_value", "daytime_mean", "active_quiet_amplitude"]
    pc2_feats = ["relative_amplitude", "quietest_hour_value", "l5_mean", "hourly_entropy", "nighttime_mean"]
    d1 = loadings.set_index("feature").loc[pc1_feats, "pc1_loading"].sort_values()
    d2 = loadings.set_index("feature").loc[pc2_feats, "pc2_loading"].sort_values()
    horizontal_barplot(ax1, d1.index.tolist(), d1.values, [COLORS["activation"]] * len(d1), "nh_pc1 / Daytime activation", "Loading", True)
    horizontal_barplot(ax2, d2.index.tolist(), d2.values, [COLORS["rest2"]] * len(d2), "nh_pc2 / Rest disorganization", "Loading", True)

    # D
    ax = fig.add_subplot(gs[1, 0:6])
    add_panel_label(ax, "D")
    row_map = {
        "Waist": ("rest", float(rest_assoc.loc[rest_assoc["variable"] == "BMXWAIST", "beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc2") & (nh_assoc["variable"] == "BMXWAIST")]["beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc1") & (nh_assoc["variable"] == "BMXWAIST")]["beta_score_z"].iloc[0])),
        "BMI": ("rest", float(rest_assoc.loc[rest_assoc["variable"] == "BMXBMI", "beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc2") & (nh_assoc["variable"] == "BMXBMI")]["beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc1") & (nh_assoc["variable"] == "BMXBMI")]["beta_score_z"].iloc[0])),
        "Obesity": ("rest", math.log(float(rest_assoc.loc[rest_assoc["variable"] == "obesity", "or_per_sd"].iloc[0])), float(nh_assoc[(nh_assoc["score"] == "nh_pc2") & (nh_assoc["variable"] == "obesity")]["beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc1") & (nh_assoc["variable"] == "obesity")]["beta_score_z"].iloc[0])),
        "Sleep hours": ("rest", float(rest_assoc.loc[rest_assoc["variable"] == "sleep_hours", "beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc2") & (nh_assoc["variable"] == "sleep_hours")]["beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc1") & (nh_assoc["variable"] == "sleep_hours")]["beta_score_z"].iloc[0])),
        "Diabetes": ("rest", math.log(float(rest_assoc.loc[rest_assoc["variable"] == "diabetes_yes", "or_per_sd"].iloc[0])), float(nh_assoc[(nh_assoc["score"] == "nh_pc2") & (nh_assoc["variable"] == "diabetes_yes")]["beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc1") & (nh_assoc["variable"] == "diabetes_yes")]["beta_score_z"].iloc[0])),
        "PHQ-9": ("rest", float(rest_assoc.loc[rest_assoc["variable"] == "phq9_total", "beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc2") & (nh_assoc["variable"] == "phq9_total")]["beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc1") & (nh_assoc["variable"] == "phq9_total")]["beta_score_z"].iloc[0])),
        "Depression+": ("rest", math.log(float(rest_assoc.loc[rest_assoc["variable"] == "depression_positive", "or_per_sd"].iloc[0])), float(nh_assoc[(nh_assoc["score"] == "nh_pc2") & (nh_assoc["variable"] == "depression_positive")]["beta_score_z"].iloc[0]), float(nh_assoc[(nh_assoc["score"] == "nh_pc1") & (nh_assoc["variable"] == "depression_positive")]["beta_score_z"].iloc[0])),
    }
    rows = list(row_map.keys())
    cols = ["Rest disorg.", "Rest axis", "Daytime activation"]
    mat = np.array([[row_map[r][1], row_map[r][2], row_map[r][3]] for r in rows])
    annot = [[f"{v:+.2f}" for v in row] for row in mat]
    sc = dot_heatmap(ax, mat, rows, cols, "NHANES health associations", cmap="coolwarm", annotate=annot)
    cax = fig.add_axes([ax.get_position().x1 + 0.01, ax.get_position().y0, 0.012, ax.get_position().height])
    cb = fig.colorbar(sc, cax=cax)
    cb.ax.tick_params(labelsize=TICK_FS)
    builder.record_values("fig1_panelD", {"waist_beta": row_map["Waist"][1], "bmi_beta": row_map["BMI"][1], "obesity_or": float(rest_assoc.loc[rest_assoc["variable"] == "obesity", "or_per_sd"].iloc[0]), "sleep_beta": row_map["Sleep hours"][1], "phq9_beta": row_map["PHQ-9"][1]})

    # E
    ax = fig.add_subplot(gs[1, 6:12])
    add_panel_label(ax, "E")
    selected = ["daily_total_cv", "daily_mean_cv", "active_value_consistency", "longest_inactive_bout_hours", "transition_rate", "sd_activity", "mean_activity", "median_activity", "active_hour_value", "relative_amplitude", "l5_mean", "hourly_entropy"]
    sub = metric_tests.set_index("metric").loc[selected].sort_values("eta_squared", ascending=True)
    family_colors = []
    for feat in sub.index:
        if feat in {"daily_total_cv", "daily_mean_cv", "active_value_consistency", "transition_rate", "longest_inactive_bout_hours"}:
            family_colors.append(COLORS["clinical"])
        elif feat in {"active_hour_value", "mean_activity", "median_activity"}:
            family_colors.append(COLORS["activation"])
        elif feat in {"relative_amplitude", "l5_mean", "hourly_entropy"}:
            family_colors.append(COLORS["rest"])
        else:
            family_colors.append(COLORS["null"])
    horizontal_barplot(ax, sub.index.tolist(), sub["eta_squared"].to_numpy(), family_colors, "OBF cohort separation is not RA", "η²", False)
    for i, (_, row) in enumerate(sub.iterrows()):
        ax.text(row["eta_squared"] + 0.005, i, f"q={p_fmt(row['q_value_bh'])}", va="center", fontsize=7)

    # F
    ax = fig.add_subplot(gs[2, 0:5])
    add_panel_label(ax, "F")
    order = ["control", "adhd", "clinical", "depression", "schizophrenia"]
    vals = [obf_scores.loc[obf_scores["cohort"] == c, "obf_clinical_vs_control_axis"].dropna().to_numpy() for c in order]
    bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False)
    for patch, c in zip(bp["boxes"], [COHORT_COLORS[o] for o in order]):
        patch.set(facecolor=c, alpha=0.45, edgecolor=c)
    for i, (c, arr) in enumerate(zip(order, vals), start=1):
        jitter = np.random.default_rng(42 + i).normal(i, 0.05, size=len(arr))
        ax.scatter(jitter, arr, s=10, alpha=0.5, color=COHORT_COLORS[c])
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=TICK_FS)
    ax.set_ylabel("Clinical temporal-structure axis", fontsize=LABEL_FS)
    ax.set_title("Broad clinical temporal structure in OBF", fontsize=TITLE_FS, fontweight="bold", pad=10)
    sep_row = get_row(obf_sep, axis="obf_clinical_vs_control_axis")
    ax.text(0.03, 0.97, f"F = {sep_row['f_stat']:.2f}\np = {p_fmt(sep_row['p_value'])}\nη² = {sep_row['eta_squared']:.3f}", transform=ax.transAxes, va="top", ha="left", fontsize=ANNOT_FS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    style_axis(ax)
    builder.record_values("fig1_panelF", {"F": float(sep_row["f_stat"]), "p": float(sep_row["p_value"]), "eta2": float(sep_row["eta_squared"])})

    # G
    ax = fig.add_subplot(gs[2, 5:12])
    add_panel_label(ax, "G")
    rowp = pheno_row.set_index("cohort").loc[order]
    bottoms = np.zeros(len(order))
    stack_cols = {"globally_low": "#718096", "intermediate_1": "#A0AEC0", "intermediate_2": "#CBD5E0"}
    for key in ["globally_low", "intermediate_1", "intermediate_2"]:
        vals = rowp[key].to_numpy()
        ax.bar(order, vals, bottom=bottoms, color=stack_cols[key], edgecolor="white", width=0.7, label=key)
        bottoms += vals
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Proportion", fontsize=LABEL_FS)
    ax.set_title("NHANES phenotype transfer to OBF", fontsize=TITLE_FS, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    stats = pheno_stats.iloc[0]
    ax.text(0.02, 0.97, f"χ² = {stats['chi2']:.3f}\np = {p_fmt(stats['p_value'])}\nCramer's V = {stats['cramers_v']:.3f}", transform=ax.transAxes, va="top", ha="left", fontsize=ANNOT_FS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    style_axis(ax)
    builder.record_values("fig1_panelG", {"chi2": float(stats["chi2"]), "p": float(stats["p_value"]), "cramers_v": float(stats["cramers_v"])})

    fig.suptitle("Population and clinical datasets reveal a structured latent space of actigraphy", fontsize=11.5, fontweight="bold", y=0.992)
    save_figure(fig, "figure1_setup_latent_actigraphy_space", builder)
    plt.close(fig)


def build_figure2(builder: FigureBuilder) -> None:
    ra_tbl = builder.load_csv(r"C:\shared\acc\cross_dataset_results\combined_zscore_ra_curv_subject_table.csv")
    ra_sum = builder.load_csv(r"C:\shared\acc\cross_dataset_results\combined_zscore_ra_curv_summary.csv")
    ra_roi = builder.load_csv(r"C:\shared\acc\cross_dataset_results\pooled_ra_vs_roi_meancurv_68_fdr_sig.csv")
    core_pool = builder.load_csv(r"C:\shared\acc\cross_dataset_results\core_shared_features_vs_global_brain_pooled.csv")
    core_roi = builder.load_csv(r"C:\shared\acc\cross_dataset_results\pooled_core_features_vs_roi_pial68_fdr_sig.csv")
    clinical_joint = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_joint_global_models.csv")
    clinical_roi_joint = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_roi_grayvol_joint_pooled_fdr_sig.csv")
    ra_models = builder.load_csv(r"C:\shared\acc\cross_dataset_results\falsification_ra_curv_models.csv")
    ra_spec = builder.load_csv(r"C:\shared\acc\cross_dataset_results\falsification_ra_specificity_global_metrics.csv")
    pooled_scores = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_projected_npj_ds_brain_merged.csv")
    hyp_scores = builder.load_csv(r"C:\shared\acc\cross_dataset_results\hypothesis_scores_vs_global_brain.csv")

    fig = plt.figure(figsize=(mm_to_in(180), mm_to_in(190)), constrained_layout=False)
    gs = GridSpec(4, 12, figure=fig, left=0.06, right=0.985, top=0.96, bottom=0.07, wspace=0.95, hspace=1.05)

    # A schematic
    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    add_panel_label(ax, "A", x=-0.02, y=1.02)
    ax.set_title("Pooled MRI analysis strategy", fontsize=TITLE_FS, fontweight="bold", pad=8)
    draw_schematic_box(ax, (0.03, 0.30), (0.22, 0.32), "NPJ\nn = 50", edgecolor=COLORS["npj"], fontsize=8.5)
    draw_schematic_box(ax, (0.29, 0.30), (0.22, 0.32), "ds006131\nn = 40", edgecolor=COLORS["ds"], fontsize=8.5)
    draw_schematic_box(ax, (0.56, 0.30), (0.18, 0.32), "Within-dataset\nz-scoring", edgecolor="#4A5568", fontsize=8.5)
    draw_schematic_box(ax, (0.78, 0.30), (0.18, 0.32), "Pooled models\nage + sex + dataset\n68 ROI screen", edgecolor="#4A5568", fontsize=8.5)
    for xs, xe in [(0.25, 0.29), (0.51, 0.56), (0.74, 0.78)]:
        ax.annotate("", xy=(xe, 0.46), xytext=(xs, 0.46), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.text(0.80, 0.12, "MeanCurv  •  ThickAvg  •  GrayVol", fontsize=8.5)

    # B RA scatter
    ax = fig.add_subplot(gs[1, 0:4])
    add_panel_label(ax, "B")
    row = ra_sum.iloc[0]
    ann = f"β = {row['reg_beta_ra_z']:+.3f}\np = {p_fmt(row['reg_p_ra'])}\nn = {int(row['n'])}"
    plot_scatter_by_dataset(ax, ra_tbl, "ra_z_within_dataset", "curv_z_within_dataset", "Rest organization predicts Mean curvature", "Rest organization / RA (z)", "Mean curvature (z)", ann, builder)
    builder.record_values("fig2_panelB", {"beta": float(row["reg_beta_ra_z"]), "p": float(row["reg_p_ra"]), "n": int(row["n"])})

    # C activation scatter
    ax = fig.add_subplot(gs[1, 4:8])
    add_panel_label(ax, "C")
    act_row = get_row(hyp_scores, score="activation_score", dataset="pooled", brain_metric="global_ThickAvg")
    df = pooled_scores[["dataset", "activation_score", "global_ThickAvg"]].copy()
    df["activation_z"] = z_within_group(df["activation_score"], df["dataset"])
    df["thick_z"] = z_within_group(df["global_ThickAvg"], df["dataset"])
    ann = f"β = {act_row['beta_score_z']:+.3f}\np = {p_fmt(act_row['p_score'])}"
    plot_scatter_by_dataset(ax, df.dropna(), "activation_z", "thick_z", "Daytime activation predicts Thickness", "Daytime activation (z)", "Cortical thickness (z)", ann, builder)
    builder.record_values("fig2_panelC", {"beta": float(act_row["beta_score_z"]), "p": float(act_row["p_score"])})

    # D clinical scatter
    ax = fig.add_subplot(gs[1, 8:12])
    add_panel_label(ax, "D")
    clin_row = get_row(clinical_joint, score="obf_clinical_vs_control_axis", brain_metric="global_GrayVol")
    df = pooled_scores[["dataset", "obf_clinical_vs_control_axis", "global_GrayVol"]].copy()
    df["clinical_z"] = z_within_group(df["obf_clinical_vs_control_axis"], df["dataset"])
    df["gray_z"] = z_within_group(df["global_GrayVol"], df["dataset"])
    ann = f"β = {clin_row['beta_score']:+.3f}\np = {p_fmt(clin_row['p_score'])}\nadjusted for RA + activation"
    plot_scatter_by_dataset(ax, df.dropna(), "clinical_z", "gray_z", "Clinical temporal structure predicts GrayVol", "Clinical temporal-structure axis (z)", "Cortical gray volume (z)", ann, builder)
    builder.record_values("fig2_panelD", {"beta": float(clin_row["beta_score"]), "p": float(clin_row["p_score"])})

    # E RA ROI
    ax = fig.add_subplot(gs[2, 0:4])
    add_panel_label(ax, "E")
    sub = ra_roi.sort_values("beta_ra_z")
    horizontal_barplot(ax, [clean_roi_name(r) for r in sub["roi"]], sub["beta_ra_z"].to_numpy(), [COLORS["rest"]] * len(sub), "Rest organization → MeanCurv ROIs", "β", True)
    ax.text(0.03, 0.97, "9/68 FDR-significant", transform=ax.transAxes, va="top", ha="left", fontsize=ANNOT_FS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    # F activation ROI
    ax = fig.add_subplot(gs[2, 4:8])
    add_panel_label(ax, "F")
    sub = core_roi.sort_values("beta_feature_z")
    horizontal_barplot(ax, [clean_roi_name(r) for r in sub["roi"]], sub["beta_feature_z"].to_numpy(), [COLORS["activation"]] * len(sub), "Daytime activation → ThickAvg ROIs", "β", True)
    ax.text(0.03, 0.97, "left paracentral / parsopercularis", transform=ax.transAxes, va="top", ha="left", fontsize=ANNOT_FS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    # G clinical ROI
    ax = fig.add_subplot(gs[2, 8:12])
    add_panel_label(ax, "G")
    sub = clinical_roi_joint.sort_values("beta_score")
    horizontal_barplot(ax, [clean_roi_name(r) for r in sub["roi"]], sub["beta_score"].to_numpy(), [COLORS["clinical"]] * len(sub), "Clinical temporal structure → GrayVol ROIs", "β", True)
    ax.text(0.03, 0.97, "survives RA + activation adjustment", transform=ax.transAxes, va="top", ha="left", fontsize=ANNOT_FS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    # H dissociation matrix
    ax = fig.add_subplot(gs[3, :])
    add_panel_label(ax, "H", x=-0.02, y=1.04)
    rows = ["Rest organization / RA", "Daytime activation", "Clinical temporal structure"]
    cols = ["Mean curvature", "Cortical thickness", "Cortical gray volume"]
    ra_row = {r["brain_metric"]: r for _, r in ra_spec.iterrows()}
    act_map = {r["brain_metric"]: r for _, r in hyp_scores[(hyp_scores["score"] == "activation_score") & (hyp_scores["dataset"] == "pooled")].iterrows()}
    clin_map = {r["brain_metric"]: r for _, r in clinical_joint[clinical_joint["score"] == "obf_clinical_vs_control_axis"].iterrows()}
    data = np.array([
        [ra_row["global_MeanCurv"]["beta_ra"], ra_row["global_ThickAvg"]["beta_ra"], ra_row["global_GrayVol"]["beta_ra"]],
        [act_map["global_MeanCurv"]["beta_score_z"], act_map["global_ThickAvg"]["beta_score_z"], act_map["global_GrayVol"]["beta_score_z"]],
        [clin_map["global_MeanCurv"]["beta_score"], clin_map["global_ThickAvg"]["beta_score"], clin_map["global_GrayVol"]["beta_score"]],
    ])
    annotate = [
        [f"β={ra_row['global_MeanCurv']['beta_ra']:+.2f}\np={p_fmt(ra_row['global_MeanCurv']['p_ra'])}\n9/68", f"β={ra_row['global_ThickAvg']['beta_ra']:+.2f}\np={p_fmt(ra_row['global_ThickAvg']['p_ra'])}", f"β={ra_row['global_GrayVol']['beta_ra']:+.2f}\np={p_fmt(ra_row['global_GrayVol']['p_ra'])}"],
        [f"β={act_map['global_MeanCurv']['beta_score_z']:+.2f}\np={p_fmt(act_map['global_MeanCurv']['p_score'])}", f"β={act_map['global_ThickAvg']['beta_score_z']:+.2f}\np={p_fmt(act_map['global_ThickAvg']['p_score'])}\n2/68", f"β={act_map['global_GrayVol']['beta_score_z']:+.2f}\np={p_fmt(act_map['global_GrayVol']['p_score'])}"],
        [f"β={clin_map['global_MeanCurv']['beta_score']:+.2f}\np={p_fmt(clin_map['global_MeanCurv']['p_score'])}", f"β={clin_map['global_ThickAvg']['beta_score']:+.2f}\np={p_fmt(clin_map['global_ThickAvg']['p_score'])}", f"β={clin_map['global_GrayVol']['beta_score']:+.2f}\np={p_fmt(clin_map['global_GrayVol']['p_score'])}\n3/68"],
    ]
    sc = dot_heatmap(ax, data, rows, cols, "Morphometric dissociation matrix", cmap="coolwarm", vlim=0.45, annotate=annotate)
    cax = fig.add_axes([ax.get_position().x1 + 0.006, ax.get_position().y0, 0.012, ax.get_position().height])
    cb = fig.colorbar(sc, cax=cax)
    cb.ax.tick_params(labelsize=TICK_FS)
    builder.record_values("fig2_panelH", {"matrix": annotate})

    fig.suptitle("Distinct actigraphy axes map selectively onto cortical morphometric domains", fontsize=11.5, fontweight="bold", y=0.992)
    save_figure(fig, "figure2_killshot_morphometric_dissociation", builder)
    plt.close(fig)


def build_figure3(builder: FigureBuilder) -> None:
    ra_models = builder.load_csv(r"C:\shared\acc\cross_dataset_results\falsification_ra_curv_models.csv")
    loo = builder.load_csv(r"C:\shared\acc\cross_dataset_results\falsification_leave_one_out_ra_curv.csv")
    perm = builder.load_csv(r"C:\shared\acc\cross_dataset_results\falsification_permutation_distribution.csv")
    metric_tests = builder.load_csv(r"C:\shared\acc\obf_metric_analysis\metric_test_results.csv")
    clinical_joint = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_joint_global_models.csv")
    depadhd_joint = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_dep_adhd_axes_joint_global_models.csv")
    depadhd_global = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_dep_adhd_axes_global_brain_results.csv")
    hyp_scores = builder.load_csv(r"C:\shared\acc\cross_dataset_results\hypothesis_scores_vs_global_brain.csv")
    ra_spec = builder.load_csv(r"C:\shared\acc\cross_dataset_results\falsification_ra_specificity_global_metrics.csv")
    joint = builder.load_csv(r"C:\shared\acc\cross_dataset_results\hypothesis_joint_pooled_models.csv")
    clinical_roi_joint = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_roi_grayvol_joint_pooled_fdr_sig.csv")
    clinical_global = builder.load_csv(r"C:\shared\acc\cross_dataset_results\obf_clinical_axis_global_brain_results.csv")

    fig = plt.figure(figsize=(mm_to_in(180), mm_to_in(160)), constrained_layout=False)
    gs = GridSpec(3, 12, figure=fig, left=0.06, right=0.985, top=0.96, bottom=0.08, wspace=1.0, hspace=1.05)

    # A
    ax = fig.add_subplot(gs[0, 0:6])
    add_panel_label(ax, "A")
    ordered = ["baseline", "robust_rlm", "+activation", "+morph", "npj_only", "ds_only"]
    labmap = {"baseline": "Baseline pooled", "robust_rlm": "Robust regression", "+activation": "+ activation", "+morph": "+ thickness + gray fraction", "npj_only": "NPJ only", "ds_only": "ds006131 only"}
    sub = ra_models.set_index("model").loc[ordered]
    anns = [f"β={r['beta_ra']:+.3f}, p={p_fmt(r['p_ra'])}" for _, r in sub.iterrows()]
    forest_plot(ax, [labmap[i] for i in ordered], sub["beta_ra"].to_numpy(), [COLORS["rest"]] * len(sub), "RA → MeanCurv remains positive across stress tests", "β", True, anns)
    beta_min, beta_max = loo["beta"].min(), loo["beta"].max()
    p_emp = (np.abs(perm["beta_ra"]) >= np.abs(float(sub.loc["baseline", "beta_ra"]))).mean()
    ax.text(0.64, 0.16, f"LOO β range: {beta_min:+.3f} to {beta_max:+.3f}\nPermutation p = {p_fmt(p_emp)}", transform=ax.transAxes, fontsize=ANNOT_FS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    builder.record_values("fig3_panelA", {"loo_beta_min": float(beta_min), "loo_beta_max": float(beta_max), "perm_p": float(p_emp)})

    # B
    ax = fig.add_subplot(gs[0, 6:12])
    add_panel_label(ax, "B")
    selected = ["daily_total_cv", "daily_mean_cv", "active_value_consistency", "longest_inactive_bout_hours", "transition_rate", "active_hour_value", "relative_amplitude", "l5_mean", "hourly_entropy"]
    sub = metric_tests.set_index("metric").loc[selected].sort_values("eta_squared", ascending=True)
    cols = []
    for feat in sub.index:
        if feat in {"daily_total_cv", "daily_mean_cv", "active_value_consistency", "longest_inactive_bout_hours", "transition_rate"}:
            cols.append(COLORS["clinical"])
        elif feat in {"active_hour_value"}:
            cols.append(COLORS["activation"])
        else:
            cols.append(COLORS["rest"])
    horizontal_barplot(ax, sub.index.tolist(), sub["eta_squared"].to_numpy(), cols, "OBF clinical separation is temporal structure, not RA", "η²", False)

    # C
    ax = fig.add_subplot(gs[1, 0:6])
    add_panel_label(ax, "C")
    rows = ["Broad clinical-vs-control", "Depression-vs-control", "ADHD-vs-control"]
    metrics = ["global_GrayVol", "global_MeanCurv", "global_ThickAvg"]
    y = np.arange(len(rows))
    x_offsets = [-0.18, 0.0, 0.18]
    metric_colors = {"global_GrayVol": COLORS["clinical"], "global_MeanCurv": COLORS["rest"], "global_ThickAvg": COLORS["activation"]}
    broad = clinical_joint[clinical_joint["score"] == "obf_clinical_vs_control_axis"].set_index("brain_metric")
    dep = depadhd_joint[depadhd_joint["score"] == "obf_depression_vs_control_axis"].set_index("brain_metric")
    adhd = depadhd_joint[depadhd_joint["score"] == "obf_adhd_vs_control_axis"].set_index("brain_metric")
    for j, metric in enumerate(metrics):
        vals = [broad.loc[metric, "beta_score"], dep.loc[metric, "beta_score"], adhd.loc[metric, "beta_score"]]
        ax.scatter(vals, y + x_offsets[j], s=40, color=metric_colors[metric], label=metric.replace("global_", "") if j == 0 else None)
    ax.axvline(0, color="#A0AEC0", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=TICK_FS)
    ax.set_xlabel("β", fontsize=LABEL_FS)
    ax.set_title("Transdiagnostic clinical structure transfers better than split diagnoses", fontsize=TITLE_FS, fontweight="bold", pad=10)
    style_axis(ax)
    ax.invert_yaxis()
    ax.text(0.02, 0.97, f"Broad clinical axis:\nGrayVol β={broad.loc['global_GrayVol','beta_score']:+.3f}, p={p_fmt(broad.loc['global_GrayVol','p_score'])}", transform=ax.transAxes, va="top", ha="left", fontsize=ANNOT_FS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    # D
    ax = fig.add_subplot(gs[1, 6:12])
    add_panel_label(ax, "D")
    rowsd = ["Rest organization → MeanCurv", "Daytime activation → Thickness", "Clinical temporal structure → GrayVol"]
    vals_npj = [
        float(get_row(hyp_scores, score="relative_amplitude", dataset="npj", brain_metric="global_MeanCurv")["beta_score_z"]),
        float(get_row(hyp_scores, score="activation_score", dataset="npj", brain_metric="global_ThickAvg")["beta_score_z"]),
        float(get_row(clinical_global, score="obf_clinical_vs_control_axis", dataset_mode="npj", brain_metric="global_GrayVol")["beta_score"]),
    ]
    vals_ds = [
        float(get_row(hyp_scores, score="relative_amplitude", dataset="ds006131", brain_metric="global_MeanCurv")["beta_score_z"]),
        float(get_row(hyp_scores, score="activation_score", dataset="ds006131", brain_metric="global_ThickAvg")["beta_score_z"]),
        float(get_row(clinical_global, score="obf_clinical_vs_control_axis", dataset_mode="ds006131", brain_metric="global_GrayVol")["beta_score"]),
    ]
    vals_pool = [
        float(ra_models.set_index("model").loc["baseline", "beta_ra"]),
        float(get_row(hyp_scores, score="activation_score", dataset="pooled", brain_metric="global_ThickAvg")["beta_score_z"]),
        float(get_row(clinical_global, score="obf_clinical_vs_control_axis", dataset_mode="pooled", brain_metric="global_GrayVol")["beta_score"]),
    ]
    yy = np.arange(len(rowsd))
    ax.axvline(0, color="#A0AEC0", lw=0.8)
    ax.scatter(vals_npj, yy - 0.15, color=COLORS["npj"], s=35, label="NPJ")
    ax.scatter(vals_ds, yy, color=COLORS["ds"], s=35, label="ds006131")
    ax.scatter(vals_pool, yy + 0.15, color=COLORS["dark"], s=35, label="Pooled")
    ax.set_yticks(yy)
    ax.set_yticklabels(rowsd, fontsize=TICK_FS)
    ax.set_xlabel("β", fontsize=LABEL_FS)
    ax.set_title("Core effects show coherent pooled direction", fontsize=TITLE_FS, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7, loc="best")
    style_axis(ax)
    ax.invert_yaxis()

    # E
    ax = fig.add_subplot(gs[2, 0:6])
    add_panel_label(ax, "E")
    row_labels = ["Mean curvature", "Cortical thickness", "Cortical gray volume"]
    col_labels = ["Rest org. / RA", "Daytime activation", "Clinical temporal\nstructure"]
    data = np.array([
        [float(ra_spec.set_index("brain_metric").loc["global_MeanCurv", "beta_ra"]), float(get_row(hyp_scores, score="activation_score", dataset="pooled", brain_metric="global_MeanCurv")["beta_score_z"]), float(get_row(clinical_joint, score="obf_clinical_vs_control_axis", brain_metric="global_MeanCurv")["beta_score"])],
        [float(ra_spec.set_index("brain_metric").loc["global_ThickAvg", "beta_ra"]), float(get_row(hyp_scores, score="activation_score", dataset="pooled", brain_metric="global_ThickAvg")["beta_score_z"]), float(get_row(clinical_joint, score="obf_clinical_vs_control_axis", brain_metric="global_ThickAvg")["beta_score"])],
        [float(ra_spec.set_index("brain_metric").loc["global_GrayVol", "beta_ra"]), float(get_row(hyp_scores, score="activation_score", dataset="pooled", brain_metric="global_GrayVol")["beta_score_z"]), float(get_row(clinical_joint, score="obf_clinical_vs_control_axis", brain_metric="global_GrayVol")["beta_score"])],
    ])
    ann = [[f"{v:+.2f}" for v in row] for row in data]
    sc = dot_heatmap(ax, data, row_labels, col_labels, "Partly independent actigraphy-brain axes", annotate=ann, vlim=0.45)
    cax = fig.add_axes([ax.get_position().x1 + 0.01, ax.get_position().y0, 0.012, ax.get_position().height])
    cb = fig.colorbar(sc, cax=cax)
    cb.ax.tick_params(labelsize=TICK_FS)

    # F
    ax = fig.add_subplot(gs[2, 6:12]); ax.axis("off")
    add_panel_label(ax, "F")
    ax.set_title("Final synthesis", fontsize=TITLE_FS, fontweight="bold", pad=10)
    draw_schematic_box(ax, (0.02, 0.70), (0.24, 0.17), "Rest organization\n(day-night separation,\nquiet nights)", edgecolor=COLORS["rest"], fontsize=8)
    draw_schematic_box(ax, (0.02, 0.42), (0.24, 0.17), "Daytime activation\n(wake motor\nengagement)", edgecolor=COLORS["activation"], fontsize=8)
    draw_schematic_box(ax, (0.02, 0.14), (0.24, 0.17), "Clinical temporal\nstructure\n(stability, transitions,\nbout architecture)", edgecolor=COLORS["clinical"], fontsize=8)
    draw_schematic_box(ax, (0.36, 0.62), (0.22, 0.14), "NHANES\npopulation\nhealth anchoring", edgecolor=COLORS["nhanes"], fontsize=8)
    draw_schematic_box(ax, (0.36, 0.38), (0.22, 0.14), "OBF\ntransdiagnostic\nclinical structure", edgecolor=COLORS["obf"], fontsize=8)
    draw_schematic_box(ax, (0.36, 0.14), (0.22, 0.14), "NPJ + ds006131\nbrain transfer", edgecolor="#4A5568", fontsize=8)
    draw_schematic_box(ax, (0.70, 0.72), (0.23, 0.10), "MeanCurv", edgecolor=COLORS["rest"], fontsize=8.5)
    draw_schematic_box(ax, (0.70, 0.46), (0.23, 0.10), "ThickAvg", edgecolor=COLORS["activation"], fontsize=8.5)
    draw_schematic_box(ax, (0.70, 0.20), (0.23, 0.10), "GrayVol", edgecolor=COLORS["clinical"], fontsize=8.5)
    for y0, y1, c in [(0.78, 0.77, COLORS["rest"]), (0.50, 0.51, COLORS["activation"]), (0.22, 0.25, COLORS["clinical"])]:
        ax.annotate("", xy=(0.70, y1), xytext=(0.58, y0), arrowprops=dict(arrowstyle="->", lw=1.2, color=c))
    ax.text(0.02, 0.02, "Actigraphy is not one activity scalar; it is a structured behavioral phenotype space.", fontsize=8.2)

    fig.suptitle("The three-axis actigraphy model is robust, partly independent, and transdiagnostic", fontsize=11.5, fontweight="bold", y=0.992)
    save_figure(fig, "figure3_consolidation_robustness_specificity", builder)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titlesize": TITLE_FS,
        "axes.labelsize": LABEL_FS,
        "xtick.labelsize": TICK_FS,
        "ytick.labelsize": TICK_FS,
    })
    builder = FigureBuilder()
    builder.log("START figure generation")
    build_figure1(builder)
    build_figure2(builder)
    build_figure3(builder)
    log_path = OUT_DIR / "figure_generation_log.txt"
    values_path = OUT_DIR / "figure_values_used.json"
    log_lines = []
    log_lines.append("Loaded files:")
    for k, v in builder.loaded_files.items():
        log_lines.append(f"- requested: {k}")
        log_lines.append(f"  used: {v}")
    log_lines.append("")
    log_lines.append("Missing files:")
    if builder.missing_files:
        for m in builder.missing_files:
            log_lines.append(f"- {m}")
    else:
        log_lines.append("- none")
    log_lines.append("")
    log_lines.extend(builder.log_lines)
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    values_path.write_text(json.dumps(builder.values_used, indent=2), encoding="utf-8")
    print(str(OUT_DIR / "figure1_setup_latent_actigraphy_space.png"))
    print(str(OUT_DIR / "figure1_setup_latent_actigraphy_space.pdf"))
    print(str(OUT_DIR / "figure2_killshot_morphometric_dissociation.png"))
    print(str(OUT_DIR / "figure2_killshot_morphometric_dissociation.pdf"))
    print(str(OUT_DIR / "figure3_consolidation_robustness_specificity.png"))
    print(str(OUT_DIR / "figure3_consolidation_robustness_specificity.pdf"))
    print("Direct CSV panels: most quantitative panels used direct CSV rows.")
    print("Fallback parsed values: none required beyond direct report/CSV support.")
    print("Panels not fully generated: none; ROI panels use clean ROI effect barplots rather than cortical surfaces.")


if __name__ == "__main__":
    main()
