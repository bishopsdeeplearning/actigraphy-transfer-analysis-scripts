from __future__ import annotations

import json
import math
import re
import textwrap
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import cm
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
import nibabel as nib
from nibabel.freesurfer import io as fsio
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(r"C:\shared\acc")
OUTDIR = ROOT / "paper_figures_3axis_v2"
SMARTWATCH_ROOT = Path(r"C:\shared\smartwatch_data")

SEARCH_ROOTS = [
    ROOT,
    ROOT / "cross_dataset_results",
    ROOT / "npj_dataset",
    ROOT / "ds006131_T1_DWI_metadata",
    ROOT / "nhanes_actigraphy_associations",
    ROOT / "obf_metric_analysis",
    SMARTWATCH_ROOT,
]

COLORS = {
    "rest": "#2B6CB0",
    "rest_disorg": "#4C51BF",
    "activation": "#DD6B20",
    "clinical": "#2F855A",
    "nhanes": "#2D3748",
    "obf": "#805AD5",
    "npj": "#319795",
    "ds": "#D69E2E",
    "null": "#CBD5E0",
    "trace": "#A0AEC0",
    "night": "#EDF2F7",
}

FIG_FONT = {
    "suptitle": 17,
    "panel": 15,
    "title": 11.2,
    "label": 10.0,
    "tick": 8.4,
    "annot": 7.6,
    "legend": 8.4,
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.labelsize": FIG_FONT["tick"],
        "ytick.labelsize": FIG_FONT["tick"],
        "axes.titlesize": FIG_FONT["title"],
        "axes.titleweight": "bold",
        "axes.labelsize": FIG_FONT["label"],
        "legend.fontsize": FIG_FONT["legend"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

LOG_LINES: list[str] = []
VALUE_LOGS: list[dict] = []
SURFACE_SOURCE = "unresolved"
RAW_CURVE_STATUS: dict[str, str] = {}
FALLBACK_PANELS: list[str] = []
OVERLAP_WARNINGS: list[str] = []


@dataclass
class SurfaceAssets:
    source_root: Path
    left_coords: np.ndarray
    left_faces: np.ndarray
    right_coords: np.ndarray
    right_faces: np.ndarray
    left_sulc: np.ndarray
    right_sulc: np.ndarray
    left_labels: np.ndarray
    right_labels: np.ndarray
    left_names: list[str]
    right_names: list[str]


def log(message: str) -> None:
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", "replace").decode("ascii"))
    LOG_LINES.append(message)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_file_recursive(root_dirs: Iterable[Path], filename_or_pattern: str) -> list[Path]:
    hits: list[Path] = []
    for root in root_dirs:
        if not root.exists():
            continue
        if "*" in filename_or_pattern or "?" in filename_or_pattern:
            hits.extend(root.rglob(filename_or_pattern))
        else:
            hits.extend([p for p in root.rglob("*") if p.name == filename_or_pattern])
    return sorted(set(hits))


def read_csv_flexible(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    for sep in [",", "\t", "|"]:
        try:
            df = pd.read_csv(path, sep=sep)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    return pd.read_csv(path)


def clean_feature_name(name: str) -> str:
    mapping = {
        "relative_amplitude": "RA",
        "active_hour_value": "Active-hour value",
        "active_quiet_amplitude": "Active-quiet amplitude",
        "m10_mean": "M10 mean",
        "l5_mean": "L5 mean",
        "nighttime_mean": "Nighttime mean",
        "daytime_mean": "Daytime mean",
        "daily_total_cv": "Daily total CV",
        "daily_mean_cv": "Daily mean CV",
        "active_value_consistency": "Active-value consistency",
        "transition_rate": "Transition rate",
        "longest_inactive_bout_hours": "Longest inactive bout",
        "sd_activity": "SD activity",
        "mean_activity": "Mean activity",
        "median_activity": "Median activity",
        "hourly_entropy": "Hourly entropy",
        "quietest_hour_value": "Quietest-hour value",
        "day_night_ratio": "Day-night ratio",
        "obf_clinical_vs_control_axis": "Clinical temporal-structure axis",
        "nh_pc1": "Daytime activation",
        "nh_pc2": "Rest disorganization",
        "activation_score": "Daytime activation",
    }
    return mapping.get(name, name.replace("_", " ").title())


def clean_roi_name(name: str) -> str:
    roi = name
    roi = roi.replace("lh_aparc_pial__", "LH ")
    roi = roi.replace("rh_aparc_pial__", "RH ")
    roi = roi.replace("__", " | ")
    roi = roi.replace("_", " ")
    roi = roi.replace("MeanCurv", "MeanCurv")
    roi = roi.replace("ThickAvg", "ThickAvg")
    roi = roi.replace("GrayVol", "GrayVol")
    return roi


def wrap_labels(labels: Iterable[str], width: int = 18) -> list[str]:
    return [textwrap.fill(str(x), width=width) for x in labels]


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def style_axis(ax, grid_axis: str | None = None) -> None:
    despine(ax)
    ax.tick_params(length=3, width=0.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E2E8F0", lw=0.6, zorder=0)


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.09) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=FIG_FONT["panel"],
        fontweight="bold",
        va="bottom",
        ha="left",
        clip_on=False,
    )


def proxy_line(color: str, label: str, lw: float = 2.0, alpha: float = 1.0) -> Line2D:
    return Line2D([0], [0], color=color, lw=lw, alpha=alpha, label=label)


def proxy_marker(color: str, label: str, marker: str = "o", ms: float = 6.0) -> Line2D:
    return Line2D([0], [0], linestyle="None", marker=marker, markersize=ms,
                  markerfacecolor=color, markeredgecolor=color, label=label)


def add_legend(ax, handles, loc="upper right", bbox_to_anchor=None, ncol=1):
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=bbox_to_anchor,
              frameon=False, ncol=ncol, handlelength=2.2, borderaxespad=0.4,
              fontsize=FIG_FONT["legend"])


def save_figure(fig: plt.Figure, basename: str) -> tuple[Path, Path]:
    png_path = OUTDIR / f"{basename}.png"
    pdf_path = OUTDIR / f"{basename}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.12)
    return png_path, pdf_path


def format_stat_box(lines: list[str]) -> str:
    return "\n".join([x for x in lines if x])


def bh_adjust(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        q[i] = min(prev, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out.tolist()


def log_value(figure: str, panel: str, label: str, value, source_file: str, source_column_or_text_match: str) -> None:
    VALUE_LOGS.append(
        {
            "figure": figure,
            "panel": panel,
            "label": label,
            "value": value,
            "source_file": source_file,
            "source_column_or_text_match": source_column_or_text_match,
        }
    )


def get_first_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    for cand in candidates:
        for col in df.columns:
            if cand.lower() == col.lower():
                return col
    return None


def robust_z(x: pd.Series) -> pd.Series:
    x = pd.Series(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale == 0:
        scale = np.nanstd(x)
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    return (x - med) / scale


def add_profile_transforms(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["activity_value_z_within_subject"] = df.groupby("subject")["activity_value_raw"].transform(robust_z)
    df["activity_value_percentile_within_subject"] = (
        df.groupby("subject")["activity_value_raw"].rank(pct=True)
    )
    return df


def compute_subject_24h_profiles() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}

    # NPJ
    npj_path = ROOT / "npj_dataset" / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv"
    npj = pd.read_csv(npj_path)
    npj = npj.rename(columns={"mean_acc_xyz_std": "activity_value_raw"})
    npj["dataset"] = "npj"
    npj["group_or_phenotype"] = "MRI cohort"
    npj["time_bin_hours"] = npj["bin15"] / 4.0
    npj["source_file"] = str(npj_path)
    npj = npj[["dataset", "subject", "group_or_phenotype", "time_bin_hours", "activity_value_raw", "source_file"]]
    out["npj"] = add_profile_transforms(npj)
    RAW_CURVE_STATUS["NPJ"] = f"loaded direct 15-min curves from {npj_path.name}"

    # ds006131
    ds_subjects = set(
        pd.read_csv(ROOT / "cross_dataset_results" / "combined_zscore_ra_curv_subject_table.csv")
        .query("dataset == 'ds006131'")["subject"]
        .astype(str)
        .tolist()
    )
    ds_rows = []
    ds_root = ROOT / "ds006131_parquet"
    metric_priority = ["mean_enmo_mg", "mean_acc_xyz_std"]
    for path in sorted(ds_root.glob("*_page_summary.parquet")):
        subject = path.name.replace("_page_summary.parquet", "")
        if subject not in ds_subjects:
            continue
        df = pd.read_parquet(path, columns=["subject", "bin15", "hour", "mean_enmo_mg", "mean_acc_xyz_std"])
        metric = next((m for m in metric_priority if m in df.columns and df[m].notna().any()), None)
        if metric is None:
            continue
        grouped = (
            df.groupby("bin15", as_index=False)[metric]
            .mean()
            .rename(columns={metric: "activity_value_raw"})
        )
        grouped["dataset"] = "ds006131"
        grouped["subject"] = subject
        grouped["group_or_phenotype"] = "MRI cohort"
        grouped["time_bin_hours"] = grouped["bin15"] / 4.0
        grouped["source_file"] = str(path)
        ds_rows.append(grouped[["dataset", "subject", "group_or_phenotype", "time_bin_hours", "activity_value_raw", "source_file"]])
    ds = pd.concat(ds_rows, ignore_index=True)
    out["ds006131"] = add_profile_transforms(ds)
    RAW_CURVE_STATUS["ds006131"] = f"computed 15-min curves from {len(ds_rows)} page-summary parquets"

    # OBF
    obf_path = ROOT / "cross_dataset_results" / "obf_subject_15min_profiles.csv"
    obf = pd.read_csv(obf_path)
    bin_cols = [c for c in obf.columns if c.startswith("bin_")]
    obf_long = obf.melt(id_vars=["cohort", "subject"], value_vars=bin_cols, var_name="bin", value_name="activity_value_raw")
    obf_long["time_bin_hours"] = obf_long["bin"].str.replace("bin_", "", regex=False).astype(int) / 4.0
    obf_long["dataset"] = "obf"
    obf_long["group_or_phenotype"] = obf_long["cohort"]
    obf_long["source_file"] = str(obf_path)
    obf_long = obf_long[["dataset", "subject", "group_or_phenotype", "time_bin_hours", "activity_value_raw", "source_file"]]
    out["obf"] = add_profile_transforms(obf_long)
    RAW_CURVE_STATUS["OBF"] = f"loaded subject-level 15-min profiles from {obf_path.name}"

    RAW_CURVE_STATUS["NHANES"] = "raw minute/hour tables found locally, but clock-time reconstruction not used in this figure build"
    return out


def sample_subjects(subjects: list[str], n: int) -> list[str]:
    subjects = sorted(subjects)
    rng = np.random.default_rng(42)
    if len(subjects) <= n:
        return subjects
    idx = np.sort(rng.choice(len(subjects), size=n, replace=False))
    return [subjects[i] for i in idx]


def plot_raw_24h_panel(ax, df: pd.DataFrame, main_color: str, title: str | None, n_lines: int = 24, subtitle: str | None = None) -> None:
    style_axis(ax)
    ax.axvspan(0, 6, color=COLORS["night"], zorder=0)
    ax.axvspan(22, 24, color=COLORS["night"], zorder=0)
    chosen = sample_subjects(df["subject"].dropna().unique().tolist(), n_lines)
    trace_df = df[df["subject"].isin(chosen)]
    for _, sub in trace_df.groupby("subject"):
        ax.plot(
            sub["time_bin_hours"],
            sub["activity_value_z_within_subject"],
            color=COLORS["trace"],
            alpha=0.18,
            lw=0.8,
            zorder=1,
        )
    summary = df.groupby("time_bin_hours")["activity_value_z_within_subject"].agg(
        median="median",
        q25=lambda x: np.nanpercentile(x, 25),
        q75=lambda x: np.nanpercentile(x, 75),
    )
    ax.fill_between(summary.index, summary["q25"], summary["q75"], color=main_color, alpha=0.18, zorder=2)
    ax.plot(summary.index, summary["median"], color=main_color, lw=2.0, zorder=3)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (h)")
    ax.set_ylabel("Within-subject z activity")
    if title:
        ax.set_title(title, pad=10)
    if subtitle:
        ax.text(0.01, 0.98, subtitle, transform=ax.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))


def profile_summary_bounds(df: pd.DataFrame) -> tuple[float, float]:
    summary = df.groupby("time_bin_hours")["activity_value_z_within_subject"].agg(
        median="median",
        q25=lambda x: np.nanpercentile(x, 25),
        q75=lambda x: np.nanpercentile(x, 75),
    )
    low = float(np.nanmin(summary["q25"]))
    high = float(np.nanmax(summary["q75"]))
    med_low = float(np.nanmin(summary["median"]))
    med_high = float(np.nanmax(summary["median"]))
    low = min(low, med_low)
    high = max(high, med_high)
    if not np.isfinite(low) or not np.isfinite(high):
        return (-2.0, 2.0)
    span = max(high - low, 0.8)
    pad = span * 0.12
    return low - pad, high + pad


def apply_profile_ylim(ax, *dfs: pd.DataFrame) -> None:
    lows = []
    highs = []
    for df in dfs:
        if df is None or df.empty:
            continue
        lo, hi = profile_summary_bounds(df)
        lows.append(lo)
        highs.append(hi)
    if lows and highs:
        ax.set_ylim(min(lows), max(highs))


def plot_group_mean_profiles(ax, df: pd.DataFrame, group_col: str, groups: list[str], color_map: dict[str, str],
                             subtitle: str | None = None, value_col: str = "activity_value_raw",
                             ylabel: str = "Activity", legend_loc: str = "upper right") -> None:
    style_axis(ax)
    ax.axvspan(0, 6, color=COLORS["night"], zorder=0)
    ax.axvspan(22, 24, color=COLORS["night"], zorder=0)
    ymin = []
    ymax = []
    handles = []
    for grp in groups:
        sub = df[df[group_col] == grp]
        if sub.empty:
            continue
        summary = sub.groupby("time_bin_hours")[value_col].mean()
        ax.plot(summary.index, summary.values, color=color_map[grp], lw=2.0, zorder=3)
        ymin.append(float(np.nanmin(summary.values)))
        ymax.append(float(np.nanmax(summary.values)))
        handles.append(proxy_line(color_map[grp], grp.replace("_", " ").title()))
    if ymin and ymax:
        span = max(max(ymax) - min(ymin), 0.8)
        pad = span * 0.12
        ax.set_ylim(min(ymin) - pad, max(ymax) + pad)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (h)")
    ax.set_ylabel(ylabel)
    if subtitle:
        ax.text(0.01, 0.98, subtitle, transform=ax.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    add_legend(ax, handles, loc=legend_loc)


def get_obf_effect_table(metric_results: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "daily_total_cv",
        "daily_mean_cv",
        "active_value_consistency",
        "longest_inactive_bout_hours",
        "transition_rate",
        "sd_activity",
        "mean_activity",
        "median_activity",
        "active_hour_value",
        "relative_amplitude",
        "l5_mean",
        "hourly_entropy",
    ]
    df = metric_results[metric_results["metric"].isin(keep)].copy()
    df["family"] = "other"
    df.loc[df["metric"].isin(["daily_total_cv", "daily_mean_cv", "active_value_consistency", "transition_rate", "longest_inactive_bout_hours"]), "family"] = "clinical"
    df.loc[df["metric"].isin(["active_hour_value"]), "family"] = "activation"
    df.loc[df["metric"].isin(["relative_amplitude", "l5_mean", "hourly_entropy"]), "family"] = "rest"
    df = df.sort_values("eta_squared", ascending=True)
    return df


def color_for_family(family: str) -> str:
    return {
        "clinical": COLORS["clinical"],
        "activation": COLORS["activation"],
        "rest": COLORS["rest"],
        "other": COLORS["null"],
    }.get(family, COLORS["null"])


def draw_schematic_box(ax, xy, width, height, text, facecolor, edgecolor="#4A5568", fontsize=8):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=0.9,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
    )
    return patch


def draw_arrow(ax, p1, p2, color="#718096", lw=1.2):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=10,
            lw=lw,
            color=color,
            shrinkA=4,
            shrinkB=4,
        )
    )


def load_fsaverage_surface_assets() -> SurfaceAssets:
    global SURFACE_SOURCE
    candidates = [
        SMARTWATCH_ROOT / "t1s" / "fsaverage5",
        SMARTWATCH_ROOT / "t1s" / "fsaverage",
        ROOT / "ds006131_T1_DWI_metadata" / "freesurfer_cbrain" / "sub-20188-3249737",
        ROOT / "ds006131_T1_DWI_metadata" / "freesurfer_cbrain" / "sub-20463-3245030",
    ]
    chosen = None
    for cand in candidates:
        if (cand / "surf" / "lh.inflated").exists() and (cand / "label" / "lh.aparc.annot").exists():
            chosen = cand
            break
    if chosen is None:
        raise FileNotFoundError("No local FreeSurfer surface assets found")
    SURFACE_SOURCE = str(chosen)
    lc, lf = fsio.read_geometry(str(chosen / "surf" / "lh.inflated"))
    rc, rf = fsio.read_geometry(str(chosen / "surf" / "rh.inflated"))
    ls = fsio.read_morph_data(str(chosen / "surf" / "lh.sulc")) if (chosen / "surf" / "lh.sulc").exists() else np.zeros(lc.shape[0])
    rs = fsio.read_morph_data(str(chosen / "surf" / "rh.sulc")) if (chosen / "surf" / "rh.sulc").exists() else np.zeros(rc.shape[0])
    llab, _, lnames_b = fsio.read_annot(str(chosen / "label" / "lh.aparc.annot"))
    rlab, _, rnames_b = fsio.read_annot(str(chosen / "label" / "rh.aparc.annot"))
    return SurfaceAssets(
        source_root=chosen,
        left_coords=lc,
        left_faces=lf.copy(),
        right_coords=rc,
        right_faces=rf.copy(),
        left_sulc=ls,
        right_sulc=rs,
        left_labels=llab,
        right_labels=rlab,
        left_names=[x.decode() for x in lnames_b],
        right_names=[x.decode() for x in rnames_b],
    )


def parse_roi_components(roi: str) -> tuple[str | None, str | None, str | None]:
    parts = roi.split("__")
    hemi = None
    parcel = None
    metric = None
    if len(parts) >= 1:
        if parts[0].startswith("lh"):
            hemi = "lh"
        elif parts[0].startswith("rh"):
            hemi = "rh"
    if len(parts) >= 2:
        parcel = parts[1]
    if len(parts) >= 3:
        metric = parts[2]
    return hemi, parcel, metric


def map_desikan_results_to_fsaverage(assets: SurfaceAssets, roi_df: pd.DataFrame, value_col: str) -> dict[str, np.ndarray]:
    out = {
        "lh": np.full(assets.left_coords.shape[0], np.nan, dtype=float),
        "rh": np.full(assets.right_coords.shape[0], np.nan, dtype=float),
    }
    for _, row in roi_df.iterrows():
        hemi, parcel, _ = parse_roi_components(str(row["roi"]))
        if hemi is None or parcel is None:
            continue
        value = pd.to_numeric(row[value_col], errors="coerce")
        if not np.isfinite(value):
            continue
        names = assets.left_names if hemi == "lh" else assets.right_names
        labels = assets.left_labels if hemi == "lh" else assets.right_labels
        if parcel not in names:
            alt = parcel.replace("ctx-", "").replace("-", "")
            matches = [n for n in names if n.replace("-", "") == alt]
            if not matches:
                log(f"surface-map: parcel {parcel} not found in {hemi} annot")
                continue
            parcel = matches[0]
        idx = names.index(parcel)
        mask = labels == idx
        out[hemi][mask] = value
    return out


def roi_label_ids_from_df(assets: SurfaceAssets, roi_df: pd.DataFrame) -> dict[str, set[int]]:
    out = {"lh": set(), "rh": set()}
    for _, row in roi_df.iterrows():
        hemi, parcel, _ = parse_roi_components(str(row["roi"]))
        if hemi is None or parcel is None:
            continue
        names = assets.left_names if hemi == "lh" else assets.right_names
        if parcel not in names:
            alt = parcel.replace("ctx-", "").replace("-", "")
            matches = [n for n in names if n.replace("-", "") == alt]
            if not matches:
                continue
            parcel = matches[0]
        out[hemi].add(names.index(parcel))
    return out


def boundary_segments_for_sig_ids(coords: np.ndarray, faces: np.ndarray, labels: np.ndarray, sig_ids: set[int]) -> list[np.ndarray]:
    if not sig_ids:
        return []
    face_idx = faces
    face_labels = labels[face_idx]
    face_major = np.full(face_idx.shape[0], -1, dtype=int)
    for i in range(face_idx.shape[0]):
        labs = face_labels[i]
        labs = labs[labs >= 0]
        if len(labs) == 0:
            continue
        uniq, counts = np.unique(labs, return_counts=True)
        face_major[i] = uniq[np.argmax(counts)]

    edge_to_labels: dict[tuple[int, int], set[int]] = {}
    edge_to_coords: dict[tuple[int, int], np.ndarray] = {}
    for fi, tri in enumerate(face_idx):
        maj = face_major[fi]
        if maj < 0:
            continue
        edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
        for a, b in edges:
            key = tuple(sorted((int(a), int(b))))
            edge_to_labels.setdefault(key, set()).add(int(maj))
            if key not in edge_to_coords:
                edge_to_coords[key] = coords[[key[0], key[1]]]

    segments = []
    for key, labs in edge_to_labels.items():
        if not any(lab in sig_ids for lab in labs):
            continue
        if len(labs) > 1:
            segments.append(edge_to_coords[key])
    return segments


def make_axis_cmap(color_hex: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "axis_cmap",
        ["#F7FAFC", mcolors.to_hex(mcolors.to_rgba(color_hex, 0.95))],
        N=256,
    )


def render_surface_view(ax, coords, faces, labels, stat_values, hemi: str, view: str, cmap, vmin, vmax,
                        sulc: np.ndarray | None = None, sig_ids: set[int] | None = None):
    face_idx = faces
    face_labels = labels[face_idx]
    face_vals = np.full(face_idx.shape[0], np.nan, dtype=float)
    face_major = np.full(face_idx.shape[0], -1, dtype=int)
    for i in range(face_idx.shape[0]):
        labs = face_labels[i]
        labs = labs[labs >= 0]
        if len(labs) == 0:
            continue
        uniq, counts = np.unique(labs, return_counts=True)
        maj = uniq[np.argmax(counts)]
        face_major[i] = maj
        roi_vals = stat_values[labels == maj]
        roi_vals = roi_vals[np.isfinite(roi_vals)]
        if roi_vals.size:
            face_vals[i] = roi_vals[0]

    polys = coords[face_idx]
    if sulc is not None and len(sulc) == len(coords):
        face_sulc = np.nanmean(sulc[face_idx], axis=1)
        sulc_norm = (face_sulc - np.nanpercentile(face_sulc, 5)) / (np.nanpercentile(face_sulc, 95) - np.nanpercentile(face_sulc, 5) + 1e-9)
        sulc_norm = np.clip(sulc_norm, 0, 1)
        gray_vals = 0.80 + 0.12 * sulc_norm
        facecolors = np.c_[gray_vals, gray_vals, gray_vals, np.ones_like(gray_vals)]
    else:
        base_gray = np.array([0.88, 0.88, 0.88, 1.0])
        facecolors = np.tile(base_gray, (face_idx.shape[0], 1))
    finite = np.isfinite(face_vals)
    if np.any(finite):
        norm = Normalize(vmin=vmin, vmax=vmax)
        facecolors[finite] = cmap(norm(np.clip(face_vals[finite], vmin, vmax)))

    coll = Poly3DCollection(polys, facecolors=facecolors, edgecolors="none", linewidths=0, antialiaseds=True)
    ax.add_collection3d(coll)
    if sig_ids:
        segments = boundary_segments_for_sig_ids(coords, faces, labels, sig_ids)
        if segments:
            line_coll = Line3DCollection(segments, colors="#111111", linewidths=0.7, alpha=0.95)
            ax.add_collection3d(line_coll)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    centers = (mins + maxs) / 2
    max_range = (maxs - mins).max() / 2 * 0.82
    ax.set_xlim(centers[0] - max_range, centers[0] + max_range)
    ax.set_ylim(centers[1] - max_range, centers[1] + max_range)
    ax.set_zlim(centers[2] - max_range, centers[2] + max_range)
    azim_map = {
        ("lh", "lateral"): 180,
        ("lh", "medial"): 0,
        ("rh", "lateral"): 0,
        ("rh", "medial"): 180,
    }
    ax.view_init(elev=8, azim=azim_map[(hemi, view)])
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 0.8))
    ax.dist = 6.7


def plot_surface_quadriview(fig, subspec, assets: SurfaceAssets, roi_df: pd.DataFrame, sig_df: pd.DataFrame,
                            value_col: str, title: str, annotation: str, panel_label: str):
    parent = fig.add_subplot(subspec)
    parent.set_axis_off()
    add_panel_label(parent, panel_label)
    parent.set_title(title, loc="left", pad=12)
    parent.text(
        0.50, 0.975, annotation, transform=parent.transAxes, ha="center", va="top", fontsize=FIG_FONT["annot"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2)
    )
    gs = subspec.subgridspec(3, 2, height_ratios=[1, 1, 0.11], wspace=0.02, hspace=0.04)
    surf_vals = map_desikan_results_to_fsaverage(assets, roi_df, value_col)
    sig_ids = roi_label_ids_from_df(assets, sig_df)
    all_vals = np.concatenate([pd.Series(surf_vals["lh"]).dropna().to_numpy(), pd.Series(surf_vals["rh"]).dropna().to_numpy()])
    if all_vals.size == 0:
        vmin, vmax = -1, 1
    else:
        vmax = float(np.nanmax(np.abs(all_vals)))
        vmin = -vmax
        if vmax <= 0:
            vmax = 1e-6
            vmin = -1e-6
    cmap = matplotlib.colormaps["coolwarm"]
    axes = [
        fig.add_subplot(gs[0, 0], projection="3d"),
        fig.add_subplot(gs[0, 1], projection="3d"),
        fig.add_subplot(gs[1, 0], projection="3d"),
        fig.add_subplot(gs[1, 1], projection="3d"),
    ]
    render_surface_view(axes[0], assets.left_coords, assets.left_faces, assets.left_labels, surf_vals["lh"], "lh", "lateral", cmap, vmin, vmax, sulc=assets.left_sulc, sig_ids=sig_ids["lh"])
    render_surface_view(axes[1], assets.left_coords, assets.left_faces, assets.left_labels, surf_vals["lh"], "lh", "medial", cmap, vmin, vmax, sulc=assets.left_sulc, sig_ids=sig_ids["lh"])
    render_surface_view(axes[2], assets.right_coords, assets.right_faces, assets.right_labels, surf_vals["rh"], "rh", "lateral", cmap, vmin, vmax, sulc=assets.right_sulc, sig_ids=sig_ids["rh"])
    render_surface_view(axes[3], assets.right_coords, assets.right_faces, assets.right_labels, surf_vals["rh"], "rh", "medial", cmap, vmin, vmax, sulc=assets.right_sulc, sig_ids=sig_ids["rh"])
    for ax, lbl in zip(axes, ["L lat", "L med", "R lat", "R med"]):
        ax.text2D(0.03, 0.03, lbl, transform=ax.transAxes, fontsize=7.0, color="#4A5568")
    cax = fig.add_subplot(gs[2, :])
    sm = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=7.2, length=2)
    cb.set_label("r / beta", fontsize=FIG_FONT["tick"], labelpad=2)
    cb.outline.set_linewidth(0.6)
    return parent


def assert_no_text_overlap(fig: plt.Figure, log_file_tag: str) -> None:
    overlaps = []
    for attempt in range(2):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        texts = [obj for obj in fig.findobj(matplotlib.text.Text) if obj.get_visible() and obj.get_text().strip()]
        bboxes = []
        for t in texts:
            try:
                bbox = t.get_window_extent(renderer=renderer).expanded(1.02, 1.08)
                bboxes.append((t, bbox))
            except Exception:
                continue
        overlaps = []
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                t1, b1 = bboxes[i]
                t2, b2 = bboxes[j]
                if t1.axes is None or t2.axes is None:
                    continue
                if b1.overlaps(b2):
                    overlaps.append((t1.get_text(), t2.get_text()))
        if not overlaps:
            break
        for t in texts:
            if t.get_fontsize() <= 8.5 and t.get_fontsize() > 6.1:
                t.set_fontsize(t.get_fontsize() - 0.35)
    if overlaps:
        msg = f"{log_file_tag}: unresolved text overlaps -> {overlaps[:8]}"
        OVERLAP_WARNINGS.append(msg)
        log(msg)
    else:
        log(f"{log_file_tag}: no text overlaps detected")


def build_representative_curve(curves: dict[str, pd.DataFrame], ra_table: pd.DataFrame) -> pd.DataFrame:
    merged = curves["npj"].merge(
        ra_table.loc[ra_table["dataset"] == "npj", ["subject", "ra_z_within_dataset"]],
        on="subject",
        how="left",
    )
    top_sub = merged.groupby("subject")["ra_z_within_dataset"].first().sort_values(ascending=False).index[0]
    return merged[merged["subject"] == top_sub].sort_values("time_bin_hours")


def compute_curve_features(curve_df: pd.DataFrame) -> dict[str, float]:
    vals = curve_df["activity_value_raw"].to_numpy()
    n = len(vals)
    w5 = 20
    w10 = 40
    ext = np.r_[vals, vals]
    l5_means = np.array([ext[i:i+w5].mean() for i in range(n)])
    m10_means = np.array([ext[i:i+w10].mean() for i in range(n)])
    l5_idx = int(np.argmin(l5_means))
    m10_idx = int(np.argmax(m10_means))
    l5 = float(l5_means[l5_idx])
    m10 = float(m10_means[m10_idx])
    ra = (m10 - l5) / (m10 + l5 + 1e-9)
    night_mask = (curve_df["time_bin_hours"] < 6) | (curve_df["time_bin_hours"] >= 22)
    day_mask = (curve_df["time_bin_hours"] >= 8) & (curve_df["time_bin_hours"] < 20)
    return {
        "l5_idx": l5_idx,
        "m10_idx": m10_idx,
        "l5_mean": l5,
        "m10_mean": m10,
        "ra": ra,
        "nighttime_mean": float(curve_df.loc[night_mask, "activity_value_raw"].mean()),
        "daytime_mean": float(curve_df.loc[day_mask, "activity_value_raw"].mean()),
        "peak_idx": int(np.argmax(vals)),
    }


def plot_obf_axis_distribution(ax, scores: pd.DataFrame, sep_df: pd.DataFrame):
    order = ["control", "adhd", "clinical", "depression", "schizophrenia"]
    xpos = np.arange(len(order))
    rng = np.random.default_rng(42)
    for i, cohort in enumerate(order):
        vals = scores.loc[scores["cohort"] == cohort, "obf_clinical_vs_control_axis"].dropna().to_numpy()
        if len(vals) == 0:
            continue
        parts = ax.violinplot([vals], positions=[i], widths=0.8, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(COLORS["clinical"])
            pc.set_edgecolor("white")
            pc.set_alpha(0.32)
        jitter = rng.normal(i, 0.05, size=len(vals))
        ax.scatter(jitter, vals, s=10, color="#4A5568", alpha=0.35, zorder=3, linewidths=0)
        med = np.median(vals)
        ax.plot([i - 0.22, i + 0.22], [med, med], color="#1A202C", lw=1.2, zorder=4)
    style_axis(ax, grid_axis="y")
    ax.set_xticks(xpos)
    ax.set_xticklabels([c.title() if c != "adhd" else "ADHD" for c in order], rotation=25, ha="right")
    ax.set_ylabel("Clinical temporal-\nstructure axis")
    row = sep_df.loc[sep_df["axis"] == "obf_clinical_vs_control_axis"].iloc[0]
    ax.text(
        0.02, 0.98,
        f"F={row['f_stat']:.2f}\np={row['p_value']:.2e}\nη²={row['eta_squared']:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2),
    )


def make_figure1(curves, tables):
    fig = plt.figure(figsize=(7.48, 8.27))
    gs = GridSpec(4, 12, figure=fig, height_ratios=[1.2, 2.4, 2.0, 2.0], hspace=0.75, wspace=0.8)
    fig.suptitle("Raw actigraphy reveals structured population and clinical axes", y=0.992, fontsize=11.5, fontweight="bold")

    axA = fig.add_subplot(gs[0, :]); axA.set_axis_off(); add_panel_label(axA, "A")
    boxes = [
        (0.01, 0.22, 0.19, 0.54, "NHANES\nn=14,664\npopulation", "#EDF2F7"),
        (0.23, 0.22, 0.19, 0.54, "OBF\nn=162\nclinical", "#F7FAFC"),
        (0.50, 0.22, 0.17, 0.54, "NPJ\nn=50\nMRI", "#F0FFF4"),
        (0.70, 0.22, 0.17, 0.54, "ds006131\nn=40\nMRI", "#FFFAF0"),
        (0.38, 0.28, 0.09, 0.42, "Shared\n24-h\nprofiles", "#EBF8FF"),
        (0.88, 0.28, 0.10, 0.42, "Brain\nmorphology", "#FAF5FF"),
    ]
    patches = {}
    for x, y, w, h, txt, fc in boxes:
        patches[txt] = draw_schematic_box(axA, (x, y), w, h, txt, fc, fontsize=8)
    draw_arrow(axA, (0.20, 0.49), (0.38, 0.49))
    draw_arrow(axA, (0.42, 0.49), (0.50, 0.49))
    draw_arrow(axA, (0.42, 0.49), (0.70, 0.49))
    draw_arrow(axA, (0.67, 0.49), (0.88, 0.49))
    draw_arrow(axA, (0.87, 0.49), (0.88, 0.49))
    axA.set_title("Cohort architecture", pad=6)

    parentB = fig.add_subplot(gs[1, 0:6]); parentB.set_axis_off(); add_panel_label(parentB, "B"); parentB.set_title("MRI raw profiles", pad=12)
    gsB = gs[1, 0:6].subgridspec(2, 1, hspace=0.35)
    axB1 = fig.add_subplot(gsB[0, 0]); plot_raw_24h_panel(axB1, curves["npj"], COLORS["npj"], None, subtitle="NPJ | smartwatch accelerometry | n=50")
    axB2 = fig.add_subplot(gsB[1, 0]); plot_raw_24h_panel(axB2, curves["ds006131"], COLORS["ds"], None, subtitle="ds006131 | page-summary ENMO/activity | n=40")

    parentC = fig.add_subplot(gs[1, 6:12]); parentC.set_axis_off(); add_panel_label(parentC, "C"); parentC.set_title("Clinical raw profiles", pad=12)
    gsC = gs[1, 6:12].subgridspec(2, 1, hspace=0.30, height_ratios=[3, 1])
    axC1 = fig.add_subplot(gsC[0, 0])
    obf_scores = tables["obf_axis_scores"]
    cdf = curves["obf"].merge(obf_scores[["subject", "cohort", "obf_clinical_vs_control_axis"]], on=["subject"], how="left")
    q1 = cdf.groupby("subject")["obf_clinical_vs_control_axis"].first().quantile(1/3)
    q2 = cdf.groupby("subject")["obf_clinical_vs_control_axis"].first().quantile(2/3)
    low_sub = cdf.groupby("subject")["obf_clinical_vs_control_axis"].first()
    low_ids = low_sub[low_sub <= q1].index
    high_ids = low_sub[low_sub >= q2].index
    plot_raw_24h_panel(axC1, cdf[cdf["subject"].isin(low_ids)], "#6B7280", None, subtitle="OBF | low clinical-axis subjects")
    summary_high = cdf[cdf["subject"].isin(high_ids)]
    sumh = summary_high.groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axC1.plot(sumh.index, sumh.values, color=COLORS["clinical"], lw=2.0)
    axC1.text(0.97, 0.96, "High clinical-axis median", transform=axC1.transAxes, ha="right", va="top",
              fontsize=FIG_FONT["annot"], color=COLORS["clinical"],
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    axC2 = fig.add_subplot(gsC[1, 0]); axC2.set_axis_off()
    axC2.text(0.01, 0.75, "NHANES raw epoch tables were found locally but not used here because\nclock-time reconstruction was not clean enough for a manuscript panel.", fontsize=FIG_FONT["annot"])
    axC2.text(0.01, 0.15, "Panels E-F use full NHANES derived-feature associations.", fontsize=FIG_FONT["annot"], color="#4A5568")

    axD = fig.add_subplot(gs[2, 0:4]); add_panel_label(axD, "D")
    rep_curve = build_representative_curve(curves, tables["ra_subjects"])
    feats = compute_curve_features(rep_curve)
    style_axis(axD)
    axD.axvspan(0, 6, color=COLORS["night"], zorder=0); axD.axvspan(22, 24, color=COLORS["night"], zorder=0)
    axD.plot(rep_curve["time_bin_hours"], rep_curve["activity_value_z_within_subject"], color=COLORS["rest"], lw=1.8)
    axD.set_xlim(0, 24); axD.set_xticks([0, 6, 12, 18, 24]); axD.set_xlabel("Clock time (h)"); axD.set_ylabel("z activity"); axD.set_title("Feature extraction", pad=10)
    def shade_window(start_idx, length, color, alpha):
        start = start_idx / 4.0
        end = (start_idx + length) / 4.0
        if end <= 24:
            axD.axvspan(start, end, color=color, alpha=alpha, zorder=0)
        else:
            axD.axvspan(start, 24, color=color, alpha=alpha, zorder=0)
            axD.axvspan(0, end - 24, color=color, alpha=alpha, zorder=0)
    shade_window(feats["l5_idx"], 20, COLORS["rest"], 0.12)
    shade_window(feats["m10_idx"], 40, COLORS["activation"], 0.10)
    peak_hour = feats["peak_idx"] / 4.0
    axD.annotate("L5 / quiet period", xy=(feats["l5_idx"]/4.0, -0.8), xytext=(0.5, -1.45),
                 arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=FIG_FONT["annot"])
    axD.annotate("M10 / active period", xy=(feats["m10_idx"]/4.0 + 2, 1.0), xytext=(7.0, 1.05),
                 arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=FIG_FONT["annot"])
    axD.annotate("Nighttime mean", xy=(2.5, -0.4), xytext=(0.7, 0.55), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=FIG_FONT["annot"])
    axD.text(0.98, 0.05, f"RA={feats['ra']:.2f}", transform=axD.transAxes, ha="right", va="bottom",
             fontsize=FIG_FONT["annot"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    axE = fig.add_subplot(gs[2, 4:8]); add_panel_label(axE, "E"); axE.set_axis_off()
    gsE = gs[2, 4:8].subgridspec(1, 2, wspace=0.45)
    loadings = tables["nhanes_loadings"]
    axE1 = fig.add_subplot(gsE[0, 0]); axE2 = fig.add_subplot(gsE[0, 1])
    pc1_feats = ["m10_mean", "active_hour_value", "daytime_mean", "active_quiet_amplitude"]
    pc2_feats = ["relative_amplitude", "quietest_hour_value", "l5_mean", "hourly_entropy", "nighttime_mean"]
    d1 = loadings.set_index("feature").loc[pc1_feats]["pc1_loading"].sort_values()
    d2 = loadings.set_index("feature").loc[pc2_feats]["pc2_loading"].sort_values()
    axE1.barh(range(len(d1)), d1.values, color=COLORS["activation"]); axE1.axvline(0, color="#A0AEC0", lw=0.8); style_axis(axE1)
    axE1.set_yticks(range(len(d1))); axE1.set_yticklabels(wrap_labels([clean_feature_name(x) for x in d1.index], 14)); axE1.set_title("PC1", fontsize=9.0)
    axE2.barh(range(len(d2)), d2.values, color=COLORS["rest_disorg"]); axE2.axvline(0, color="#A0AEC0", lw=0.8); style_axis(axE2)
    axE2.set_yticks(range(len(d2))); axE2.set_yticklabels(wrap_labels([clean_feature_name(x) for x in d2.index], 14)); axE2.set_title("PC2", fontsize=9.0)
    for ax in [axE1, axE2]:
        ax.tick_params(axis="x", labelsize=6.5)

    axF = fig.add_subplot(gs[2, 8:12]); add_panel_label(axF, "F"); axF.set_title("NHANES health", pad=10)
    rest_assoc = tables["nhanes_rest_assoc"].copy()
    pc_assoc = tables["nhanes_pc_health"].copy()
    row_map = {
        "BMXWAIST": "Waist",
        "BMXBMI": "BMI",
        "obesity": "Obesity",
        "sleep_hours": "Sleep hours",
        "diabetes_yes": "Diabetes",
        "phq9_total": "PHQ-9",
        "depression_positive": "Depression+",
    }
    rows = list(row_map.keys())
    mat = pd.DataFrame(index=rows, columns=["Rest disorganization", "Daytime activation"], dtype=float)
    for rv in rows:
        r = rest_assoc.loc[rest_assoc["variable"] == rv]
        if not r.empty:
            mat.loc[rv, "Rest disorganization"] = float(r.iloc[0]["beta_score_z"])
        a = pc_assoc.loc[(pc_assoc["score"] == "nh_pc1") & (pc_assoc["variable"] == rv)]
        if not a.empty:
            mat.loc[rv, "Daytime activation"] = float(a.iloc[0]["beta_score_z"])
    im = axF.imshow(mat.values, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="auto")
    axF.set_yticks(range(len(rows))); axF.set_yticklabels([row_map[r] for r in rows])
    axF.set_xticks([0, 1]); axF.set_xticklabels(["Rest\ndisorg.", "Daytime\nactivation"])
    for i, rv in enumerate(rows):
        for j, cv in enumerate(mat.columns):
            val = mat.iloc[i, j]
            if np.isfinite(val) and abs(val) >= 0.10:
                axF.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.6)
    cax = fig.add_axes([axF.get_position().x1 + 0.005, axF.get_position().y0, 0.012, axF.get_position().height])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.6)

    axG = fig.add_subplot(gs[3, 0:6]); add_panel_label(axG, "G"); axG.set_title("Clinical separation \u2260 RA", pad=12)
    effect_df = get_obf_effect_table(tables["metric_test_results"])
    axG.barh(np.arange(len(effect_df)), effect_df["eta_squared"], color=[color_for_family(x) for x in effect_df["family"]])
    style_axis(axG, grid_axis="x")
    axG.set_yticks(np.arange(len(effect_df))); axG.set_yticklabels(wrap_labels([clean_feature_name(x) for x in effect_df["metric"]], 16))
    axG.set_xlabel("η² across OBF cohorts")
    rel_row = effect_df.loc[effect_df["metric"] == "relative_amplitude"]
    if not rel_row.empty:
        y = int(rel_row.index[0] - effect_df.index.min())
        axG.text(rel_row["eta_squared"].iloc[0] + 0.005, y, "weak", va="center", fontsize=FIG_FONT["annot"], color=COLORS["rest"])

    parentH = fig.add_subplot(gs[3, 6:12]); parentH.set_axis_off(); add_panel_label(parentH, "H"); parentH.set_title("Clinical axis + NHANES transfer", pad=12)
    gsH = gs[3, 6:12].subgridspec(1, 2, wspace=0.55)
    axH1 = fig.add_subplot(gsH[0, 0]); plot_obf_axis_distribution(axH1, tables["obf_axis_scores"], tables["obf_axis_sep"])
    axH2 = fig.add_subplot(gsH[0, 1]); style_axis(axH2)
    counts = tables["phenotype_counts"].set_index("cohort")
    counts = counts.loc[["control", "adhd", "clinical", "depression", "schizophrenia"]]
    props = counts.div(counts.sum(axis=1), axis=0)
    stack_cols = ["globally_low", "intermediate_1", "intermediate_2"]
    stack_colors = ["#718096", "#A0AEC0", COLORS["rest_disorg"]]
    bottom = np.zeros(len(props))
    for c, col in zip(stack_colors, stack_cols):
        axH2.bar(range(len(props)), props[col], bottom=bottom, color=c, label=col.replace("_", " "))
        bottom += props[col].to_numpy()
    axH2.set_xticks(range(len(props)))
    axH2.set_xticklabels(["Ctrl", "ADHD", "Clin", "Dep", "SCZ"], rotation=25, ha="right")
    axH2.set_ylim(0, 1)
    axH2.set_ylabel("Proportion")
    stats_row = tables["phenotype_stats"].iloc[0]
    axH2.text(0.02, 0.98, f"χ²={stats_row['chi2']:.2f}\np={stats_row['p_value']:.4f}\nV={stats_row['cramers_v']:.3f}",
              transform=axH2.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    axH2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=6.5)

    fig.text(
        0.5, 0.012,
        "Actigraphy decomposes into interpretable latent axes. NHANES anchors these axes in population health; OBF shows clinical separation is dominated by temporal structure rather than RA alone.",
        ha="center", va="bottom", fontsize=7.2
    )
    return fig


def fit_line(ax, x, y, color="#222222"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return
    slope, intercept = np.polyfit(x[ok], y[ok], 1)
    xs = np.linspace(np.nanmin(x[ok]), np.nanmax(x[ok]), 100)
    ax.plot(xs, intercept + slope * xs, color=color, lw=1.8, zorder=4)


def make_figure2(curves, tables, assets):
    fig = plt.figure(figsize=(7.48, 9.05))
    gs = GridSpec(4, 12, figure=fig, height_ratios=[0.9, 2.0, 3.2, 1.8], hspace=0.75, wspace=0.8)
    fig.suptitle("Actigraphy axes dissociate across cortical morphometric domains", y=0.994, fontsize=11.5, fontweight="bold")

    axA = fig.add_subplot(gs[0, :]); axA.set_axis_off(); add_panel_label(axA, "A"); axA.set_title("MRI pooling strategy", pad=6)
    draw_schematic_box(axA, (0.03, 0.22), 0.18, 0.50, "NPJ\nn=50", "#F0FFF4")
    draw_schematic_box(axA, (0.25, 0.22), 0.18, 0.50, "ds006131\nn=40", "#FFFAF0")
    draw_schematic_box(axA, (0.47, 0.22), 0.18, 0.50, "Within-dataset\nz-scoring", "#EBF8FF")
    draw_schematic_box(axA, (0.69, 0.22), 0.28, 0.50, "Age + sex + dataset\nadjusted models\n68 Desikan parcels", "#FAF5FF")
    draw_arrow(axA, (0.21, 0.47), (0.25, 0.47)); draw_arrow(axA, (0.43, 0.47), (0.47, 0.47)); draw_arrow(axA, (0.65, 0.47), (0.69, 0.47))

    # B
    axB = fig.add_subplot(gs[1, 0:4]); add_panel_label(axB, "B"); axB.set_title("RA-MeanCurv", pad=12)
    ra_sub = tables["ra_subjects"]
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = ra_sub[ra_sub["dataset"] == ds_name]
        axB.scatter(sub["ra_z_within_dataset"], sub["curv_z_within_dataset"], s=18, color=c, alpha=0.75, label=ds_name, edgecolors="none")
    fit_line(axB, ra_sub["ra_z_within_dataset"], ra_sub["curv_z_within_dataset"], COLORS["rest"])
    style_axis(axB)
    axB.set_xlabel("Rest organization / RA z")
    axB.set_ylabel("MeanCurv z")
    summary = tables["ra_summary"].iloc[0]
    axB.text(0.03, 0.97, f"β={summary['reg_beta_ra_z']:+.3f}\np={summary['reg_p_ra']:.4f}\nn={int(summary['n'])}",
             transform=axB.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    axB.legend(loc="lower right", frameon=False, fontsize=6.5)

    # C
    axC = fig.add_subplot(gs[1, 4:8]); add_panel_label(axC, "C"); axC.set_title("Activation-ThickAvg", pad=12)
    hyp = tables["hypothesis_projected"]
    brain = tables["clinical_brain_merged"][["dataset", "subject", "global_ThickAvg"]].copy()
    act_df = hyp.merge(brain, on=["dataset", "subject"], how="inner")
    act_df["global_ThickAvg_z"] = act_df.groupby("dataset")["global_ThickAvg"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = act_df[act_df["dataset"] == ds_name]
        axC.scatter(sub["activation_score"], sub["global_ThickAvg_z"], s=18, color=c, alpha=0.75, edgecolors="none")
    fit_line(axC, act_df["activation_score"], act_df["global_ThickAvg_z"], COLORS["activation"])
    style_axis(axC)
    axC.set_xlabel("Daytime activation score")
    axC.set_ylabel("ThickAvg z")
    act_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    axC.text(0.03, 0.97, f"β={act_row['beta_score_z']:+.3f}\np={act_row['p_score']:.4f}", transform=axC.transAxes,
             ha="left", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    # D
    axD = fig.add_subplot(gs[1, 8:12]); add_panel_label(axD, "D"); axD.set_title("Clinical-GrayVol", pad=12)
    clin = tables["clinical_brain_merged"].copy()
    clin = clin.dropna(subset=["obf_clinical_vs_control_axis", "global_GrayVol", "relative_amplitude", "activation_score"]).copy()
    clin["global_GrayVol_z"] = clin.groupby("dataset")["global_GrayVol"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = clin[clin["dataset"] == ds_name]
        axD.scatter(sub["obf_clinical_vs_control_axis"], sub["global_GrayVol_z"], s=18, color=c, alpha=0.75, edgecolors="none")
    fit_line(axD, clin["obf_clinical_vs_control_axis"], clin["global_GrayVol_z"], COLORS["clinical"])
    style_axis(axD)
    axD.set_xlabel("Clinical temporal-\nstructure axis")
    axD.set_ylabel("GrayVol z")
    clin_row = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_GrayVol'").iloc[0]
    axD.text(0.03, 0.97, f"β={clin_row['beta_score']:+.3f}\np={clin_row['p_score']:.3f}\nq={clin_row['q_value_bh']:.3f}",
             transform=axD.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    plot_surface_quadriview(
        fig, gs[2, 0:4], assets, tables["ra_roi_sig"], "beta_ra_z", COLORS["rest"],
        "RA surface", f"{len(tables['ra_roi_sig'])}/68 FDR | MeanCurv", "E", mode="positive"
    )
    plot_surface_quadriview(
        fig, gs[2, 4:8], assets, tables["activation_roi_sig"], "beta_score_z", COLORS["activation"],
        "Activation surface", f"{len(tables['activation_roi_sig'])}/68 FDR | ThickAvg", "F", mode="positive"
    )
    plot_surface_quadriview(
        fig, gs[2, 8:12], assets, tables["clinical_roi_sig"], "beta_score", COLORS["clinical"],
        "Clinical surface", f"{len(tables['clinical_roi_sig'])}/68 FDR | GrayVol", "G", mode="negative"
    )

    axH = fig.add_subplot(gs[3, :]); add_panel_label(axH, "H"); axH.set_title("Dissociation matrix", pad=10); axH.set_axis_off()
    rows = ["Rest / RA", "Activation", "Clinical"]
    cols = ["MeanCurv", "ThickAvg", "GrayVol"]
    cell_data = {
        ("Rest organization", "MeanCurv"): (summary["reg_beta_ra_z"], summary["reg_p_ra"], 9, COLORS["rest"]),
        ("Rest organization", "ThickAvg"): (tables["ra_specificity"].set_index("brain_metric").loc["global_ThickAvg", "beta_ra"],
                                            tables["ra_specificity"].set_index("brain_metric").loc["global_ThickAvg", "p_ra"], 0, "#E2E8F0"),
        ("Rest organization", "GrayVol"): (tables["ra_specificity"].set_index("brain_metric").loc["global_GrayVol", "beta_ra"],
                                           tables["ra_specificity"].set_index("brain_metric").loc["global_GrayVol", "p_ra"], 0, "#E2E8F0"),
        ("Daytime activation", "MeanCurv"): (tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_MeanCurv'")["beta_score_z"].iloc[0],
                                             tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_MeanCurv'")["p_score"].iloc[0], 0, "#E2E8F0"),
        ("Daytime activation", "ThickAvg"): (act_row["beta_score_z"], act_row["p_score"], 2, COLORS["activation"]),
        ("Daytime activation", "GrayVol"): (tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_GrayVol'")["beta_score_z"].iloc[0],
                                            tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_GrayVol'")["p_score"].iloc[0], 0, "#E2E8F0"),
        ("Clinical temporal\nstructure", "MeanCurv"): (tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_MeanCurv'")["beta_score"].iloc[0],
                                                       tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_MeanCurv'")["p_score"].iloc[0], 0, "#E2E8F0"),
        ("Clinical temporal\nstructure", "ThickAvg"): (tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_ThickAvg'")["beta_score"].iloc[0],
                                                       tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_ThickAvg'")["p_score"].iloc[0], 0, "#E2E8F0"),
        ("Clinical temporal\nstructure", "GrayVol"): (clin_row["beta_score"], clin_row["p_score"], 3, COLORS["clinical"]),
    }
    x0, y0, w, h = 0.19, 0.10, 0.22, 0.21
    for j, col in enumerate(cols):
        axH.text(x0 + (j + 0.5) * w, 0.94, col, ha="center", va="top", fontsize=8.0, fontweight="bold")
    for i, row in enumerate(rows):
        y = 0.70 - i * h
        axH.text(0.03, y + h / 2, row, ha="left", va="center", fontsize=7.3, fontweight="bold")
        for j, col in enumerate(cols):
            lookup_row = {"Rest / RA": "Rest organization", "Activation": "Daytime activation", "Clinical": "Clinical temporal\nstructure"}[row]
            beta, pval, nrois, fc = cell_data[(lookup_row, col)]
            rect = Rectangle((x0 + j * w, y), w - 0.012, h - 0.03, facecolor=fc if fc != "#E2E8F0" else "#F7FAFC",
                             edgecolor="#CBD5E0", lw=0.8)
            axH.add_patch(rect)
            axH.text(x0 + j * w + (w - 0.012) / 2, y + (h - 0.03) * 0.56, f"β={beta:+.2f}", ha="center", va="center", fontsize=6.6)
            axH.text(x0 + j * w + (w - 0.012) / 2, y + (h - 0.03) * 0.28, f"p={pval:.3g}", ha="center", va="center", fontsize=6.1)
            if nrois:
                axH.text(x0 + j * w + (w - 0.012) / 2, y + (h - 0.03) * 0.08, f"{nrois} ROI", ha="center", va="center", fontsize=5.8, color="#4A5568")
    return fig


def make_figure3(curves, tables):
    fig = plt.figure(figsize=(7.48, 8.27))
    gs = GridSpec(4, 12, figure=fig, height_ratios=[2.3, 2.0, 2.0, 1.5], hspace=0.8, wspace=0.85)
    fig.suptitle("Raw temporal structure, robustness, and transdiagnostic specificity", y=0.994, fontsize=11.5, fontweight="bold")
    summary = tables["ra_summary"].iloc[0]
    act_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    act_mean_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_MeanCurv'").iloc[0]
    act_gray_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_GrayVol'").iloc[0]

    mri_curves = pd.concat([curves["npj"], curves["ds006131"]], ignore_index=True)
    merge = mri_curves.merge(tables["ra_subjects"][["dataset", "subject", "ra_z_within_dataset"]], on=["dataset", "subject"], how="left")
    q1, q2 = merge.groupby(["dataset", "subject"])["ra_z_within_dataset"].first().reset_index()["ra_z_within_dataset"].quantile([1/3, 2/3]).tolist()
    subject_ra = merge.groupby(["dataset", "subject"])["ra_z_within_dataset"].first().reset_index()
    low_keys = set(map(tuple, subject_ra[subject_ra["ra_z_within_dataset"] <= q1][["dataset", "subject"]].to_records(index=False)))
    high_keys = set(map(tuple, subject_ra[subject_ra["ra_z_within_dataset"] >= q2][["dataset", "subject"]].to_records(index=False)))

    axA = fig.add_subplot(gs[0, 0:4]); add_panel_label(axA, "A"); axA.set_title("Rest organization extremes", pad=10)
    low_df = merge[[ (d, s) in low_keys for d, s in zip(merge["dataset"], merge["subject"]) ]]
    high_df = merge[[ (d, s) in high_keys for d, s in zip(merge["dataset"], merge["subject"]) ]]
    plot_raw_24h_panel(axA, low_df, "#718096", "Low tertile", n_lines=18)
    med_high = high_df.groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axA.plot(med_high.index, med_high.values, color=COLORS["rest"], lw=2.0)
    axA.text(0.97, 0.96, "High tertile median", transform=axA.transAxes, ha="right", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    axB = fig.add_subplot(gs[0, 4:8]); add_panel_label(axB, "B"); axB.set_title("Daytime activation extremes", pad=10)
    act_merge = mri_curves.merge(tables["hypothesis_projected"][["dataset", "subject", "activation_score"]], on=["dataset", "subject"], how="left")
    act_sub = act_merge.groupby(["dataset", "subject"])["activation_score"].first().reset_index()
    aq1, aq2 = act_sub["activation_score"].quantile([1/3, 2/3]).tolist()
    lowk = set(map(tuple, act_sub[act_sub["activation_score"] <= aq1][["dataset", "subject"]].to_records(index=False)))
    highk = set(map(tuple, act_sub[act_sub["activation_score"] >= aq2][["dataset", "subject"]].to_records(index=False)))
    low_df = act_merge[[ (d, s) in lowk for d, s in zip(act_merge["dataset"], act_merge["subject"]) ]]
    high_df = act_merge[[ (d, s) in highk for d, s in zip(act_merge["dataset"], act_merge["subject"]) ]]
    plot_raw_24h_panel(axB, low_df, "#718096", "Low tertile", n_lines=18)
    med_high = high_df.groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axB.plot(med_high.index, med_high.values, color=COLORS["activation"], lw=2.0)
    axB.text(0.97, 0.96, "High tertile median", transform=axB.transAxes, ha="right", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    axC = fig.add_subplot(gs[0, 8:12]); add_panel_label(axC, "C"); axC.set_title("Clinical structure extremes", pad=10)
    obf = curves["obf"].merge(tables["obf_axis_scores"][["subject", "obf_clinical_vs_control_axis"]], on="subject", how="left")
    csub = obf.groupby("subject")["obf_clinical_vs_control_axis"].first()
    cq1, cq2 = csub.quantile([1/3, 2/3]).tolist()
    low_df = obf[obf["subject"].isin(csub[csub <= cq1].index)]
    high_df = obf[obf["subject"].isin(csub[csub >= cq2].index)]
    plot_raw_24h_panel(axC, low_df, "#718096", "Low tertile", n_lines=18)
    med_high = high_df.groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axC.plot(med_high.index, med_high.values, color=COLORS["clinical"], lw=2.0)
    axC.text(0.97, 0.96, "High tertile median", transform=axC.transAxes, ha="right", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    axD = fig.add_subplot(gs[1, 0:6]); add_panel_label(axD, "D"); axD.set_title("RA → MeanCurv robustness", pad=10)
    fals = tables["ra_falsification"].copy()
    order = ["baseline", "robust_rlm", "+activation", "+morph", "npj_only", "ds_only"]
    disp = {
        "baseline": "Baseline pooled",
        "robust_rlm": "Robust regression",
        "+activation": "+ activation",
        "+morph": "+ ThickAvg + gray_fraction",
        "npj_only": "NPJ only",
        "ds_only": "ds006131 only",
    }
    y = np.arange(len(order))
    vals = fals.set_index("model").loc[order]
    axD.axvline(0, color="#A0AEC0", lw=0.8)
    axD.scatter(vals["beta_ra"], y, color=COLORS["rest"], s=34, zorder=3)
    for i, (_, row) in enumerate(vals.iterrows()):
        axD.text(row["beta_ra"] + 0.01, i, f"p={row['p_ra']:.3g}", va="center", fontsize=FIG_FONT["annot"])
    loo = tables["ra_loo"]
    axD.hlines(len(order), loo["beta"].min(), loo["beta"].max(), color=COLORS["rest"], lw=2.2)
    axD.scatter([loo["beta"].mean()], [len(order)], color=COLORS["rest"], s=34)
    style_axis(axD, grid_axis="x")
    axD.set_yticks(list(y) + [len(order)])
    axD.set_yticklabels([disp[o] for o in order] + ["Leave-one-out range"])
    axD.set_xlabel("β")
    axD.invert_yaxis()

    axE = fig.add_subplot(gs[1, 6:12]); add_panel_label(axE, "E"); axE.set_title("Clinical separation is not RA", pad=10)
    broad_row = tables["obf_axis_sep"].query("axis == 'obf_clinical_vs_control_axis'").iloc[0]
    ra_null = pd.read_csv(ROOT / "cross_dataset_results" / "falsification_obf_rest_axis_vs_ra_group_separation.csv")
    rows = [
        ("Broad clinical axis", broad_row["eta_squared"], COLORS["clinical"]),
        ("Daily total CV", tables["metric_test_results"].set_index("metric").loc["daily_total_cv", "eta_squared"], COLORS["clinical"]),
        ("Daily mean CV", tables["metric_test_results"].set_index("metric").loc["daily_mean_cv", "eta_squared"], COLORS["clinical"]),
        ("Active-value consistency", tables["metric_test_results"].set_index("metric").loc["active_value_consistency", "eta_squared"], COLORS["clinical"]),
        ("Transition rate", tables["metric_test_results"].set_index("metric").loc["transition_rate", "eta_squared"], COLORS["clinical"]),
        ("Longest inactive bout", tables["metric_test_results"].set_index("metric").loc["longest_inactive_bout_hours", "eta_squared"], COLORS["clinical"]),
        ("RA", ra_null.set_index("metric").loc["relative_amplitude", "eta2"], COLORS["rest"]),
        ("Projected nh_pc2", ra_null.set_index("metric").loc["nh_pc2", "eta2"], COLORS["rest_disorg"]),
    ]
    rows = sorted(rows, key=lambda x: x[1])
    axE.barh(np.arange(len(rows)), [r[1] for r in rows], color=[r[2] for r in rows])
    style_axis(axE, grid_axis="x")
    axE.set_yticks(np.arange(len(rows))); axE.set_yticklabels(wrap_labels([r[0] for r in rows], 18))
    axE.set_xlabel("η²")

    axF = fig.add_subplot(gs[2, 0:6]); add_panel_label(axF, "F"); axF.set_title("Broad vs split axes", pad=12)
    broad = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis'")
    split = tables["depadhd_joint_global"]
    rowsF = [
        ("Broad clinical vs control", float(broad.loc[broad["brain_metric"] == "global_GrayVol", "beta_score"].iloc[0]),
         float(broad.loc[broad["brain_metric"] == "global_GrayVol", "p_score"].iloc[0]), COLORS["clinical"]),
        ("Depression vs control", float(split.loc[(split["score"] == "obf_depression_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "beta_score"].iloc[0]),
         float(split.loc[(split["score"] == "obf_depression_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "p_score"].iloc[0]), "#68D391"),
        ("ADHD vs control", float(split.loc[(split["score"] == "obf_adhd_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "beta_score"].iloc[0]),
         float(split.loc[(split["score"] == "obf_adhd_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "p_score"].iloc[0]), "#9AE6B4"),
    ]
    y = np.arange(len(rowsF))
    axF.axvline(0, color="#A0AEC0", lw=0.8)
    axF.scatter([r[1] for r in rowsF], y, s=42, color=[r[3] for r in rowsF])
    for i, r in enumerate(rowsF):
        axF.text(r[1] + 0.01, i, f"p={r[2]:.3g}", va="center", fontsize=FIG_FONT["annot"])
    style_axis(axF, grid_axis="x")
    axF.set_yticks(y); axF.set_yticklabels(wrap_labels([r[0] for r in rowsF], 18))
    axF.set_xlabel("Global GrayVol β")
    axF.invert_yaxis()

    axG = fig.add_subplot(gs[2, 6:12]); add_panel_label(axG, "G"); axG.set_title("Joint matrix", pad=12)
    axG.set_axis_off()
    rows = ["MeanCurv", "ThickAvg", "GrayVol"]
    cols = ["Rest / RA", "Activation", "Clinical"]
    matrix = np.array([
        [summary["reg_beta_ra_z"], act_mean_row["beta_score_z"], broad.loc[broad["brain_metric"] == "global_MeanCurv", "beta_score"].iloc[0]],
        [tables["ra_specificity"].set_index("brain_metric").loc["global_ThickAvg", "beta_ra"], act_row["beta_score_z"], broad.loc[broad["brain_metric"] == "global_ThickAvg", "beta_score"].iloc[0]],
        [tables["ra_specificity"].set_index("brain_metric").loc["global_GrayVol", "beta_ra"], act_gray_row["beta_score_z"], broad.loc[broad["brain_metric"] == "global_GrayVol", "beta_score"].iloc[0]],
    ], dtype=float)
    pmat = np.array([
        [summary["reg_p_ra"], act_mean_row["p_score"], broad.loc[broad["brain_metric"] == "global_MeanCurv", "p_score"].iloc[0]],
        [tables["ra_specificity"].set_index("brain_metric").loc["global_ThickAvg", "p_ra"], act_row["p_score"], broad.loc[broad["brain_metric"] == "global_ThickAvg", "p_score"].iloc[0]],
        [tables["ra_specificity"].set_index("brain_metric").loc["global_GrayVol", "p_ra"], act_gray_row["p_score"], broad.loc[broad["brain_metric"] == "global_GrayVol", "p_score"].iloc[0]],
    ], dtype=float)
    vmax = np.nanmax(np.abs(matrix))
    for i, row in enumerate(rows):
        axG.text(0.02, 0.78 - i * 0.24, row, ha="left", va="center", fontsize=7.4, fontweight="bold")
        for j, col in enumerate(cols):
            x = 0.41 + j * 0.18
            y0 = 0.68 - i * 0.24
            val = matrix[i, j]
            frac = abs(val) / vmax if vmax else 0
            base = [COLORS["rest"], COLORS["activation"], COLORS["clinical"]][j]
            fc = mcolors.to_rgba(base, 0.15 + 0.55 * frac if pmat[i, j] < 0.05 else 0.08)
            rect = Rectangle((x, y0), 0.14, 0.15, facecolor=fc, edgecolor="#CBD5E0", lw=0.8)
            axG.add_patch(rect)
            axG.text(x + 0.07, y0 + 0.090, f"{val:+.2f}", ha="center", va="center", fontsize=7.0)
            axG.text(x + 0.07, y0 + 0.035, "*" if pmat[i, j] < 0.05 else "n.s.", ha="center", va="center", fontsize=6.1, color="#4A5568")
    for j, col in enumerate(cols):
        axG.text(0.48 + j * 0.18, 0.96, col, ha="center", va="top", fontsize=7.2, fontweight="bold")

    axH = fig.add_subplot(gs[3, :]); add_panel_label(axH, "H"); axH.set_axis_off(); axH.set_title("Synthesis", pad=10)
    left_x = [0.04, 0.04, 0.04]
    yv = [0.67, 0.40, 0.13]
    texts = [
        ("Rest organization\nquiet nights / day-night separation", COLORS["rest"]),
        ("Daytime activation\nwake motor engagement", COLORS["activation"]),
        ("Clinical temporal structure\nfragmentation / stability", COLORS["clinical"]),
    ]
    mids = ["NHANES\npopulation health", "NPJ + ds006131\nbrain transfer", "OBF\ntransdiagnostic structure"]
    rights = ["MeanCurv", "ThickAvg", "GrayVol"]
    for (txt, col), y in zip(texts, yv):
        draw_schematic_box(axH, (0.03, y), 0.20, 0.16, txt, mcolors.to_rgba(col, 0.12), fontsize=7.3)
    for y, txt in zip(yv, mids):
        draw_schematic_box(axH, (0.39, y), 0.18, 0.16, txt, "#F7FAFC", fontsize=7.3)
    for y, txt, col in zip(yv, rights, [COLORS["rest"], COLORS["activation"], COLORS["clinical"]]):
        draw_schematic_box(axH, (0.72, y), 0.17, 0.16, txt, mcolors.to_rgba(col, 0.10), fontsize=7.5)
    for y in [0.75, 0.48, 0.21]:
        draw_arrow(axH, (0.23, y), (0.39, y))
        draw_arrow(axH, (0.57, y), (0.72, y))
    axH.text(0.5, -0.06, "Actigraphy is not one activity scalar; it is a structured behavioral phenotype space.",
             transform=axH.transAxes, ha="center", va="top", fontsize=7.4)
    return fig


def draw_feature_curve_panel(ax, rep_curve: pd.DataFrame, feats: dict[str, float]):
    style_axis(ax)
    ax.axvspan(0, 6, color=COLORS["night"], zorder=0)
    ax.axvspan(22, 24, color=COLORS["night"], zorder=0)
    ax.plot(rep_curve["time_bin_hours"], rep_curve["activity_value_z_within_subject"], color=COLORS["rest"], lw=2.0)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (h)")
    ax.set_ylabel("z activity")
    def shade_window(start_idx, length, color, alpha):
        start = start_idx / 4.0
        end = (start_idx + length) / 4.0
        if end <= 24:
            ax.axvspan(start, end, color=color, alpha=alpha, zorder=0)
        else:
            ax.axvspan(start, 24, color=color, alpha=alpha, zorder=0)
            ax.axvspan(0, end - 24, color=color, alpha=alpha, zorder=0)
    shade_window(feats["l5_idx"], 20, COLORS["rest"], 0.12)
    shade_window(feats["m10_idx"], 40, COLORS["activation"], 0.10)
    ax.annotate("L5", xy=(feats["l5_idx"] / 4.0, -0.7), xytext=(1.0, -1.4), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=FIG_FONT["annot"])
    ax.annotate("M10", xy=(feats["m10_idx"] / 4.0 + 1.8, 0.9), xytext=(12.2, 1.5), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=FIG_FONT["annot"])
    ax.annotate("Night mean", xy=(2.2, -0.3), xytext=(0.8, 0.55), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=FIG_FONT["annot"])
    ax.text(0.98, 0.03, f"RA={feats['ra']:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=FIG_FONT["annot"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))


def simple_selectivity_matrix(ax, tables, compact: bool = False):
    summary = tables["ra_summary"].iloc[0]
    act_thick = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    act_gray = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_GrayVol'").iloc[0]
    act_mean = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_MeanCurv'").iloc[0]
    clin = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis'")
    clin_gray = clin.loc[clin["brain_metric"] == "global_GrayVol"].iloc[0]
    clin_mean = clin.loc[clin["brain_metric"] == "global_MeanCurv"].iloc[0]
    clin_thick = clin.loc[clin["brain_metric"] == "global_ThickAvg"].iloc[0]
    ra_spec = tables["ra_specificity"].set_index("brain_metric")

    rows = ["Rest / RA", "Activation", "Clinical"]
    cols = ["MeanCurv", "ThickAvg", "GrayVol"]
    betas = np.array([
        [summary["reg_beta_ra_z"], ra_spec.loc["global_ThickAvg", "beta_ra"], ra_spec.loc["global_GrayVol", "beta_ra"]],
        [act_mean["beta_score_z"], act_thick["beta_score_z"], act_gray["beta_score_z"]],
        [clin_mean["beta_score"], clin_thick["beta_score"], clin_gray["beta_score"]],
    ], dtype=float)
    ps = np.array([
        [summary["reg_p_ra"], ra_spec.loc["global_ThickAvg", "p_ra"], ra_spec.loc["global_GrayVol", "p_ra"]],
        [act_mean["p_score"], act_thick["p_score"], act_gray["p_score"]],
        [clin_mean["p_score"], clin_thick["p_score"], clin_gray["p_score"]],
    ], dtype=float)
    roi_counts = np.array([[9, 0, 0], [0, 2, 0], [0, 0, 3]])
    style_axis(ax)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(cols)
    ax.set_yticks(range(3)); ax.set_yticklabels(rows)
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            base = [COLORS["rest"], COLORS["activation"], COLORS["clinical"]][i]
            fc = mcolors.to_rgba(base, 0.75 if i == j else 0.10)
            rect = Rectangle((j - 0.42, i - 0.38), 0.84, 0.76, facecolor=fc, edgecolor="#CBD5E0", lw=0.8)
            ax.add_patch(rect)
            ax.text(j, i - 0.08, f"{betas[i, j]:+.2f}", ha="center", va="center", fontsize=8 if compact else 8.3)
            if compact and i == j:
                sig_y = i + 0.10
            else:
                sig_y = i + 0.13
            if not (compact and i == j and roi_counts[i, j] > 0):
                ax.text(j, sig_y, "*" if ps[i, j] < 0.05 else "n.s.", ha="center", va="center", fontsize=6.6, color="#374151")
            if i == j:
                ax.text(j, i + 0.24, f"{roi_counts[i, j]} ROI", ha="center", va="center", fontsize=5.8, color="#4A5568")
    despine(ax)
    ax.tick_params(length=0)


def short_roi_panel_title(roi: str) -> str:
    hemi, parcel, metric = parse_roi_components(roi)
    hemi_txt = "L" if hemi == "lh" else "R"
    base = parcel.replace("ctx-", "").replace("-", " ") if parcel else roi
    base = base.replace("rostralmiddlefrontal", "rostral mid frontal")
    base = base.replace("caudalanteriorcingulate", "caudal ant cing")
    base = base.replace("parsopercularis", "pars operc")
    base = base.replace("inferiortemporal", "inferior temp")
    base = base.replace("middletemporal", "middle temp")
    base = base.replace("pericalcarine", "pericalc")
    base = base.replace("supramarginal", "supramarg")
    return f"{hemi_txt} {textwrap.shorten(base, width=18, placeholder='')}".strip()


def plot_roi_scatter_grid(fig, subspec, df: pd.DataFrame, roi_results: pd.DataFrame, roi_col: str, beta_col: str, p_col: str,
                          q_col: str, x_col: str, y_metric_label: str, axis_color: str, panel_label: str, title: str):
    parent = fig.add_subplot(subspec)
    parent.set_axis_off()
    add_panel_label(parent, panel_label)
    sub = subspec.subgridspec(2, 2, wspace=0.28, hspace=0.42)
    roi_top = roi_results.sort_values(q_col).head(4).reset_index(drop=True)
    for i, (_, row) in enumerate(roi_top.iterrows()):
        ax = fig.add_subplot(sub[i // 2, i % 2])
        roi = row["roi"]
        work = df[["dataset", x_col, roi]].replace([np.inf, -np.inf], np.nan).dropna().copy()
        work["roi_z"] = work.groupby("dataset")[roi].transform(lambda s: stats.zscore(s, nan_policy="omit"))
        work = work.dropna(subset=["roi_z", x_col])
        for ds_name, c, m in [("npj", COLORS["npj"], "o"), ("ds006131", COLORS["ds"], "^")]:
            part = work[work["dataset"] == ds_name]
            if part.empty:
                continue
            ax.scatter(part[x_col], part["roi_z"], s=12, color=c, alpha=0.78, edgecolors="none", marker=m)
        if len(work) >= 3:
            fit_line(ax, work[x_col], work["roi_z"], axis_color)
        style_axis(ax)
        ax.set_title(short_roi_panel_title(roi), loc="left", pad=6, fontsize=8.6)
        ax.set_xlabel("Score z", fontsize=7.8)
        ax.set_ylabel(f"{y_metric_label} z", fontsize=7.8)
        ax.tick_params(labelsize=7.0)
        ax.text(
            0.03, 0.97,
            format_stat_box([
                f"β = {row[beta_col]:+.2f}",
                f"p = {row[p_col]:.3g}",
                f"q = {row[q_col]:.3g}",
            ]),
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5)
        )


def draw_crosswalk_summary_panel(ax):
    ax.axis("off")
    rows = [
        ("Clinical", "Adverse noisy-night", "Night up; RA/AC24 down"),
        ("ADHD", "Noisy-night + activated", "Night up; Day/ActiveHr up"),
        ("Depression", "Lower activation", "Day/ActiveHr down"),
        ("Schizophrenia", "Compressed low-output", "Day down; D/N up"),
    ]
    x_group, x_match, x_note = 0.02, 0.28, 0.70
    ax.text(x_group, 0.97, "OBF group", fontsize=8.6, fontweight="bold", va="top")
    ax.text(x_match, 0.97, "NHANES match", fontsize=8.6, fontweight="bold", va="top")
    ax.text(x_note, 0.97, "Shared signature", fontsize=8.6, fontweight="bold", va="top")
    y = 0.84
    for i, (grp, match, note) in enumerate(rows):
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.01, y - 0.10), 0.98, 0.115, facecolor="#F7FAFC", edgecolor="none"))
        ax.text(x_group, y, grp, fontsize=8.3, fontweight="bold", va="top")
        ax.text(x_match, y, match, fontsize=8.0, va="top")
        ax.text(x_note, y, note, fontsize=7.7, va="top")
        y -= 0.17


# Override the earlier crowded figure builders with leaner layouts.
def make_figure1(curves, tables):
    fig = plt.figure(figsize=(7.6, 8.7))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[2.15, 1.55, 1.7], hspace=0.42, wspace=0.28)
    fig.suptitle("Raw actigraphy reveals structured population and clinical axes", y=0.992, fontsize=11.5, fontweight="bold")

    parentA = fig.add_subplot(gs[0, 0]); parentA.set_axis_off(); add_panel_label(parentA, "A"); parentA.set_title("MRI raw 24-h profiles", pad=8)
    subA = gs[0, 0].subgridspec(2, 1, hspace=0.20)
    axA1 = fig.add_subplot(subA[0, 0]); plot_raw_24h_panel(axA1, curves["npj"], COLORS["npj"], None, subtitle="NPJ | n=50")
    axA2 = fig.add_subplot(subA[1, 0]); plot_raw_24h_panel(axA2, curves["ds006131"], COLORS["ds"], None, subtitle="ds006131 | n=40")

    parentB = fig.add_subplot(gs[0, 1]); parentB.set_axis_off(); add_panel_label(parentB, "B"); parentB.set_title("Clinical raw + extracted features", pad=8)
    subB = gs[0, 1].subgridspec(1, 2, wspace=0.28, width_ratios=[1.05, 1.0])
    axB1 = fig.add_subplot(subB[0, 0])
    obf_scores = tables["obf_axis_scores"]
    cdf = curves["obf"].merge(obf_scores[["subject", "cohort", "obf_clinical_vs_control_axis"]], on=["subject"], how="left")
    subj_axis = cdf.groupby("subject")["obf_clinical_vs_control_axis"].first()
    q1, q2 = subj_axis.quantile([1/3, 2/3]).tolist()
    low_ids = subj_axis[subj_axis <= q1].index
    high_ids = subj_axis[subj_axis >= q2].index
    plot_raw_24h_panel(axB1, cdf[cdf["subject"].isin(low_ids)], "#718096", None, subtitle="Low clinical-axis")
    high_sum = cdf[cdf["subject"].isin(high_ids)].groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axB1.plot(high_sum.index, high_sum.values, color=COLORS["clinical"], lw=2.0)
    axB1.text(0.94, 0.90, "High median", transform=axB1.transAxes, ha="right", va="top", fontsize=FIG_FONT["annot"],
              color=COLORS["clinical"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    axB2 = fig.add_subplot(subB[0, 1])
    rep_curve = build_representative_curve(curves, tables["ra_subjects"])
    feats = compute_curve_features(rep_curve)
    draw_feature_curve_panel(axB2, rep_curve, feats)

    parentC = fig.add_subplot(gs[1, 0]); parentC.set_axis_off(); add_panel_label(parentC, "C"); parentC.set_title("NHANES axes", pad=8)
    subC = gs[1, 0].subgridspec(1, 2, wspace=0.35)
    axC1 = fig.add_subplot(subC[0, 0]); axC2 = fig.add_subplot(subC[0, 1])
    loadings = tables["nhanes_loadings"]
    pc1_feats = ["m10_mean", "active_hour_value", "daytime_mean", "active_quiet_amplitude"]
    pc2_feats = ["relative_amplitude", "quietest_hour_value", "l5_mean", "hourly_entropy", "nighttime_mean"]
    d1 = loadings.set_index("feature").loc[pc1_feats]["pc1_loading"].sort_values()
    d2 = loadings.set_index("feature").loc[pc2_feats]["pc2_loading"].sort_values()
    axC1.barh(range(len(d1)), d1.values, color=COLORS["activation"]); axC1.axvline(0, color="#A0AEC0", lw=0.8); style_axis(axC1)
    axC1.set_title("PC1", fontsize=9.0); axC1.set_yticks(range(len(d1))); axC1.set_yticklabels(wrap_labels([clean_feature_name(x) for x in d1.index], 14))
    axC2.barh(range(len(d2)), d2.values, color=COLORS["rest_disorg"]); axC2.axvline(0, color="#A0AEC0", lw=0.8); style_axis(axC2)
    axC2.set_title("PC2", fontsize=9.0); axC2.set_yticks(range(len(d2))); axC2.set_yticklabels(wrap_labels([clean_feature_name(x) for x in d2.index], 14))

    axD = fig.add_subplot(gs[1, 1]); add_panel_label(axD, "D"); axD.set_title("NHANES health correlates", pad=8)
    rest_assoc = tables["nhanes_rest_assoc"].copy()
    pc_assoc = tables["nhanes_pc_health"].copy()
    row_map = {"BMXWAIST": "Waist", "BMXBMI": "BMI", "obesity": "Obesity", "sleep_hours": "Sleep hours", "diabetes_yes": "Diabetes", "phq9_total": "PHQ-9", "depression_positive": "Depression+"}
    rows = list(row_map.keys())
    mat = pd.DataFrame(index=rows, columns=["PC2", "PC1"], dtype=float)
    for rv in rows:
        r = rest_assoc.loc[rest_assoc["variable"] == rv]
        if not r.empty:
            mat.loc[rv, "PC2"] = float(r.iloc[0]["beta_score_z"])
        a = pc_assoc.loc[(pc_assoc["score"] == "nh_pc1") & (pc_assoc["variable"] == rv)]
        if not a.empty:
            mat.loc[rv, "PC1"] = float(a.iloc[0]["beta_score_z"])
    im = axD.imshow(mat.values, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="auto")
    axD.set_yticks(range(len(rows))); axD.set_yticklabels([row_map[r] for r in rows])
    axD.set_xticks([0, 1]); axD.set_xticklabels(["PC2", "PC1"])
    for i in range(len(rows)):
        for j in range(2):
            val = mat.iloc[i, j]
            if np.isfinite(val) and abs(val) >= 0.11:
                axD.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.4)
    fig.colorbar(im, ax=axD, fraction=0.046, pad=0.03)

    axE = fig.add_subplot(gs[2, 0]); add_panel_label(axE, "E"); axE.set_title("Temporal structure, not RA", pad=8)
    effect_df = get_obf_effect_table(tables["metric_test_results"])
    axE.barh(np.arange(len(effect_df)), effect_df["eta_squared"], color=[color_for_family(x) for x in effect_df["family"]])
    style_axis(axE, grid_axis="x")
    axE.set_yticks(np.arange(len(effect_df))); axE.set_yticklabels(wrap_labels([clean_feature_name(x) for x in effect_df["metric"]], 16))
    axE.set_xlabel("η² across OBF cohorts")

    parentF = fig.add_subplot(gs[2, 1]); parentF.set_axis_off(); add_panel_label(parentF, "F"); parentF.set_title("Clinical axis + transfer", pad=8)
    subF = gs[2, 1].subgridspec(1, 2, wspace=0.42)
    axF1 = fig.add_subplot(subF[0, 0]); plot_obf_axis_distribution(axF1, tables["obf_axis_scores"], tables["obf_axis_sep"])
    axF2 = fig.add_subplot(subF[0, 1]); style_axis(axF2)
    counts = tables["phenotype_counts"].set_index("cohort").loc[["control", "adhd", "clinical", "depression", "schizophrenia"]]
    props = counts.div(counts.sum(axis=1), axis=0)
    stack_cols = ["globally_low", "intermediate_1", "intermediate_2"]
    stack_colors = ["#718096", "#A0AEC0", COLORS["rest_disorg"]]
    bottom = np.zeros(len(props))
    for c, col in zip(stack_colors, stack_cols):
        axF2.bar(range(len(props)), props[col], bottom=bottom, color=c)
        bottom += props[col].to_numpy()
    axF2.set_xticks(range(len(props))); axF2.set_xticklabels(["Ctrl", "ADHD", "Clin", "Dep", "SCZ"], rotation=25, ha="right")
    axF2.set_ylim(0, 1); axF2.set_ylabel("Proportion")
    stats_row = tables["phenotype_stats"].iloc[0]
    axF2.text(0.02, 0.98, f"χ²={stats_row['chi2']:.2f}\np={stats_row['p_value']:.4f}\nV={stats_row['cramers_v']:.3f}",
              transform=axF2.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    return fig


def make_figure2(curves, tables, assets):
    fig = plt.figure(figsize=(8.2, 9.8))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 2.15], hspace=0.28, wspace=0.14)
    fig.suptitle("Actigraphy axes dissociate across cortical morphometric domains", y=0.992, fontsize=11.5, fontweight="bold")

    ra_sub = tables["ra_subjects"]
    summary = tables["ra_summary"].iloc[0]
    act_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    clin_row = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_GrayVol'").iloc[0]
    diag_q = bh_adjust([
        float(summary["reg_p_ra"]),
        float(act_row["p_score"]),
        float(clin_row["p_score"]),
    ])
    diag_q = bh_adjust([
        float(summary["reg_p_ra"]),
        float(tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]["p_score"]),
        float(tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_GrayVol'").iloc[0]["p_score"]),
    ])

    axA = fig.add_subplot(gs[0, 0]); add_panel_label(axA, "A", x=-0.10, y=1.10); axA.set_title("RA → MeanCurv", pad=8)
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = ra_sub[ra_sub["dataset"] == ds_name]
        axA.scatter(sub["ra_z_within_dataset"], sub["curv_z_within_dataset"], s=18, color=c, alpha=0.78, edgecolors="none")
    fit_line(axA, ra_sub["ra_z_within_dataset"], ra_sub["curv_z_within_dataset"], COLORS["rest"])
    style_axis(axA)
    axA.set_xlabel("RA z")
    axA.set_ylabel("MeanCurv z")
    axA.text(0.03, 0.97, f"β={summary['reg_beta_ra_z']:+.3f}\np={summary['reg_p_ra']:.4f}\nn={int(summary['n'])}",
             transform=axA.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    hyp = tables["hypothesis_projected"]
    brain = tables["clinical_brain_merged"][["dataset", "subject", "global_ThickAvg"]].copy()
    act_df = hyp.merge(brain, on=["dataset", "subject"], how="inner")
    act_df["global_ThickAvg_z"] = act_df.groupby("dataset")["global_ThickAvg"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    act_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    axB = fig.add_subplot(gs[0, 1]); add_panel_label(axB, "B", x=-0.10, y=1.10); axB.set_title("Activation → ThickAvg", pad=8)
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = act_df[act_df["dataset"] == ds_name]
        axB.scatter(sub["activation_score"], sub["global_ThickAvg_z"], s=18, color=c, alpha=0.78, edgecolors="none")
    fit_line(axB, act_df["activation_score"], act_df["global_ThickAvg_z"], COLORS["activation"])
    style_axis(axB)
    axB.set_xlabel("Activation score")
    axB.set_ylabel("ThickAvg z")
    axB.text(0.03, 0.97, f"β={act_row['beta_score_z']:+.3f}\np={act_row['p_score']:.4f}",
             transform=axB.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    clin = tables["clinical_brain_merged"].dropna(subset=["obf_clinical_vs_control_axis", "global_GrayVol"]).copy()
    clin["global_GrayVol_z"] = clin.groupby("dataset")["global_GrayVol"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    clin_row = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_GrayVol'").iloc[0]
    axC = fig.add_subplot(gs[0, 2]); add_panel_label(axC, "C", x=-0.10, y=1.10); axC.set_title("Clinical axis → GrayVol", pad=8)
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = clin[clin["dataset"] == ds_name]
        axC.scatter(sub["obf_clinical_vs_control_axis"], sub["global_GrayVol_z"], s=18, color=c, alpha=0.78, edgecolors="none")
    fit_line(axC, clin["obf_clinical_vs_control_axis"], clin["global_GrayVol_z"], COLORS["clinical"])
    style_axis(axC)
    axC.set_xlabel("Clinical axis")
    axC.set_ylabel("GrayVol z")
    axC.text(0.03, 0.97, f"β={clin_row['beta_score']:+.3f}\np={clin_row['p_score']:.3f}\nq={clin_row['q_value_bh']:.3f}",
             transform=axC.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    plot_surface_quadriview(fig, gs[1, 0], assets, tables["ra_roi_sig"], "beta_ra_z", COLORS["rest"], "RA surface", "9/68 FDR | MeanCurv", "D", mode="positive")
    plot_surface_quadriview(fig, gs[1, 1], assets, tables["activation_roi_sig"], "beta_score_z", COLORS["activation"], "Activation surface", "2/68 FDR | ThickAvg", "E", mode="positive")
    plot_surface_quadriview(fig, gs[1, 2], assets, tables["clinical_roi_sig"], "beta_score", COLORS["clinical"], "Clinical surface", "3/68 FDR | GrayVol", "F", mode="negative")
    return fig


def make_figure3(curves, tables):
    fig = plt.figure(figsize=(7.6, 8.7))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.45, 1.5, 1.45], hspace=0.42, wspace=0.28)
    fig.suptitle("Raw temporal structure, robustness, and transdiagnostic specificity", y=0.992, fontsize=11.5, fontweight="bold")

    parentA = fig.add_subplot(gs[0, :]); parentA.set_axis_off()
    subA = gs[0, :].subgridspec(1, 3, wspace=0.15)
    mri_curves = pd.concat([curves["npj"], curves["ds006131"]], ignore_index=True)
    merge = mri_curves.merge(tables["ra_subjects"][["dataset", "subject", "ra_z_within_dataset"]], on=["dataset", "subject"], how="left")
    subject_ra = merge.groupby(["dataset", "subject"])["ra_z_within_dataset"].first().reset_index()
    q1, q2 = subject_ra["ra_z_within_dataset"].quantile([1/3, 2/3]).tolist()
    low_keys = set(map(tuple, subject_ra[subject_ra["ra_z_within_dataset"] <= q1][["dataset", "subject"]].to_records(index=False)))
    high_keys = set(map(tuple, subject_ra[subject_ra["ra_z_within_dataset"] >= q2][["dataset", "subject"]].to_records(index=False)))
    low_df = merge[[ (d, s) in low_keys for d, s in zip(merge["dataset"], merge["subject"]) ]]
    high_df = merge[[ (d, s) in high_keys for d, s in zip(merge["dataset"], merge["subject"]) ]]

    axA = fig.add_subplot(subA[0, 0]); add_panel_label(axA, "A", x=-0.12, y=1.10); axA.set_title("RA extremes", pad=8)
    plot_raw_24h_panel(axA, low_df, "#718096", None, n_lines=18)
    med_high = high_df.groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axA.plot(med_high.index, med_high.values, color=COLORS["rest"], lw=2.0)
    axA.text(0.97, 0.96, "High median", transform=axA.transAxes, ha="right", va="top", fontsize=FIG_FONT["annot"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    act_merge = mri_curves.merge(tables["hypothesis_projected"][["dataset", "subject", "activation_score"]], on=["dataset", "subject"], how="left")
    act_sub = act_merge.groupby(["dataset", "subject"])["activation_score"].first().reset_index()
    aq1, aq2 = act_sub["activation_score"].quantile([1/3, 2/3]).tolist()
    lowk = set(map(tuple, act_sub[act_sub["activation_score"] <= aq1][["dataset", "subject"]].to_records(index=False)))
    highk = set(map(tuple, act_sub[act_sub["activation_score"] >= aq2][["dataset", "subject"]].to_records(index=False)))
    axB = fig.add_subplot(subA[0, 1]); add_panel_label(axB, "B", x=-0.12, y=1.10); axB.set_title("Activation extremes", pad=8)
    low_df = act_merge[[ (d, s) in lowk for d, s in zip(act_merge["dataset"], act_merge["subject"]) ]]
    high_df = act_merge[[ (d, s) in highk for d, s in zip(act_merge["dataset"], act_merge["subject"]) ]]
    plot_raw_24h_panel(axB, low_df, "#718096", None, n_lines=18)
    med_high = high_df.groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axB.plot(med_high.index, med_high.values, color=COLORS["activation"], lw=2.0)
    axB.text(0.97, 0.96, "High median", transform=axB.transAxes, ha="right", va="top", fontsize=FIG_FONT["annot"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    obf = curves["obf"].merge(tables["obf_axis_scores"][["subject", "obf_clinical_vs_control_axis"]], on="subject", how="left")
    csub = obf.groupby("subject")["obf_clinical_vs_control_axis"].first()
    cq1, cq2 = csub.quantile([1/3, 2/3]).tolist()
    axC = fig.add_subplot(subA[0, 2]); add_panel_label(axC, "C", x=-0.12, y=1.10); axC.set_title("Clinical extremes", pad=8)
    low_df = obf[obf["subject"].isin(csub[csub <= cq1].index)]
    high_df = obf[obf["subject"].isin(csub[csub >= cq2].index)]
    plot_raw_24h_panel(axC, low_df, "#718096", None, n_lines=18)
    med_high = high_df.groupby("time_bin_hours")["activity_value_z_within_subject"].median()
    axC.plot(med_high.index, med_high.values, color=COLORS["clinical"], lw=2.0)
    axC.text(0.97, 0.96, "High median", transform=axC.transAxes, ha="right", va="top", fontsize=FIG_FONT["annot"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))

    axD = fig.add_subplot(gs[1, 0]); add_panel_label(axD, "D"); axD.set_title("RA robustness", pad=8)
    fals = tables["ra_falsification"].copy()
    order = ["baseline", "robust_rlm", "+activation", "+morph", "npj_only", "ds_only"]
    disp = {"baseline": "Baseline", "robust_rlm": "Robust", "+activation": "+activation", "+morph": "+morph covariates", "npj_only": "NPJ", "ds_only": "ds006131"}
    vals = fals.set_index("model").loc[order]
    axD.axvline(0, color="#A0AEC0", lw=0.8)
    y = np.arange(len(order))
    axD.scatter(vals["beta_ra"], y, color=COLORS["rest"], s=38, zorder=3)
    for i, (_, row) in enumerate(vals.iterrows()):
        axD.text(row["beta_ra"] + 0.008, i, f"p={row['p_ra']:.3g}", va="center", fontsize=FIG_FONT["annot"])
    loo = tables["ra_loo"]
    axD.hlines(len(order), loo["beta"].min(), loo["beta"].max(), color=COLORS["rest"], lw=2.2)
    axD.scatter([loo["beta"].mean()], [len(order)], color=COLORS["rest"], s=38)
    style_axis(axD, grid_axis="x")
    axD.set_yticks(list(y) + [len(order)]); axD.set_yticklabels([disp[o] for o in order] + ["Leave-one-out"])
    axD.set_xlabel("β"); axD.invert_yaxis()

    axE = fig.add_subplot(gs[1, 1]); add_panel_label(axE, "E"); axE.set_title("Clinical separation ≠ RA", pad=8)
    broad_row = tables["obf_axis_sep"].query("axis == 'obf_clinical_vs_control_axis'").iloc[0]
    ra_null = pd.read_csv(ROOT / "cross_dataset_results" / "falsification_obf_rest_axis_vs_ra_group_separation.csv")
    rows = [
        ("Broad clinical axis", broad_row["eta_squared"], COLORS["clinical"]),
        ("Daily total CV", tables["metric_test_results"].set_index("metric").loc["daily_total_cv", "eta_squared"], COLORS["clinical"]),
        ("Daily mean CV", tables["metric_test_results"].set_index("metric").loc["daily_mean_cv", "eta_squared"], COLORS["clinical"]),
        ("Active-value consistency", tables["metric_test_results"].set_index("metric").loc["active_value_consistency", "eta_squared"], COLORS["clinical"]),
        ("Transition rate", tables["metric_test_results"].set_index("metric").loc["transition_rate", "eta_squared"], COLORS["clinical"]),
        ("RA", ra_null.set_index("metric").loc["relative_amplitude", "eta2"], COLORS["rest"]),
        ("Projected nh_pc2", ra_null.set_index("metric").loc["nh_pc2", "eta2"], COLORS["rest_disorg"]),
    ]
    rows = sorted(rows, key=lambda x: x[1])
    axE.barh(np.arange(len(rows)), [r[1] for r in rows], color=[r[2] for r in rows])
    style_axis(axE, grid_axis="x")
    axE.set_yticks(np.arange(len(rows))); axE.set_yticklabels(wrap_labels([r[0] for r in rows], 18))
    axE.set_xlabel("η²")

    axF = fig.add_subplot(gs[2, 0]); add_panel_label(axF, "F"); axF.set_title("Broad vs split diagnoses", pad=8)
    broad = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis'")
    split = tables["depadhd_joint_global"]
    rowsF = [
        ("Broad clinical vs control", float(broad.loc[broad["brain_metric"] == "global_GrayVol", "beta_score"].iloc[0]), float(broad.loc[broad["brain_metric"] == "global_GrayVol", "p_score"].iloc[0]), COLORS["clinical"]),
        ("Depression vs control", float(split.loc[(split["score"] == "obf_depression_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "beta_score"].iloc[0]), float(split.loc[(split["score"] == "obf_depression_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "p_score"].iloc[0]), "#68D391"),
        ("ADHD vs control", float(split.loc[(split["score"] == "obf_adhd_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "beta_score"].iloc[0]), float(split.loc[(split["score"] == "obf_adhd_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "p_score"].iloc[0]), "#9AE6B4"),
    ]
    y = np.arange(len(rowsF))
    axF.axvline(0, color="#A0AEC0", lw=0.8)
    axF.scatter([r[1] for r in rowsF], y, s=48, color=[r[3] for r in rowsF])
    for i, r in enumerate(rowsF):
        axF.text(r[1] + 0.01, i, f"p={r[2]:.3g}", va="center", fontsize=FIG_FONT["annot"])
    style_axis(axF, grid_axis="x")
    axF.set_yticks(y); axF.set_yticklabels(wrap_labels([r[0] for r in rowsF], 18)); axF.set_xlabel("Global GrayVol β"); axF.invert_yaxis()

    axG = fig.add_subplot(gs[2, 1]); add_panel_label(axG, "G"); axG.set_title("Outcome selectivity", pad=8)
    simple_selectivity_matrix(axG, tables, compact=True)
    return fig


# Final layout overrides: more whitespace and explicit legends for color-coded panels.
def make_figure1(curves, tables):
    fig = plt.figure(figsize=(14.5, 9.0))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[2.35, 1.75, 1.95], hspace=0.82, wspace=0.28)
    fig.suptitle("Raw actigraphy reveals structured population and clinical axes", y=0.978, fontsize=FIG_FONT["suptitle"], fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.09)

    parentA = fig.add_subplot(gs[0, 0]); parentA.set_axis_off(); add_panel_label(parentA, "A"); parentA.set_title("MRI raw profiles", loc="left", pad=10)
    subA = gs[0, 0].subgridspec(1, 2, wspace=0.34)
    axA1 = fig.add_subplot(subA[0, 0]); plot_raw_24h_panel(axA1, curves["npj"], COLORS["npj"], None, subtitle="NPJ | n=50")
    axA2 = fig.add_subplot(subA[0, 1]); plot_raw_24h_panel(axA2, curves["ds006131"], COLORS["ds"], None, subtitle="ds006131 | n=40")
    apply_profile_ylim(axA1, curves["npj"])
    apply_profile_ylim(axA2, curves["ds006131"])
    add_legend(axA1, [proxy_line(COLORS["trace"], "Individual subjects", lw=1.0, alpha=0.45), proxy_line(COLORS["npj"], "NPJ median")], loc="upper right")
    add_legend(axA2, [proxy_line(COLORS["trace"], "Individual subjects", lw=1.0, alpha=0.45), proxy_line(COLORS["ds"], "ds006131 median")], loc="upper right")

    parentB = fig.add_subplot(gs[0, 1]); parentB.set_axis_off(); add_panel_label(parentB, "B"); parentB.set_title("OBF cohort mean profiles", loc="left", pad=10)
    axB = fig.add_subplot(gs[0, 1])
    cohort_colors = {
        "control": "#4A5568",
        "adhd": COLORS["activation"],
        "clinical": COLORS["clinical"],
        "depression": COLORS["rest_disorg"],
        "schizophrenia": COLORS["rest"],
    }
    plot_group_mean_profiles(axB, curves["obf"], "group_or_phenotype",
                             ["control", "adhd", "clinical", "depression", "schizophrenia"],
                             cohort_colors,
                             value_col="activity_value_raw",
                             ylabel="Activity (raw)",
                             legend_loc="lower right")

    parentC = fig.add_subplot(gs[1, 0]); parentC.set_axis_off(); add_panel_label(parentC, "C")
    subC = gs[1, 0].subgridspec(1, 2, wspace=0.62)
    axC1 = fig.add_subplot(subC[0, 0]); axC2 = fig.add_subplot(subC[0, 1])
    loadings = tables["nhanes_loadings"]
    pc1_feats = ["m10_mean", "active_hour_value", "daytime_mean", "active_quiet_amplitude"]
    pc2_feats = ["relative_amplitude", "quietest_hour_value", "l5_mean", "hourly_entropy", "nighttime_mean"]
    d1 = loadings.set_index("feature").loc[pc1_feats]["pc1_loading"].sort_values()
    d2 = loadings.set_index("feature").loc[pc2_feats]["pc2_loading"].sort_values()
    axC1.barh(range(len(d1)), d1.values, color=COLORS["activation"]); axC1.axvline(0, color="#A0AEC0", lw=0.8); style_axis(axC1)
    axC1.set_title("PC1", fontsize=9.0); axC1.set_yticks(range(len(d1))); axC1.set_yticklabels(wrap_labels([clean_feature_name(x) for x in d1.index], 14))
    axC2.barh(range(len(d2)), d2.values, color=COLORS["rest_disorg"]); axC2.axvline(0, color="#A0AEC0", lw=0.8); style_axis(axC2)
    axC2.set_title("PC2", fontsize=9.0); axC2.set_yticks(range(len(d2))); axC2.set_yticklabels(wrap_labels([clean_feature_name(x) for x in d2.index], 14))
    axC1.tick_params(axis="x", pad=6)
    axC2.tick_params(axis="x", pad=6)
    add_legend(axC1, [proxy_line(COLORS["activation"], "Daytime activation loadings")], loc="lower right")
    add_legend(axC2, [proxy_line(COLORS["rest_disorg"], "Rest-disorganization loadings")], loc="lower right")

    axD = fig.add_subplot(gs[1, 1]); add_panel_label(axD, "D"); axD.set_title("NHANES correlates", loc="left", pad=10)
    rest_assoc = tables["nhanes_rest_assoc"].copy()
    pc_assoc = tables["nhanes_pc_health"].copy()
    row_map = {"BMXWAIST": "Waist", "BMXBMI": "BMI", "obesity": "Obesity", "sleep_hours": "Sleep hours", "diabetes_yes": "Diabetes", "phq9_total": "PHQ-9", "depression_positive": "Depression+"}
    rows = list(row_map.keys())
    mat = pd.DataFrame(index=rows, columns=["PC2", "PC1"], dtype=float)
    for rv in rows:
        r = rest_assoc.loc[rest_assoc["variable"] == rv]
        if not r.empty:
            mat.loc[rv, "PC2"] = float(r.iloc[0]["beta_score_z"])
        a = pc_assoc.loc[(pc_assoc["score"] == "nh_pc1") & (pc_assoc["variable"] == rv)]
        if not a.empty:
            mat.loc[rv, "PC1"] = float(a.iloc[0]["beta_score_z"])
    im = axD.imshow(mat.values, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="auto")
    axD.set_yticks(range(len(rows))); axD.set_yticklabels([row_map[r] for r in rows])
    axD.set_xticks([0, 1]); axD.set_xticklabels(["PC2", "PC1"])
    for i in range(len(rows)):
        for j in range(2):
            val = mat.iloc[i, j]
            if np.isfinite(val) and abs(val) >= 0.11:
                axD.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.4)
    fig.colorbar(im, ax=axD, fraction=0.042, pad=0.07)

    axE = fig.add_subplot(gs[2, 0]); add_panel_label(axE, "E"); axE.set_title("OBF feature ranking", loc="left", pad=10)
    effect_df = get_obf_effect_table(tables["metric_test_results"])
    axE.barh(np.arange(len(effect_df)), effect_df["eta_squared"], color=[color_for_family(x) for x in effect_df["family"]])
    style_axis(axE, grid_axis="x")
    axE.set_yticks(np.arange(len(effect_df))); axE.set_yticklabels(wrap_labels([clean_feature_name(x) for x in effect_df["metric"]], 16))
    axE.set_xlabel("Eta-squared across OBF cohorts")
    add_legend(axE, [proxy_line(COLORS["clinical"], "Clinical temporal structure"), proxy_line(COLORS["activation"], "Daytime activation"), proxy_line(COLORS["rest"], "Rest organization"), proxy_line(COLORS["null"], "Other")], loc="lower right")

    parentF = fig.add_subplot(gs[2, 1]); parentF.set_axis_off(); add_panel_label(parentF, "F"); parentF.set_title("Clinical axis + transfer", loc="left", pad=10)
    subF = gs[2, 1].subgridspec(1, 2, wspace=0.78)
    axF1 = fig.add_subplot(subF[0, 0]); plot_obf_axis_distribution(axF1, tables["obf_axis_scores"], tables["obf_axis_sep"])
    axF2 = fig.add_subplot(subF[0, 1]); style_axis(axF2)
    counts = tables["phenotype_counts"].set_index("cohort").loc[["control", "adhd", "clinical", "depression", "schizophrenia"]]
    props = counts.div(counts.sum(axis=1), axis=0)
    stack_cols = ["globally_low", "intermediate_1", "intermediate_2"]
    stack_colors = ["#718096", "#A0AEC0", COLORS["rest_disorg"]]
    bottom = np.zeros(len(props))
    for c, col in zip(stack_colors, stack_cols):
        axF2.bar(range(len(props)), props[col], bottom=bottom, color=c)
        bottom += props[col].to_numpy()
    axF2.set_xticks(range(len(props))); axF2.set_xticklabels(["Ctrl", "ADHD", "Clin", "Dep", "SCZ"], rotation=25, ha="right")
    axF2.set_ylim(0, 1); axF2.set_ylabel("Proportion")
    stats_row = tables["phenotype_stats"].iloc[0]
    axF2.text(0.02, 0.98, f"Chi2={stats_row['chi2']:.2f}\np={stats_row['p_value']:.4f}\nV={stats_row['cramers_v']:.3f}", transform=axF2.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"], bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))
    add_legend(axF2, [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none", label=lab.replace("_", " ")) for c, lab in zip(stack_colors, stack_cols)], loc="upper center", bbox_to_anchor=(0.5, -0.22))
    return fig


def make_figure2(curves, tables, assets):
    fig = plt.figure(figsize=(14.5, 8.5))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 2.25, 2.05], hspace=0.56, wspace=0.40)
    fig.suptitle("Actigraphy axes dissociate across cortical morphometric domains", y=0.978, fontsize=FIG_FONT["suptitle"], fontweight="bold")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.91, bottom=0.06)

    ra_sub = tables["ra_subjects"]
    summary = tables["ra_summary"].iloc[0]
    act_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    clin_row = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_GrayVol'").iloc[0]
    diag_q = bh_adjust([
        float(summary["reg_p_ra"]),
        float(act_row["p_score"]),
        float(clin_row["p_score"]),
    ])

    axA = fig.add_subplot(gs[0, 0]); add_panel_label(axA, "A", x=-0.10, y=1.08); axA.set_title("RA to MeanCurv", loc="left", pad=10)
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = ra_sub[ra_sub["dataset"] == ds_name]
        axA.scatter(sub["ra_z_within_dataset"], sub["curv_z_within_dataset"], s=18, color=c, alpha=0.78, edgecolors="none")
    fit_line(axA, ra_sub["ra_z_within_dataset"], ra_sub["curv_z_within_dataset"], COLORS["rest"])
    style_axis(axA)
    axA.set_xlabel("RA z")
    axA.set_ylabel("MeanCurv z")
    add_legend(axA, [proxy_marker(COLORS["npj"], "NPJ"), proxy_marker(COLORS["ds"], "ds006131"), proxy_line(COLORS["rest"], "Pooled fit")], loc="lower right")
    axA.text(
        0.03, 0.97,
        format_stat_box([
            f"r = {summary['pearson_r']:+.3f}",
            f"β = {summary['reg_beta_ra_z']:+.3f}",
            f"p = {summary['reg_p_ra']:.4f}",
            f"q = {diag_q[0]:.4f}",
            f"n = {int(summary['n'])}",
        ]),
        transform=axA.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2)
    )

    hyp = tables["hypothesis_projected"]
    brain = tables["clinical_brain_merged"][["dataset", "subject", "global_ThickAvg"]].copy()
    act_df = hyp.merge(brain, on=["dataset", "subject"], how="inner")
    act_df["global_ThickAvg_z"] = act_df.groupby("dataset")["global_ThickAvg"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    axB = fig.add_subplot(gs[0, 1]); add_panel_label(axB, "B", x=-0.10, y=1.08); axB.set_title("Activation to ThickAvg", loc="left", pad=10)
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = act_df[act_df["dataset"] == ds_name]
        axB.scatter(sub["activation_score"], sub["global_ThickAvg_z"], s=18, color=c, alpha=0.78, edgecolors="none")
    fit_line(axB, act_df["activation_score"], act_df["global_ThickAvg_z"], COLORS["activation"])
    style_axis(axB)
    axB.set_xlabel("Activation score")
    axB.set_ylabel("ThickAvg z")
    add_legend(axB, [proxy_marker(COLORS["npj"], "NPJ"), proxy_marker(COLORS["ds"], "ds006131"), proxy_line(COLORS["activation"], "Pooled fit")], loc="lower right")
    r_act = float(act_df["activation_score"].corr(act_df["global_ThickAvg_z"]))
    axB.text(
        0.03, 0.97,
        format_stat_box([
            f"r = {r_act:+.3f}",
            f"β = {act_row['beta_score_z']:+.3f}",
            f"p = {act_row['p_score']:.4f}",
            f"q = {diag_q[1]:.4f}",
            f"n = {int(act_row['n'])}",
        ]),
        transform=axB.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2)
    )

    clin = tables["clinical_brain_merged"].dropna(subset=["obf_clinical_vs_control_axis", "global_GrayVol"]).copy()
    clin["clinical_axis_z"] = clin.groupby("dataset")["obf_clinical_vs_control_axis"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    clin["global_GrayVol_z"] = clin.groupby("dataset")["global_GrayVol"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    axC = fig.add_subplot(gs[0, 2]); add_panel_label(axC, "C", x=-0.10, y=1.08); axC.set_title("Clinical axis to GrayVol", loc="left", pad=10)
    for ds_name, c in [("npj", COLORS["npj"]), ("ds006131", COLORS["ds"])]:
        sub = clin[clin["dataset"] == ds_name]
        axC.scatter(sub["clinical_axis_z"], sub["global_GrayVol_z"], s=18, color=c, alpha=0.78, edgecolors="none")
    fit_line(axC, clin["clinical_axis_z"], clin["global_GrayVol_z"], COLORS["clinical"])
    style_axis(axC)
    axC.set_xlabel("Clinical axis z")
    axC.set_ylabel("GrayVol z")
    add_legend(axC, [proxy_marker(COLORS["npj"], "NPJ"), proxy_marker(COLORS["ds"], "ds006131"), proxy_line(COLORS["clinical"], "Pooled fit")], loc="lower right")
    r_clin = float(clin["clinical_axis_z"].corr(clin["global_GrayVol_z"]))
    axC.text(
        0.03, 0.97,
        format_stat_box([
            f"r = {r_clin:+.3f}",
            f"β = {clin_row['beta_score']:+.3f}",
            f"p = {clin_row['p_score']:.4f}",
            f"q = {diag_q[2]:.4f}",
            f"n = {int(clin_row['n'])}",
        ]),
        transform=axC.transAxes, ha="left", va="top", fontsize=FIG_FONT["annot"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2)
    )

    plot_surface_quadriview(fig, gs[1, 0], assets, tables["ra_roi_full"], tables["ra_roi_sig"], "beta_ra_z", "Rest organization surface", "9/68 FDR | MeanCurv", "D")
    plot_surface_quadriview(fig, gs[1, 1], assets, tables["activation_roi_full"], tables["activation_roi_sig"], "beta_score_z", "Daytime activation surface", "2/68 FDR | ThickAvg", "E")
    plot_surface_quadriview(fig, gs[1, 2], assets, tables["clinical_roi_full"], tables["clinical_roi_sig"], "beta_score", "Clinical structure surface", "3/68 FDR | GrayVol", "F")

    plot_roi_scatter_grid(fig, gs[2, 0], tables["ra_roi_merged"], tables["ra_roi_full"], "roi", "beta_ra_z", "p_ra", "q_ra", "ra_z_within_dataset", "MeanCurv", COLORS["rest"], "G", "Top ROI scatters")
    plot_roi_scatter_grid(fig, gs[2, 1], tables["activation_roi_merged"], tables["activation_roi_full"], "roi", "beta_score_z", "p_score", "q_value_bh", "activation_score_z", "ThickAvg", COLORS["activation"], "H", "Top ROI scatters")
    plot_roi_scatter_grid(fig, gs[2, 2], tables["clinical_roi_merged"], tables["clinical_roi_full"], "roi", "beta_score", "p_score", "q_value_bh", "clinical_axis_z", "GrayVol", COLORS["clinical"], "I", "Top ROI scatters")
    return fig


def make_figure3(curves, tables):
    fig = plt.figure(figsize=(15.0, 9.0))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.5, 1.6, 1.6], hspace=0.82, wspace=0.62)
    fig.suptitle("Raw temporal structure, robustness, and transdiagnostic specificity", y=0.978, fontsize=FIG_FONT["suptitle"], fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.085)

    parentA = fig.add_subplot(gs[0, :]); parentA.set_axis_off()
    subA = gs[0, :].subgridspec(1, 3, wspace=0.46)
    axA = fig.add_subplot(subA[0, 0]); add_panel_label(axA, "A", x=-0.12, y=1.08); axA.set_title("OBF group directions", loc="left", pad=10)
    obf_means = tables["shared10_obf_group_means"].set_index("cohort")
    feat_order = ["relative_amplitude", "lag24_autocorr", "nighttime_mean", "daytime_mean", "active_hour_value", "day_night_ratio"]
    row_order = ["adhd", "clinical", "depression", "schizophrenia"]
    diff = obf_means.loc[row_order, feat_order].subtract(obf_means.loc["control", feat_order], axis=1)
    diff_z = diff / diff.abs().max(axis=0).replace(0, 1.0)
    imA = axA.imshow(diff_z.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axA.set_yticks(range(len(row_order))); axA.set_yticklabels(["ADHD", "Clinical", "Depression", "Schizophrenia"])
    axA.set_xticks(range(len(feat_order))); axA.set_xticklabels(["RA", "AC24", "Night", "Day", "ActiveHr", "D/N"], rotation=35, ha="right")
    axA.tick_params(axis="x", pad=6)
    for i in range(diff_z.shape[0]):
        for j in range(diff_z.shape[1]):
            axA.text(j, i, "+" if diff.iloc[i, j] > 0 else "−", ha="center", va="center", fontsize=7.5, color="#111827")
    style_axis(axA)
    cbA = fig.colorbar(imA, ax=axA, fraction=0.046, pad=0.05)
    cbA.ax.tick_params(labelsize=7.2)
    cbA.set_label("Control-relative\nscaled change", fontsize=8.0)

    axB = fig.add_subplot(subA[0, 1]); add_panel_label(axB, "B", x=-0.12, y=1.08); axB.set_title("NHANES phenotype directions", loc="left", pad=10)
    nh = tables["shared10_nhanes_centroids"].set_index("cluster_label")
    nh_rows = ["healthy_organized", "adverse_noisy_night", "compressed_low_output"]
    nh_disp = ["Healthy organized", "Adverse noisy-night", "Compressed low-output"]
    nh_mat = nh.loc[nh_rows, feat_order].copy()
    nh_z = (nh_mat - nh_mat.mean(axis=0)) / nh_mat.std(axis=0).replace(0, 1.0)
    imB = axB.imshow(nh_z.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    axB.set_yticks(range(len(nh_rows))); axB.set_yticklabels(nh_disp)
    axB.set_xticks(range(len(feat_order))); axB.set_xticklabels(["RA", "AC24", "Night", "Day", "ActiveHr", "D/N"], rotation=35, ha="right")
    axB.tick_params(axis="x", pad=6)
    style_axis(axB)
    cbB = fig.colorbar(imB, ax=axB, fraction=0.046, pad=0.05)
    cbB.ax.tick_params(labelsize=7.2)
    cbB.set_label("Phenotype z centroid", fontsize=8.0)

    axC = fig.add_subplot(subA[0, 2]); add_panel_label(axC, "C", x=-0.12, y=1.08); axC.set_title("Clinical to NHANES summary", loc="left", pad=10)
    draw_crosswalk_summary_panel(axC)

    axD = fig.add_subplot(gs[1, 0]); add_panel_label(axD, "D"); axD.set_title("RA robustness", loc="left", pad=10)
    fals = tables["ra_falsification"].copy()
    order = ["baseline", "robust_rlm", "+activation", "+morph", "npj_only", "ds_only"]
    disp = {"baseline": "Baseline", "robust_rlm": "Robust", "+activation": "+activation", "+morph": "+morph covariates", "npj_only": "NPJ", "ds_only": "ds006131"}
    vals = fals.set_index("model").loc[order]
    axD.axvline(0, color="#A0AEC0", lw=0.8)
    y = np.arange(len(order))
    axD.scatter(vals["beta_ra"], y, color=COLORS["rest"], s=38, zorder=3)
    for i, (_, row) in enumerate(vals.iterrows()):
        axD.text(row["beta_ra"] + 0.008, i, f"p={row['p_ra']:.3g}", va="center", fontsize=FIG_FONT["annot"])
    loo = tables["ra_loo"]
    axD.hlines(len(order), loo["beta"].min(), loo["beta"].max(), color=COLORS["rest"], lw=2.2)
    axD.scatter([loo["beta"].mean()], [len(order)], color=COLORS["rest"], s=38)
    style_axis(axD, grid_axis="x")
    axD.set_yticks(list(y) + [len(order)]); axD.set_yticklabels([disp[o] for o in order] + ["Leave-one-out"])
    axD.set_xlabel("Beta"); axD.invert_yaxis()

    axE = fig.add_subplot(gs[1, 1]); add_panel_label(axE, "E"); axE.set_title("Clinical separation != RA", loc="left", pad=10)
    broad_row = tables["obf_axis_sep"].query("axis == 'obf_clinical_vs_control_axis'").iloc[0]
    ra_null = pd.read_csv(ROOT / "cross_dataset_results" / "falsification_obf_rest_axis_vs_ra_group_separation.csv")
    rows = [
        ("Broad clinical axis", broad_row["eta_squared"], COLORS["clinical"]),
        ("Daily total CV", tables["metric_test_results"].set_index("metric").loc["daily_total_cv", "eta_squared"], COLORS["clinical"]),
        ("Daily mean CV", tables["metric_test_results"].set_index("metric").loc["daily_mean_cv", "eta_squared"], COLORS["clinical"]),
        ("Active-value consistency", tables["metric_test_results"].set_index("metric").loc["active_value_consistency", "eta_squared"], COLORS["clinical"]),
        ("Transition rate", tables["metric_test_results"].set_index("metric").loc["transition_rate", "eta_squared"], COLORS["clinical"]),
        ("RA", ra_null.set_index("metric").loc["relative_amplitude", "eta2"], COLORS["rest"]),
        ("Projected nh_pc2", ra_null.set_index("metric").loc["nh_pc2", "eta2"], COLORS["rest_disorg"]),
    ]
    rows = sorted(rows, key=lambda x: x[1])
    axE.barh(np.arange(len(rows)), [r[1] for r in rows], color=[r[2] for r in rows])
    style_axis(axE, grid_axis="x")
    axE.set_yticks(np.arange(len(rows))); axE.set_yticklabels(wrap_labels([r[0] for r in rows], 18))
    axE.set_xlabel("Eta-squared")

    axF = fig.add_subplot(gs[2, 0]); add_panel_label(axF, "F"); axF.set_title("Broad vs split diagnoses", loc="left", pad=10)
    broad = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis'")
    split = tables["depadhd_joint_global"]
    rowsF = [
        ("Broad clinical vs control", float(broad.loc[broad["brain_metric"] == "global_GrayVol", "beta_score"].iloc[0]), float(broad.loc[broad["brain_metric"] == "global_GrayVol", "p_score"].iloc[0]), COLORS["clinical"]),
        ("Depression vs control", float(split.loc[(split["score"] == "obf_depression_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "beta_score"].iloc[0]), float(split.loc[(split["score"] == "obf_depression_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "p_score"].iloc[0]), "#68D391"),
        ("ADHD vs control", float(split.loc[(split["score"] == "obf_adhd_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "beta_score"].iloc[0]), float(split.loc[(split["score"] == "obf_adhd_vs_control_axis") & (split["brain_metric"] == "global_GrayVol"), "p_score"].iloc[0]), "#9AE6B4"),
    ]
    y = np.arange(len(rowsF))
    axF.axvline(0, color="#A0AEC0", lw=0.8)
    axF.scatter([r[1] for r in rowsF], y, s=48, color=[r[3] for r in rowsF])
    for i, r in enumerate(rowsF):
        axF.text(r[1] + 0.01, i, f"p={r[2]:.3g}", va="center", fontsize=FIG_FONT["annot"])
    style_axis(axF, grid_axis="x")
    axF.set_yticks(y); axF.set_yticklabels(wrap_labels([r[0] for r in rowsF], 18)); axF.set_xlabel("Global GrayVol beta"); axF.invert_yaxis()

    axG = fig.add_subplot(gs[2, 1]); add_panel_label(axG, "G"); axG.set_title("Outcome selectivity", loc="left", pad=10)
    simple_selectivity_matrix(axG, tables, compact=True)
    return fig


def collect_tables() -> dict[str, pd.DataFrame]:
    ra_roi_merged = pd.read_csv(ROOT / "cross_dataset_results" / "pooled_ra_vs_roi_meancurv_68_merged.csv")
    if "ra_z_within_dataset" not in ra_roi_merged.columns:
        ra_roi_merged["ra_z_within_dataset"] = ra_roi_merged.groupby("dataset")["relative_amplitude"].transform(lambda s: stats.zscore(s, nan_policy="omit"))

    activation_roi_merged = pd.read_csv(ROOT / "cross_dataset_results" / "pooled_core_features_vs_roi_pial68_merged.csv")
    hyp_brain = pd.read_csv(ROOT / "cross_dataset_results" / "hypothesis_projected_scores_npj_ds_brain_merged.csv")
    activation_roi_merged = activation_roi_merged.merge(
        hyp_brain[["dataset", "subject", "activation_score"]],
        on=["dataset", "subject"],
        how="left",
    )
    activation_roi_merged["activation_score_z"] = activation_roi_merged.groupby("dataset")["activation_score"].transform(lambda s: stats.zscore(s, nan_policy="omit"))

    clinical_roi_merged = pd.read_csv(ROOT / "cross_dataset_results" / "pooled_core_features_vs_roi_pial68_merged.csv")
    clinical_brain = pd.read_csv(ROOT / "cross_dataset_results" / "obf_clinical_axis_projected_npj_ds_brain_merged.csv")
    clinical_roi_merged = clinical_roi_merged.merge(
        clinical_brain[["dataset", "subject", "obf_clinical_vs_control_axis"]],
        on=["dataset", "subject"],
        how="left",
    )
    clinical_roi_merged["clinical_axis_z"] = clinical_roi_merged.groupby("dataset")["obf_clinical_vs_control_axis"].transform(lambda s: stats.zscore(s, nan_policy="omit"))

    tables = {
        "ra_subjects": pd.read_csv(ROOT / "cross_dataset_results" / "combined_zscore_ra_curv_subject_table.csv"),
        "ra_summary": pd.read_csv(ROOT / "cross_dataset_results" / "combined_zscore_ra_curv_summary.csv"),
        "ra_roi_full": pd.read_csv(ROOT / "cross_dataset_results" / "pooled_ra_vs_roi_meancurv_68_results.csv"),
        "ra_roi_sig": pd.read_csv(ROOT / "cross_dataset_results" / "pooled_ra_vs_roi_meancurv_68_fdr_sig.csv"),
        "ra_roi_merged": ra_roi_merged,
        "hypothesis_global": pd.read_csv(ROOT / "cross_dataset_results" / "hypothesis_scores_vs_global_brain.csv"),
        "activation_roi_full": pd.read_csv(ROOT / "cross_dataset_results" / "refined_hypothesis_roi_followup_results.csv").query("score == 'activation_score'"),
        "activation_roi_sig": pd.read_csv(ROOT / "cross_dataset_results" / "refined_hypothesis_roi_followup_results.csv").query("score == 'activation_score' and q_value_bh < 0.05"),
        "activation_roi_merged": activation_roi_merged,
        "nhanes_loadings": pd.read_csv(ROOT / "cross_dataset_results" / "hypothesis_nhanes_pca_loadings.csv"),
        "nhanes_rest_assoc": pd.read_csv(ROOT / "cross_dataset_results" / "rest_axis_nhanes_external_associations.csv"),
        "nhanes_pc_health": pd.read_csv(ROOT / "cross_dataset_results" / "hypothesis_nhanes_pc_health_associations.csv"),
        "metric_test_results": pd.read_csv(ROOT / "obf_metric_analysis" / "metric_test_results.csv"),
        "obf_axis_scores": pd.read_csv(ROOT / "cross_dataset_results" / "obf_clinical_axis_subject_scores.csv"),
        "obf_axis_sep": pd.read_csv(ROOT / "cross_dataset_results" / "obf_clinical_axis_obf_group_separation.csv"),
        "phenotype_counts": pd.read_csv(ROOT / "cross_dataset_results" / "nhanes_obf_obf_cohort_by_phenotype_counts.csv"),
        "phenotype_stats": pd.read_csv(ROOT / "cross_dataset_results" / "nhanes_obf_obf_cohort_by_phenotype_stats.csv"),
        "shared10_obf_group_means": pd.read_csv(ROOT / "cross_dataset_results" / "shared10_obf_group_means.csv"),
        "shared10_nhanes_centroids": pd.read_csv(ROOT / "cross_dataset_results" / "shared10_nhanes_cluster_centroids.csv"),
        "shared10_crosswalk": pd.read_csv(ROOT / "cross_dataset_results" / "shared10_obf_nhanes_feature_crosswalk.csv"),
        "clinical_brain_merged": pd.read_csv(ROOT / "cross_dataset_results" / "obf_clinical_axis_projected_npj_ds_brain_merged.csv"),
        "clinical_joint_global": pd.read_csv(ROOT / "cross_dataset_results" / "obf_clinical_axis_joint_global_models.csv"),
        "clinical_roi_full": pd.read_csv(ROOT / "cross_dataset_results" / "obf_clinical_axis_roi_grayvol_joint_pooled_results.csv"),
        "clinical_roi_sig": pd.read_csv(ROOT / "cross_dataset_results" / "obf_clinical_axis_roi_grayvol_joint_pooled_fdr_sig.csv"),
        "clinical_roi_merged": clinical_roi_merged,
        "depadhd_joint_global": pd.read_csv(ROOT / "cross_dataset_results" / "obf_dep_adhd_axes_joint_global_models.csv"),
        "depadhd_global": pd.read_csv(ROOT / "cross_dataset_results" / "obf_dep_adhd_axes_global_brain_results.csv"),
        "hypothesis_projected": pd.read_csv(ROOT / "cross_dataset_results" / "hypothesis_projected_scores_npj_ds.csv"),
        "ra_falsification": pd.read_csv(ROOT / "cross_dataset_results" / "falsification_ra_curv_models.csv"),
        "ra_loo": pd.read_csv(ROOT / "cross_dataset_results" / "falsification_leave_one_out_ra_curv.csv"),
        "ra_specificity": pd.read_csv(ROOT / "cross_dataset_results" / "falsification_ra_specificity_global_metrics.csv"),
    }
    return tables


def record_core_values(tables):
    summary = tables["ra_summary"].iloc[0]
    log_value("figure2", "B", "RA_to_MeanCurv_beta", summary["reg_beta_ra_z"], "combined_zscore_ra_curv_summary.csv", "reg_beta_ra_z")
    log_value("figure2", "B", "RA_to_MeanCurv_p", summary["reg_p_ra"], "combined_zscore_ra_curv_summary.csv", "reg_p_ra")
    act_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    log_value("figure2", "C", "activation_to_ThickAvg_beta", act_row["beta_score_z"], "hypothesis_scores_vs_global_brain.csv", "beta_score_z")
    log_value("figure2", "C", "activation_to_ThickAvg_p", act_row["p_score"], "hypothesis_scores_vs_global_brain.csv", "p_score")
    clin_row = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_GrayVol'").iloc[0]
    log_value("figure2", "D", "clinical_to_GrayVol_beta", clin_row["beta_score"], "obf_clinical_axis_joint_global_models.csv", "beta_score")
    log_value("figure2", "D", "clinical_to_GrayVol_p", clin_row["p_score"], "obf_clinical_axis_joint_global_models.csv", "p_score")
    log_value("figure2", "D", "clinical_to_GrayVol_q", clin_row["q_value_bh"], "obf_clinical_axis_joint_global_models.csv", "q_value_bh")
    statrow = tables["phenotype_stats"].iloc[0]
    for key in ["chi2", "p_value", "cramers_v"]:
        log_value("figure1", "H", key, statrow[key], "nhanes_obf_obf_cohort_by_phenotype_stats.csv", key)


def main():
    ensure_dir(OUTDIR)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    log("Starting 3-axis v2 figure build")
    curves = compute_subject_24h_profiles()
    tables = collect_tables()
    record_core_values(tables)
    assets = load_fsaverage_surface_assets()
    log(f"Surface source: {SURFACE_SOURCE}")
    fig1 = make_figure1(curves, tables)
    assert_no_text_overlap(fig1, "figure1")
    f1_png, f1_pdf = save_figure(fig1, "figure1_raw_latent_space")
    plt.close(fig1)

    fig2 = make_figure2(curves, tables, assets)
    assert_no_text_overlap(fig2, "figure2")
    f2_png, f2_pdf = save_figure(fig2, "figure2_brain_killshot_surfaces")
    plt.close(fig2)

    fig3 = make_figure3(curves, tables)
    assert_no_text_overlap(fig3, "figure3")
    f3_png, f3_pdf = save_figure(fig3, "figure3_consolidation_raw_robustness")
    plt.close(fig3)

    values_path = OUTDIR / "figure_values_used.csv"
    pd.DataFrame(VALUE_LOGS).to_csv(values_path, index=False)

    log("")
    log("Raw curve dataset availability:")
    for k, v in RAW_CURVE_STATUS.items():
        log(f"  - {k}: {v}")
    log(f"Brain surfaces used local assets: {SURFACE_SOURCE}")
    if FALLBACK_PANELS:
        log("Fallback panels:")
        for p in FALLBACK_PANELS:
            log(f"  - {p}")
    else:
        log("Fallback panels: none")
    if OVERLAP_WARNINGS:
        log("Text-overlap warnings remain:")
        for w in OVERLAP_WARNINGS:
            log(f"  - {w}")
    else:
        log("No unresolved text-overlap warnings remain")

    log("")
    log("Outputs:")
    for p in [f1_png, f1_pdf, f2_png, f2_pdf, f3_png, f3_pdf, values_path]:
        log(str(p.resolve()))

    (OUTDIR / "figure_generation_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
