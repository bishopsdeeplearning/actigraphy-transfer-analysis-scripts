from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import json
import math
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
RESULTS = BASE / "cross_dataset_results"
OUT_NOTES = BASE / "figure_notes_and_data_sources.md"

NHANES = BASE / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
IS_LAG24 = RESULTS / "shared10_nhanes_is_lag24.csv"
NH_PHENO = RESULTS / "nhanes_obf_nhanes_subject_phenotypes.csv"
NH_PHENO_ROWPROPS = RESULTS / "nhanes_obf_obf_cohort_by_phenotype_rowprops.csv"
NH_PHENO_STATS = RESULTS / "nhanes_obf_obf_cohort_by_phenotype_stats.csv"
OBF = BASE / "obf_metric_analysis" / "subject_metrics.csv"
MRI_SHARED = RESULTS / "shared_mri_acc_metrics_subject_table.csv"
ROI_MERGED = RESULTS / "obf_clinical_axis_roi_grayvol_merged.csv"
MASTER_MD = BASE / "master_results_nhanes_3pc_followups_2026-05-05.md"
PASTED_MD = BASE / "Pasted markdown.md"
OBF_GROUP_PROFILES = RESULTS / "obf_group_15min_profiles.csv"
NPJ_CURVES = BASE / "npj_dataset" / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv"
DS_MANIFEST = BASE / "ds006131_parquet" / "ds006131_page_parquet_manifest.csv"
DS_PARQUET_DIR = BASE / "ds006131_parquet"
NHANES_HOURLY_DIR = BASE / "nhanes_pax_summary"
NHANES_HOURLY_FILES = [
    NHANES_HOURLY_DIR / "PAXHR_G.xpt",
    NHANES_HOURLY_DIR / "PAXHR_H.xpt",
]
NHANES_PAX_EXTRACTED = BASE / "nhanes_pax_extracted"
NHANES_PAXDAY_FILES = [
    NHANES_PAX_EXTRACTED / "PAXDAY_G.parquet",
    NHANES_PAX_EXTRACTED / "PAXDAY_H.parquet",
]
NHANES_PAXHR_FILES = [
    NHANES_PAX_EXTRACTED / "PAXHR_G.parquet",
    NHANES_PAX_EXTRACTED / "PAXHR_H.parquet",
]
NHANES_PROFILE_CACHE = RESULTS / "figure1_nhanes_subject_hourly_profiles.csv"
NHANES_RAW_GRAND_CACHE = RESULTS / "figure1_nhanes_grand_hourly_profiles.csv"
DS006131_PROFILE_CACHE = RESULTS / "figure1_ds006131_subject_15min_profiles.csv"


FEATURES10 = [
    "relative_amplitude",
    "interdaily_stability",
    "lag24_autocorr",
    "l5_mean",
    "nighttime_mean",
    "daytime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
    "quietest_hour_value",
]

FEATURE_GROUPS = {
    "Rest / night structure": ["l5_mean", "nighttime_mean", "quietest_hour_value"],
    "Daytime activation": ["daytime_mean", "active_hour_value"],
    "Regularity / rhythm": ["interdaily_stability", "lag24_autocorr"],
    "Contrast / complexity": ["relative_amplitude", "hourly_entropy", "day_night_ratio"],
}

FEATURE_LABELS = {
    "relative_amplitude": "RA",
    "interdaily_stability": "IS",
    "lag24_autocorr": "24 h autocorr",
    "l5_mean": "L5 mean",
    "nighttime_mean": "Nighttime mean",
    "daytime_mean": "Daytime mean",
    "active_hour_value": "Active-hour value",
    "day_night_ratio": "Day/night ratio",
    "hourly_entropy": "Hourly entropy",
    "quietest_hour_value": "Quietest-hour value",
    "active_quiet_amplitude": "Active-quiet amp.",
    "m10_mean": "M10 mean",
    "daily_total_cv": "Daily total CV",
    "daily_mean_cv": "Daily mean CV",
    "transition_rate": "Transition rate",
    "longest_inactive_bout_hours": "Longest inactive bout",
    "active_value_consistency": "Active-value consistency",
    "median_activity": "Median activity",
}

PHENO_COLORS = {
    "intermediate_1": "#1b9e77",
    "intermediate_2": "#d95f02",
    "globally_low": "#7570b3",
}
PC_COLORS = {"PC1": "#1f77b4", "PC2": "#ff7f0e", "PC3": "#2ca02c"}
COHORT_COLORS = {
    "control": "#4c78a8",
    "adhd": "#f58518",
    "clinical": "#54a24b",
    "depression": "#e45756",
    "schizophrenia": "#b279a2",
}
OUTCOME_COLORS = {
    "MeanCurv": "#4c78a8",
    "ThickAvg": "#f58518",
    "GrayVol": "#54a24b",
    "gray_fraction": "#b279a2",
}

COHORT_ORDER = ["control", "adhd", "clinical", "depression", "schizophrenia"]
PHENO_ORDER = ["intermediate_1", "intermediate_2", "globally_low"]

TOP3GROUP_METRICS = [
    "daily_total_cv",
    "daily_mean_cv",
    "transition_rate",
    "interdaily_stability",
    "longest_inactive_bout_hours",
    "active_value_consistency",
    "median_activity",
    "mean_inactive_bout",
    "iqr_activity",
    "lag24_autocorr",
    "active_hour_consistency",
    "mean_activity",
    "active_hour_value",
    "daytime_mean",
    "active_quiet_amplitude",
    "m10_mean",
    "l5_mean",
]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
        }
    )


def style_ax(ax: plt.Axes, grid_y: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(length=3, width=0.8, color="#444444")
    if grid_y:
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
    )


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / sd


def bh_q(pvals: Iterable[float]) -> np.ndarray:
    return multipletests(np.asarray(list(pvals), dtype=float), method="fdr_bh")[1]


def p_fmt(p: float) -> str:
    if p < 1e-10:
        return "p < 1e-10"
    if p < 1e-3:
        return f"p = {p:.1e}"
    return f"p = {p:.4f}"


def q_fmt(q: float) -> str:
    if q < 1e-10:
        return "q < 1e-10"
    if q < 1e-3:
        return f"q = {q:.1e}"
    return f"q = {q:.4f}"


def read_summary_anchor() -> tuple[str, str]:
    if PASTED_MD.exists():
        return PASTED_MD.read_text(encoding="utf-8"), str(PASTED_MD)
    if MASTER_MD.exists():
        return MASTER_MD.read_text(encoding="utf-8"), str(MASTER_MD)
    return "", "summary markdown unavailable"


def circular_rolling_mean(values: np.ndarray, window: int, mode: str) -> tuple[float, int]:
    vals = np.asarray(values, dtype=float)
    doubled = np.concatenate([vals, vals])
    means = np.array([float(np.mean(doubled[start : start + window])) for start in range(len(vals))], dtype=float)
    if mode == "min":
        idx = int(np.argmin(means))
        return float(means[idx]), idx
    idx = int(np.argmax(means))
    return float(means[idx]), idx


def compute_day_night_ra_from_profile(profile: np.ndarray) -> dict[str, float]:
    arr = np.asarray(profile, dtype=float)
    if arr.ndim != 1 or len(arr) == 0 or not np.isfinite(arr).any():
        return {"daytime_mean": np.nan, "nighttime_mean": np.nan, "relative_amplitude": np.nan}
    n_bins = len(arr)
    bins_per_hour = n_bins / 24.0
    if not np.isfinite(bins_per_hour) or bins_per_hour <= 0:
        return {"daytime_mean": np.nan, "nighttime_mean": np.nan, "relative_amplitude": np.nan}

    hour_grid = np.arange(n_bins, dtype=float) / bins_per_hour
    day_mask = (hour_grid >= 8) & (hour_grid < 20)
    night_mask = (hour_grid >= 22) | (hour_grid < 6)
    daytime_mean = float(np.nanmean(arr[day_mask])) if day_mask.any() else np.nan
    nighttime_mean = float(np.nanmean(arr[night_mask])) if night_mask.any() else np.nan

    l5_bins = max(1, int(round(5 * bins_per_hour)))
    m10_bins = max(1, int(round(10 * bins_per_hour)))
    valid = np.isfinite(arr)
    if valid.sum() < max(l5_bins, m10_bins):
        ra = np.nan
    else:
        filled = pd.Series(arr).interpolate(limit_direction="both").to_numpy(dtype=float)
        l5_mean, _ = circular_rolling_mean(filled, l5_bins, "min")
        m10_mean, _ = circular_rolling_mean(filled, m10_bins, "max")
        denom = m10_mean + l5_mean
        ra = float((m10_mean - l5_mean) / denom) if np.isfinite(denom) and denom > 0 else np.nan

    return {"daytime_mean": daytime_mean, "nighttime_mean": nighttime_mean, "relative_amplitude": ra}


def profile_ylim_from_average(profile: np.ndarray, pad_low: float = 0.10, pad_high: float = 0.15) -> tuple[float, float]:
    arr = np.asarray(profile, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 1.0
    ymin = float(arr.min())
    ymax = float(arr.max())
    span = ymax - ymin
    if span <= 0:
        span = max(abs(ymax), 1.0) * 0.15
    return ymin - pad_low * span, ymax + pad_high * span


def build_nhanes_subject_hourly_profiles() -> pd.DataFrame:
    if NHANES_PROFILE_CACHE.exists():
        return pd.read_csv(NHANES_PROFILE_CACHE)

    nh_meta = pd.read_csv(NHANES, usecols=["SEQN", "cycle", "BMXBMI"])
    nh_meta["SEQN"] = pd.to_numeric(nh_meta["SEQN"], errors="coerce")
    subject_rows: list[pd.DataFrame] = []
    for day_path, hr_path in zip(NHANES_PAXDAY_FILES, NHANES_PAXHR_FILES):
        if not day_path.exists():
            raise FileNotFoundError(f"Missing expected NHANES daily summary parquet: {day_path}")
        if not hr_path.exists():
            raise FileNotFoundError(f"Missing expected NHANES hourly summary parquet: {hr_path}")
        day = pd.read_parquet(day_path, columns=["SEQN", "PAXVMD"]).copy()
        hr = pd.read_parquet(hr_path, columns=["SEQN", "PAXDAYH", "PAXSSNHP", "PAXVMH", "PAXMTSH"]).copy()
        day["SEQN"] = pd.to_numeric(day["SEQN"], errors="coerce").astype("Int64")
        hr["SEQN"] = pd.to_numeric(hr["SEQN"], errors="coerce").astype("Int64")
        day = day[pd.to_numeric(day["PAXVMD"], errors="coerce") >= 600].copy()
        hr = hr[pd.to_numeric(hr["PAXVMH"], errors="coerce") > 0].copy()
        valid_seqn = set(day["SEQN"].dropna().astype(int).tolist())
        hr = hr[hr["SEQN"].isin(valid_seqn)].copy()
        hr["PAXDAYH"] = pd.to_numeric(hr["PAXDAYH"], errors="coerce")
        hr["PAXSSNHP"] = pd.to_numeric(hr["PAXSSNHP"], errors="coerce")
        hr["PAXMTSH"] = pd.to_numeric(hr["PAXMTSH"], errors="coerce")
        hr = hr.dropna(subset=["SEQN", "PAXDAYH", "PAXSSNHP", "PAXMTSH"]).copy()
        hr = hr.sort_values(["SEQN", "PAXDAYH", "PAXSSNHP"]).copy()
        hr["clock_hour"] = hr.groupby(["SEQN", "PAXDAYH"]).cumcount()
        hr = hr[hr["clock_hour"].between(0, 23)].copy()
        prof = (
            hr.groupby(["SEQN", "clock_hour"], as_index=False)["PAXMTSH"]
            .mean()
            .pivot(index="SEQN", columns="clock_hour", values="PAXMTSH")
            .reset_index()
        )
        subject_rows.append(prof)
    if not subject_rows:
        raise RuntimeError("Failed to build NHANES hourly profiles from PAXHR files.")
    prof = pd.concat(subject_rows, ignore_index=True)
    prof = prof.groupby("SEQN", as_index=False).mean(numeric_only=True)
    prof = nh_meta.merge(prof, on="SEQN", how="inner")
    prof.to_csv(NHANES_PROFILE_CACHE, index=False)
    return prof


def build_ds006131_subject_15min_profiles(subjects: list[str]) -> pd.DataFrame:
    if DS006131_PROFILE_CACHE.exists():
        cached = pd.read_csv(DS006131_PROFILE_CACHE)
        cached = cached[cached["subject"].isin(subjects)].copy()
        if cached["subject"].nunique() == len(set(subjects)):
            return cached

    if not DS_MANIFEST.exists():
        raise FileNotFoundError(f"Missing expected ds006131 manifest: {DS_MANIFEST}")

    rows: list[pd.DataFrame] = []
    for subject in subjects:
        path = DS_PARQUET_DIR / f"{subject}_page_summary.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing expected ds006131 subject parquet: {path}")
        df = pd.read_parquet(path, columns=["bin15", "mean_acc_xyz_std", "n_valid_hours"])
        df["bin15"] = pd.to_numeric(df["bin15"], errors="coerce")
        df["mean_acc_xyz_std"] = pd.to_numeric(df["mean_acc_xyz_std"], errors="coerce")
        df["n_valid_hours"] = pd.to_numeric(df["n_valid_hours"], errors="coerce")
        df = df[(df["n_valid_hours"] > 0) & df["bin15"].between(0, 95)].dropna(subset=["bin15", "mean_acc_xyz_std"]).copy()
        if df.empty:
            continue
        prof = df.groupby("bin15", as_index=False)["mean_acc_xyz_std"].mean()
        prof["subject"] = subject
        rows.append(prof)
    if not rows:
        raise RuntimeError("No usable ds006131 subject profiles were built from page-summary parquets.")
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(DS006131_PROFILE_CACHE, index=False)
    return out


def build_nhanes_grand_average_profiles() -> pd.DataFrame:
    if NHANES_RAW_GRAND_CACHE.exists():
        return pd.read_csv(NHANES_RAW_GRAND_CACHE)

    nh = pd.read_csv(NHANES, usecols=["SEQN", "BMXBMI"])
    nh["SEQN"] = pd.to_numeric(nh["SEQN"], errors="coerce")
    bmi = pd.to_numeric(nh["BMXBMI"], errors="coerce")
    q1 = float(bmi.quantile(0.25))
    q3 = float(bmi.quantile(0.75))
    meta = nh[["SEQN", "BMXBMI"]].copy()
    meta["group"] = "mid"
    meta.loc[pd.to_numeric(meta["BMXBMI"], errors="coerce") <= q1, "group"] = "low"
    meta.loc[pd.to_numeric(meta["BMXBMI"], errors="coerce") >= q3, "group"] = "high"
    group_map = meta.set_index("SEQN")["group"].to_dict()

    pieces: list[pd.DataFrame] = []
    for path in [NHANES_PAX_EXTRACTED / "PAXMIN_G.parquet", NHANES_PAX_EXTRACTED / "PAXMIN_H.parquet"]:
        if not path.exists():
            raise FileNotFoundError(f"Missing expected NHANES raw-minute parquet: {path}")
        chunk = pd.read_parquet(path, columns=["SEQN", "PAXDAYM", "PAXMTSM"]).copy()
        chunk["SEQN"] = pd.to_numeric(chunk["SEQN"], errors="coerce")
        chunk["PAXDAYM"] = pd.to_numeric(chunk["PAXDAYM"], errors="coerce")
        s = pd.to_numeric(chunk["PAXMTSM"], errors="coerce")
        chunk["PAXMTSM"] = np.where(np.abs(s) < 1e-70, 0.0, s)
        chunk = chunk.dropna(subset=["SEQN", "PAXDAYM", "PAXMTSM"]).copy()
        chunk = chunk.sort_values(["SEQN", "PAXDAYM"]).copy()
        chunk["minute_of_day"] = chunk.groupby(["SEQN", "PAXDAYM"]).cumcount()
        chunk["n_rows_day"] = chunk.groupby(["SEQN", "PAXDAYM"])["minute_of_day"].transform("max") + 1
        chunk = chunk[(chunk["n_rows_day"] == 1440) & chunk["minute_of_day"].between(0, 1439)].copy()
        chunk["group"] = chunk["SEQN"].map(group_map)
        chunk = chunk[chunk["group"].notna()].copy()
        if chunk.empty:
            continue
        chunk["bin15"] = (chunk["minute_of_day"] // 15).astype(int)
        by_sub = (
            chunk.groupby(["group", "SEQN", "bin15"], as_index=False)["PAXMTSM"]
            .mean()
            .rename(columns={"PAXMTSM": "mean_intensity"})
        )
        pieces.append(by_sub)
    if not pieces:
        raise RuntimeError("Failed to build NHANES grand-average raw profiles from raw-minute files.")

    subj_hour = pd.concat(pieces, ignore_index=True)
    subj_hour = subj_hour.groupby(["group", "SEQN", "bin15"], as_index=False)["mean_intensity"].mean()
    overall = subj_hour.copy()
    overall["group"] = "overall"
    all_rows = pd.concat([subj_hour, overall], ignore_index=True)
    out = (
        all_rows.groupby(["group", "bin15"], as_index=False)["mean_intensity"]
        .mean()
        .sort_values(["group", "bin15"])
        .reset_index(drop=True)
    )
    out.to_csv(NHANES_RAW_GRAND_CACHE, index=False)
    return out


def plot_average_profile_panel(
    ax: plt.Axes,
    x: np.ndarray,
    curves: list[tuple[str, np.ndarray, str, float]],
    ylab: str,
    title: str,
    annotation_lines: list[str],
    legend_loc: str = "upper right",
    legend_bbox: tuple[float, float] | None = None,
    legend_ncol: int = 1,
    legend_fontsize: float = 6.5,
) -> None:
    for label, y, color, lw in curves:
        ax.plot(x, y, color=color, linewidth=lw, label=label)
    stacked = np.concatenate([np.asarray(y, dtype=float).ravel() for _, y, _, _ in curves])
    ymin, ymax = profile_ylim_from_average(stacked)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock hour")
    ax.set_ylabel(ylab)
    ax.set_ylim(ymin, ymax)
    style_ax(ax)
    ax.set_title(title)
    ax.legend(
        frameon=False,
        fontsize=legend_fontsize,
        loc=legend_loc,
        bbox_to_anchor=legend_bbox,
        handlelength=2.2,
        ncol=legend_ncol,
    )
    ax.text(
        0.02,
        0.98,
        "\n".join(annotation_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.75), edgecolor="none"),
    )


def plot_subject_profile_panel(
    ax: plt.Axes,
    x: np.ndarray,
    subject_matrix: np.ndarray,
    grand_avg: np.ndarray,
    ylab: str,
    title: str,
    annotation_lines: list[str],
) -> None:
    for row in subject_matrix:
        ax.plot(x, row, color="#c7c7c7", linewidth=0.6, alpha=0.55, zorder=1)
    ax.plot(x, grand_avg, color="black", linewidth=2.0, zorder=3)
    ymin, ymax = profile_ylim_from_average(grand_avg)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock hour")
    ax.set_ylabel(ylab)
    ax.set_ylim(ymin, ymax)
    style_ax(ax)
    ax.set_title(title)
    ax.text(
        0.02,
        0.98,
        "\n".join(annotation_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.75), edgecolor="none"),
    )


@dataclass
class NHData:
    df: pd.DataFrame
    scaler: StandardScaler
    pca: PCA
    phenotypes: pd.DataFrame
    loadings: pd.DataFrame
    explained: np.ndarray
    kgrid: pd.DataFrame
    k3_counts: dict[int, int]
    pheno_pc_means: pd.DataFrame
    centroid_z: pd.DataFrame
    top10_for_scatter: pd.DataFrame


@dataclass
class OBFData:
    df: pd.DataFrame
    nh_proj: pd.DataFrame
    nh_anova: pd.DataFrame
    nh_transport_corr: pd.DataFrame
    pca: PCA
    scaler: StandardScaler
    loadings: pd.DataFrame
    explained: np.ndarray
    obf_scores: pd.DataFrame
    obf_anova: pd.DataFrame
    feature_corr: pd.DataFrame


@dataclass
class MRIData:
    df: pd.DataFrame
    nh_global: pd.DataFrame
    nh_ra_overlap: dict
    obf_global: pd.DataFrame
    nh_roi_npj: pd.DataFrame
    obf_roi_npj: pd.DataFrame
    metric_roi: pd.DataFrame


def prepare_nhanes() -> NHData:
    nh = pd.read_csv(NHANES)
    islag = pd.read_csv(IS_LAG24)
    nh["SEQN"] = pd.to_numeric(nh["SEQN"], errors="coerce")
    islag["SEQN"] = pd.to_numeric(islag["SEQN"], errors="coerce")
    nh = nh.merge(islag, on="SEQN", how="left")
    nh = nh.dropna(subset=FEATURES10).copy()

    scaler = StandardScaler().fit(nh[FEATURES10])
    X = scaler.transform(nh[FEATURES10])
    pca = PCA(n_components=3, random_state=42).fit(X)
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["PC1", "PC2", "PC3"])
    if not (load.loc["l5_mean", "PC1"] > 0 and load.loc["relative_amplitude", "PC1"] < 0):
        pca.components_[0] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["PC1", "PC2", "PC3"])
    if not (load.loc["daytime_mean", "PC2"] > 0 and load.loc["interdaily_stability", "PC2"] > 0):
        pca.components_[1] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["PC1", "PC2", "PC3"])
    if load.loc["day_night_ratio", "PC3"] < 0:
        pca.components_[2] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["PC1", "PC2", "PC3"])

    scores = pca.transform(X)
    nh["PC1"], nh["PC2"], nh["PC3"] = scores[:, 0], scores[:, 1], scores[:, 2]

    # load stored phenotype assignment
    phenotypes = pd.read_csv(NH_PHENO)
    phenotypes["SEQN"] = pd.to_numeric(phenotypes["SEQN"], errors="coerce")
    phenotypes = phenotypes[["SEQN", "phenotype_name", "phenotype_id"]]
    nh = nh.merge(phenotypes, on="SEQN", how="inner")

    # k summary recomputed for 2/3/4 using the 12-feature transfer panel
    k_features = [
        "quietest_hour_value",
        "quietest_hour_clock",
        "active_hour_value",
        "active_hour_clock",
        "active_quiet_amplitude",
        "l5_mean",
        "m10_mean",
        "relative_amplitude",
        "daytime_mean",
        "nighttime_mean",
        "day_night_ratio",
        "hourly_entropy",
    ]
    Xk = StandardScaler().fit_transform(nh[k_features])
    krows = []
    counts3 = {}
    for k in [2, 3, 4]:
        km = KMeans(n_clusters=k, n_init=50, random_state=42)
        labels = km.fit_predict(Xk)
        sil = metrics_silhouette(Xk, labels)
        counts = pd.Series(labels).value_counts().sort_index().to_dict()
        if k == 3:
            counts3 = counts
        krows.append({"k": k, "silhouette": sil, "counts": counts})
    kgrid = pd.DataFrame(krows)

    # centroid z for heatmap using phenotype assignment over FEATURES10
    feat_means = nh[FEATURES10].mean()
    feat_sds = nh[FEATURES10].std(ddof=0).replace(0, np.nan)
    cent = nh.groupby("phenotype_name")[FEATURES10].mean().loc[PHENO_ORDER]
    centroid_z = (cent - feat_means) / feat_sds
    centroid_z = centroid_z[FEATURES10]

    pheno_pc_means = nh.groupby("phenotype_name")[["PC1", "PC2", "PC3"]].mean().loc[PHENO_ORDER]

    scatter = nh[["PC1", "PC2", "phenotype_name"]].copy()
    # deterministic downsample for plotting
    if len(scatter) > 4500:
        scatter = (
            scatter.groupby("phenotype_name", group_keys=False)
            .apply(lambda d: d.sample(min(len(d), 1500), random_state=42))
            .reset_index(drop=True)
        )

    return NHData(
        df=nh,
        scaler=scaler,
        pca=pca,
        phenotypes=phenotypes,
        loadings=load,
        explained=pca.explained_variance_ratio_,
        kgrid=kgrid,
        k3_counts=counts3,
        pheno_pc_means=pheno_pc_means,
        centroid_z=centroid_z,
        top10_for_scatter=scatter,
    )


def compute_nhanes_pc_binary_or() -> pd.DataFrame:
    outcomes = [
        ("obesity", "Obesity"),
        ("diabetes_yes", "Diabetes"),
        ("hypertension", "Hypertension"),
        ("depression_positive", "Depression+"),
        ("sleep_disorder", "Sleep disorder"),
        ("sleep_trouble", "Sleep trouble"),
    ]

    nh = pd.read_csv(NHANES)
    islag = pd.read_csv(IS_LAG24)
    nh["SEQN"] = pd.to_numeric(nh["SEQN"], errors="coerce")
    islag["SEQN"] = pd.to_numeric(islag["SEQN"], errors="coerce")
    nh = nh.merge(islag, on="SEQN", how="left")

    usecols = FEATURES10 + [c for c, _ in outcomes]
    dat = nh[usecols].dropna().copy()
    scaler = StandardScaler().fit(dat[FEATURES10])
    X = scaler.transform(dat[FEATURES10])
    pca = PCA(n_components=3, random_state=42).fit(X)
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["PC1", "PC2", "PC3"])
    if not (load.loc["l5_mean", "PC1"] > 0 and load.loc["relative_amplitude", "PC1"] < 0):
        pca.components_[0] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["PC1", "PC2", "PC3"])
    if not (load.loc["daytime_mean", "PC2"] > 0 and load.loc["interdaily_stability", "PC2"] > 0):
        pca.components_[1] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["PC1", "PC2", "PC3"])
    if load.loc["day_night_ratio", "PC3"] < 0:
        pca.components_[2] *= -1

    scores = pca.transform(X)
    dat["NH_PC1"] = zscore(pd.Series(scores[:, 0], index=dat.index))
    dat["NH_PC2"] = zscore(pd.Series(scores[:, 1], index=dat.index))
    dat["NH_PC3"] = zscore(pd.Series(scores[:, 2], index=dat.index))

    rows = []
    for pc in ["NH_PC1", "NH_PC2", "NH_PC3"]:
        pvals = []
        temp_rows = []
        for outcome, label in outcomes:
            sub = dat[[outcome, pc]].dropna().copy()
            model = smf.logit(formula=f"{outcome} ~ {pc}", data=sub).fit(disp=0)
            beta = float(model.params[pc])
            se = float(model.bse[pc])
            pval = float(model.pvalues[pc])
            orv = float(np.exp(beta))
            ci_lo = float(np.exp(beta - 1.96 * se))
            ci_hi = float(np.exp(beta + 1.96 * se))
            temp_rows.append(
                {
                    "pc": pc,
                    "outcome": outcome,
                    "label": label,
                    "n": int(len(sub)),
                    "beta": beta,
                    "or": orv,
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "p": pval,
                }
            )
            pvals.append(pval)
        qvals = bh_q(pvals)
        for row, qv in zip(temp_rows, qvals):
            row["q"] = float(qv)
            rows.append(row)
    return pd.DataFrame(rows)


def metrics_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    # avoid importing sklearn.metrics globally if not needed elsewhere
    from sklearn.metrics import silhouette_score

    return float(silhouette_score(X, labels))


def prepare_obf(nh_data: NHData) -> OBFData:
    obf = pd.read_csv(OBF).dropna(subset=FEATURES10 + ["cohort"]).copy()

    # NH projection
    Xobf_nh = nh_data.scaler.transform(obf[FEATURES10])
    nh_proj = pd.DataFrame(
        nh_data.pca.transform(Xobf_nh),
        columns=["NH_PC1", "NH_PC2", "NH_PC3"],
        index=obf.index,
    )
    obf = pd.concat([obf, nh_proj], axis=1)

    nh_anova_rows = []
    for pc in ["NH_PC1", "NH_PC2", "NH_PC3"]:
        groups = [obf.loc[obf["cohort"] == c, pc].dropna().to_numpy(float) for c in COHORT_ORDER]
        groups = [g for g in groups if len(g) > 1]
        f_stat, p_val = stats.f_oneway(*groups)
        grand = np.concatenate(groups)
        gm = grand.mean()
        ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
        sst = ((grand - gm) ** 2).sum()
        nh_anova_rows.append({"pc": pc, "F": f_stat, "p": p_val, "eta2": ssb / sst})
    nh_anova = pd.DataFrame(nh_anova_rows)

    transport_cols = [
        "l5_mean",
        "quietest_hour_value",
        "relative_amplitude",
        "hourly_entropy",
        "nighttime_mean",
        "interdaily_stability",
        "lag24_autocorr",
        "daytime_mean",
        "active_hour_value",
        "day_night_ratio",
    ]
    rows = []
    for pc in ["NH_PC1", "NH_PC2", "NH_PC3"]:
        for feat in transport_cols:
            rows.append({"pc": pc, "feature": feat, "r": np.corrcoef(obf[pc], obf[feat])[0, 1]})
    transport = pd.DataFrame(rows)

    # OBF-only PCA
    scaler = StandardScaler().fit(obf[FEATURES10])
    X = scaler.transform(obf[FEATURES10])
    pca = PCA(n_components=3, random_state=42).fit(X)
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["OBF_PC1", "OBF_PC2", "OBF_PC3"])
    if not (load.loc["daytime_mean", "OBF_PC1"] > 0 and load.loc["active_hour_value", "OBF_PC1"] > 0):
        pca.components_[0] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["OBF_PC1", "OBF_PC2", "OBF_PC3"])
    if not (load.loc["nighttime_mean", "OBF_PC2"] > 0 and load.loc["relative_amplitude", "OBF_PC2"] < 0):
        pca.components_[1] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["OBF_PC1", "OBF_PC2", "OBF_PC3"])
    if load.loc["day_night_ratio", "OBF_PC3"] < 0:
        pca.components_[2] *= -1
    load = pd.DataFrame(pca.components_.T, index=FEATURES10, columns=["OBF_PC1", "OBF_PC2", "OBF_PC3"])
    scores = pd.DataFrame(pca.transform(X), columns=["OBF_PC1", "OBF_PC2", "OBF_PC3"], index=obf.index)
    obf_scores = pd.concat([obf.copy(), scores], axis=1)

    anova_rows = []
    for pc in ["OBF_PC1", "OBF_PC2", "OBF_PC3"]:
        groups = [obf_scores.loc[obf_scores["cohort"] == c, pc].dropna().to_numpy(float) for c in COHORT_ORDER]
        groups = [g for g in groups if len(g) > 1]
        f_stat, p_val = stats.f_oneway(*groups)
        grand = np.concatenate(groups)
        gm = grand.mean()
        ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
        sst = ((grand - gm) ** 2).sum()
        anova_rows.append({"pc": pc, "F": f_stat, "p": p_val, "eta2": ssb / sst})
    obf_anova = pd.DataFrame(anova_rows)

    corr_rows = []
    for pc in ["OBF_PC1", "OBF_PC2", "OBF_PC3"]:
        for feat in FEATURES10:
            corr_rows.append({"pc": pc, "feature": feat, "r": np.corrcoef(obf_scores[pc], obf_scores[feat])[0, 1]})
    feature_corr = pd.DataFrame(corr_rows)

    return OBFData(
        df=obf,
        nh_proj=obf,
        nh_anova=nh_anova,
        nh_transport_corr=transport,
        pca=pca,
        scaler=scaler,
        loadings=load,
        explained=pca.explained_variance_ratio_,
        obf_scores=obf_scores,
        obf_anova=obf_anova,
        feature_corr=feature_corr,
    )


def prepare_mri(nh_data: NHData, obf_data: OBFData) -> MRIData:
    mri = pd.read_csv(MRI_SHARED).dropna(subset=FEATURES10 + ["age", "male", "dataset"]).copy()
    X_nh = nh_data.scaler.transform(mri[FEATURES10])
    nh_scores = nh_data.pca.transform(X_nh)
    for i in range(3):
        mri[f"NH_PC{i+1}"] = nh_scores[:, i]
    X_obf = obf_data.scaler.transform(mri[FEATURES10])
    obf_scores = obf_data.pca.transform(X_obf)
    for i in range(3):
        mri[f"OBF_PC{i+1}"] = obf_scores[:, i]

    # within-dataset z
    for col in [
        "relative_amplitude",
        "age",
        "BrainSegVol",
        "global_MeanCurv",
        "global_ThickAvg",
        "global_GrayVol",
        "gray_fraction",
        "NH_PC1",
        "NH_PC2",
        "NH_PC3",
        "OBF_PC1",
        "OBF_PC2",
        "OBF_PC3",
    ]:
        mri[f"{col}_z"] = mri.groupby("dataset")[col].transform(zscore)

    def fit_global(pred: str, outcome: str, extra_covars: str = "") -> dict:
        cov = "age_z + male + C(dataset)"
        if outcome == "global_GrayVol":
            cov += " + BrainSegVol_z"
        if extra_covars:
            cov += " + " + extra_covars
        fit = smf.ols(f"{outcome}_z ~ {pred} + {cov}", data=mri).fit()
        t = fit.tvalues[pred]
        return {
            "predictor": pred,
            "outcome": outcome,
            "beta": fit.params[pred],
            "se": fit.bse[pred],
            "t": t,
            "p": fit.pvalues[pred],
            "partial_r": t / math.sqrt(t * t + fit.df_resid),
            "n": len(mri),
        }

    nh_global = pd.DataFrame(
        [
            fit_global("NH_PC1_z", "global_MeanCurv"),
            fit_global("NH_PC1_z", "global_ThickAvg"),
            fit_global("NH_PC1_z", "global_GrayVol"),
            fit_global("NH_PC1_z", "gray_fraction"),
            fit_global("NH_PC2_z", "global_MeanCurv"),
            fit_global("NH_PC2_z", "global_ThickAvg"),
            fit_global("NH_PC2_z", "global_GrayVol"),
            fit_global("NH_PC2_z", "gray_fraction"),
            fit_global("NH_PC3_z", "global_MeanCurv"),
            fit_global("NH_PC3_z", "global_ThickAvg"),
            fit_global("NH_PC3_z", "global_GrayVol"),
            fit_global("NH_PC3_z", "gray_fraction"),
        ]
    )
    nh_global["q_all12"] = bh_q(nh_global["p"])

    obf_global = pd.DataFrame(
        [
            fit_global("OBF_PC1_z", "global_MeanCurv"),
            fit_global("OBF_PC1_z", "global_ThickAvg"),
            fit_global("OBF_PC1_z", "global_GrayVol"),
            fit_global("OBF_PC1_z", "gray_fraction"),
            fit_global("OBF_PC2_z", "global_MeanCurv"),
            fit_global("OBF_PC2_z", "global_ThickAvg"),
            fit_global("OBF_PC2_z", "global_GrayVol"),
            fit_global("OBF_PC2_z", "gray_fraction"),
            fit_global("OBF_PC3_z", "global_MeanCurv"),
            fit_global("OBF_PC3_z", "global_ThickAvg"),
            fit_global("OBF_PC3_z", "global_GrayVol"),
            fit_global("OBF_PC3_z", "gray_fraction"),
        ]
    )
    obf_global["q_all12"] = bh_q(obf_global["p"])

    fit_ra = smf.ols("global_MeanCurv_z ~ relative_amplitude_z + age_z + male + C(dataset)", data=mri).fit()
    fit_joint = smf.ols(
        "global_MeanCurv_z ~ relative_amplitude_z + NH_PC1_z + age_z + male + C(dataset)",
        data=mri,
    ).fit()
    nh_ra_overlap = {
        "corr": float(np.corrcoef(mri["relative_amplitude_z"], mri["NH_PC1_z"])[0, 1]),
        "ra_beta": float(fit_ra.params["relative_amplitude_z"]),
        "ra_p": float(fit_ra.pvalues["relative_amplitude_z"]),
        "joint_ra_p": float(fit_joint.pvalues["relative_amplitude_z"]),
        "joint_nhpc1_p": float(fit_joint.pvalues["NH_PC1_z"]),
    }

    # ROI merge
    roi = pd.read_csv(ROI_MERGED)
    roi_cols = ["dataset", "subject"] + [
        c
        for c in roi.columns
        if "__MeanCurv" in c or "__ThickAvg" in c or ("__GrayVol" in c and not c.startswith("global_"))
    ]
    roi = roi[roi_cols].copy()
    merged = mri.merge(roi, on=["dataset", "subject"], how="inner")

    # NPJ-only ROI analyses
    nh_roi_npj = compute_npj_roi_family(merged, pred_prefix="NH_PC")
    obf_roi_npj = compute_npj_roi_family(merged, pred_prefix="OBF_PC")

    # Clinical metric ROI follow-up across pooled datasets
    metric_roi = compute_metric_roi_followup(pd.read_csv(ROI_MERGED))

    return MRIData(
        df=mri,
        nh_global=nh_global,
        nh_ra_overlap=nh_ra_overlap,
        obf_global=obf_global,
        nh_roi_npj=nh_roi_npj,
        obf_roi_npj=obf_roi_npj,
        metric_roi=metric_roi,
    )


def compute_npj_roi_family(merged: pd.DataFrame, pred_prefix: str) -> pd.DataFrame:
    npj = merged[merged["dataset"] == "npj"].copy()
    curv_cols = [c for c in npj.columns if "__MeanCurv" in c]
    thick_cols = [c for c in npj.columns if "__ThickAvg" in c]
    gray_cols = [c for c in npj.columns if "__GrayVol" in c and not c.startswith("global_")]
    for col in ["age", "BrainSegVol"] + [f"{pred_prefix}{i}" for i in range(1, 4)] + curv_cols + thick_cols + gray_cols:
        npj[f"{col}_z"] = zscore(npj[col])
    families = [
        (f"{pred_prefix}1", "MeanCurv", curv_cols),
        (f"{pred_prefix}2", "ThickAvg", thick_cols),
        (f"{pred_prefix}3", "GrayVol", gray_cols),
        (f"{pred_prefix}1", "GrayVol", gray_cols),
        (f"{pred_prefix}2", "MeanCurv", curv_cols),
        (f"{pred_prefix}3", "ThickAvg", thick_cols),
    ]
    rows = []
    for pred, fam, cols in families:
        pvals = []
        tmp = []
        for roi in cols:
            cov = "age_z + male"
            if fam == "GrayVol":
                cov += " + BrainSegVol_z"
            fit = smf.ols(f'Q("{roi}_z") ~ {pred}_z + {cov}', data=npj).fit()
            t = fit.tvalues[f"{pred}_z"]
            p = fit.pvalues[f"{pred}_z"]
            pvals.append(p)
            tmp.append(
                {
                    "predictor": pred,
                    "family": fam,
                    "roi": roi,
                    "beta": fit.params[f"{pred}_z"],
                    "p": p,
                    "partial_r": t / math.sqrt(t * t + fit.df_resid),
                    "n": len(npj),
                }
            )
        qvals = bh_q(pvals)
        for d, q in zip(tmp, qvals):
            d["q"] = q
            rows.append(d)
    return pd.DataFrame(rows)


def compute_metric_roi_followup(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        m
        for m in [
            "daily_total_cv",
            "daily_mean_cv",
            "active_value_consistency",
            "active_hour_value",
            "daytime_mean",
            "active_quiet_amplitude",
            "m10_mean",
        ]
        if m in df.columns
    ]
    use = df[df["dataset"].isin(["npj", "ds006131"])].copy()
    curv_cols = [c for c in use.columns if "__MeanCurv" in c]
    thick_cols = [c for c in use.columns if "__ThickAvg" in c]
    gray_cols = [c for c in use.columns if "__GrayVol" in c and not c.startswith("global_")]
    for col in metrics + ["age", "BrainSegVol"] + curv_cols + thick_cols + gray_cols:
        use[col] = pd.to_numeric(use[col], errors="coerce")
        use[f"{col}_z"] = use.groupby("dataset")[col].transform(zscore)
    rows = []
    for metric in metrics:
        pred = f"{metric}_z"
        for fam, cols in [("MeanCurv", curv_cols), ("ThickAvg", thick_cols), ("GrayVol", gray_cols)]:
            pvals = []
            tmp = []
            for roi in cols:
                cov = "age_z + male + C(dataset)"
                if fam == "GrayVol":
                    cov += " + BrainSegVol_z"
                fit = smf.ols(f'Q("{roi}_z") ~ {pred} + {cov}', data=use).fit()
                t = fit.tvalues[pred]
                p = fit.pvalues[pred]
                pvals.append(p)
                tmp.append(
                    {
                        "metric": metric,
                        "family": fam,
                        "roi": roi,
                        "beta": fit.params[pred],
                        "p": p,
                        "partial_r": t / math.sqrt(t * t + fit.df_resid),
                    }
                )
            qvals = bh_q(pvals)
            for d, q in zip(tmp, qvals):
                d["q"] = q
                rows.append(d)
    return pd.DataFrame(rows)


def draw_feature_taxonomy(ax: plt.Axes) -> None:
    ax.axis("off")
    y0 = 0.80
    for idx, (grp, feats) in enumerate(FEATURE_GROUPS.items()):
        y = y0 - idx * 0.2
        box = FancyBboxPatch(
            (0.05, y - 0.1),
            0.90,
            0.14,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            edgecolor="#666666",
            facecolor="#f8f8f8",
            linewidth=0.8,
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(0.08, y + 0.02, grp, transform=ax.transAxes, fontsize=8, fontweight="bold", va="center")
        ax.text(
            0.08,
            y - 0.05,
            "  •  ".join(FEATURE_LABELS[f] for f in feats),
            transform=ax.transAxes,
            fontsize=7,
            va="center",
        )
    ax.set_title("Shared actigraphy feature panel")


def draw_k_selection(ax_top: plt.Axes, ax_bottom: plt.Axes, nh_data: NHData) -> None:
    kgrid = nh_data.kgrid.copy()
    ax_top.plot(kgrid["k"], kgrid["silhouette"], color="#444444", marker="o", linewidth=1.3)
    for _, row in kgrid.iterrows():
        ax_top.scatter(row["k"], row["silhouette"], s=36, color="#ffffff", edgecolor="#333333", zorder=3)
    ax_top.axvline(3, color="#999999", linestyle="--", linewidth=0.8)
    ax_top.set_xticks([2, 3, 4])
    ax_top.set_ylabel("Silhouette")
    ax_top.set_title("k selection")
    style_ax(ax_top, grid_y=True)
    ax_top.text(3.05, kgrid.loc[kgrid["k"] == 3, "silhouette"].iloc[0], " retained", fontsize=7, va="bottom")

    size_sets = [
        ("k = 2", [6455, 8209], ["#bdbdbd", "#636363"]),
        ("k = 3", [4348, 3881, 6435], [PHENO_COLORS[p] for p in PHENO_ORDER]),
        ("k = 4", [3873, 4353, 1, 6437], ["#b3cde3", "#ccebc5", "#fb8072", "#d9d9d9"]),
    ]
    y = np.arange(len(size_sets))
    for yi, (lab, vals, cols) in zip(y, size_sets):
        left = 0
        for v, c in zip(vals, cols):
            ax_bottom.barh(yi, v, left=left, color=c, edgecolor="white", height=0.55)
            if v > 300:
                ax_bottom.text(left + v / 2, yi, f"{v}", ha="center", va="center", fontsize=6, color="white" if c != "#d9d9d9" else "black")
            left += v
    ax_bottom.set_yticks(y, [s[0] for s in size_sets])
    ax_bottom.invert_yaxis()
    ax_bottom.set_xlabel("Cluster size")
    style_ax(ax_bottom)
    ax_bottom.text(0.98, 0.02, "k = 4 rejected: singleton cluster", transform=ax_bottom.transAxes, ha="right", va="bottom", fontsize=7)


def plot_centroid_heatmap(ax: plt.Axes, centroid_z: pd.DataFrame, nh_data: NHData) -> None:
    mat = centroid_z.loc[PHENO_ORDER, FEATURES10].to_numpy()
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1.8, vmax=1.8, aspect="auto")
    ax.set_xticks(range(len(FEATURES10)), [FEATURE_LABELS[f] for f in FEATURES10], rotation=45, ha="right")
    labels = [
        f"intermediate_1\nactivated / organized\nn = {nh_data.k3_counts.get(0, 4348) if False else int((nh_data.df['phenotype_name']=='intermediate_1').sum())}",
        f"intermediate_2\nnoisy-night\nn = {int((nh_data.df['phenotype_name']=='intermediate_2').sum())}",
        f"globally_low\ncompressed low-output\nn = {int((nh_data.df['phenotype_name']=='globally_low').sum())}",
    ]
    ax.set_yticks(range(3), labels)
    ax.set_title("Phenotype centroids in shared feature space")
    style_ax(ax)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    ax.text(0.99, 1.02, "NHANES n = 14664\nk = 3, silhouette = 0.2236", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)


def plot_pca_explained(ax: plt.Axes, explained: np.ndarray) -> None:
    vals = explained[:3]
    ax.bar([0, 1, 2], vals, color=[PC_COLORS["PC1"], PC_COLORS["PC2"], PC_COLORS["PC3"]], width=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.text(1.0, max(vals) + 0.065, f"PC1 + PC2 = {(vals[0] + vals[1]) * 100:.1f}%", ha="center", fontsize=7)
    ax.set_xticks([0, 1, 2], ["PC1", "PC2", "PC3"])
    ax.set_ylim(0, max(vals) + 0.10)
    ax.set_ylabel("Variance explained")
    ax.set_title("NHANES PCA")
    style_ax(ax, grid_y=True)


def plot_loadings_heatmap(ax: plt.Axes, loadings: pd.DataFrame, title: str) -> None:
    mat = loadings.loc[FEATURES10, ["PC1", "PC2", "PC3"]].to_numpy() if set(["PC1", "PC2", "PC3"]).issubset(loadings.columns) else loadings.to_numpy()
    cols = list(loadings.columns)
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(FEATURES10)), [FEATURE_LABELS[f] for f in FEATURES10])
    for (i, j), val in np.ndenumerate(mat):
        if abs(val) >= 0.32:
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6, color="black")
    ax.set_title(title)
    style_ax(ax)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)


def draw_cov_ellipse(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> None:
    if len(x) < 5:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * np.sqrt(vals) * 2.0
    ell = Ellipse((np.mean(x), np.mean(y)), width, height, angle=theta, fill=False, edgecolor=color, linewidth=1.2, alpha=0.9)
    ax.add_patch(ell)


def plot_pc_scatter(ax: plt.Axes, nh_data: NHData) -> None:
    data = nh_data.top10_for_scatter.copy()
    for ph in PHENO_ORDER:
        sub = data[data["phenotype_name"] == ph]
        ax.scatter(sub["PC1"], sub["PC2"], s=8, alpha=0.35, color=PHENO_COLORS[ph], label=ph)
        draw_cov_ellipse(ax, sub["PC1"].to_numpy(), sub["PC2"].to_numpy(), PHENO_COLORS[ph])
    means = nh_data.pheno_pc_means.loc[PHENO_ORDER]
    for ph in PHENO_ORDER:
        ax.scatter(means.loc[ph, "PC1"], means.loc[ph, "PC2"], s=70, color=PHENO_COLORS[ph], edgecolor="black", linewidth=0.6, zorder=3)
    ax.set_xlabel("PC1 (rest disorganization)")
    ax.set_ylabel("PC2 (activation / regularity)")
    ax.set_title("Latent-space convergence of PCA and k = 3 phenotypes")
    style_ax(ax)
    ax.legend(frameon=False, loc="lower right", ncol=1)


def plot_pheno_pc_means(ax: plt.Axes, pheno_pc_means: pd.DataFrame) -> None:
    mat = pheno_pc_means.loc[PHENO_ORDER, ["PC1", "PC2", "PC3"]].to_numpy()
    im = ax.imshow(mat, cmap="coolwarm", vmin=-2.2, vmax=2.2, aspect="auto")
    ax.set_xticks(range(3), ["PC1", "PC2", "PC3"])
    ax.set_yticks(range(3), PHENO_ORDER)
    for (i, j), val in np.ndenumerate(mat):
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Mean phenotype positions in PC space")
    style_ax(ax)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)


def figure1(nh_data: NHData) -> None:
    fig = plt.figure(figsize=(7.2, 9.0), constrained_layout=False)
    gs = gridspec.GridSpec(4, 4, figure=fig, height_ratios=[1.0, 1.2, 1.3, 1.2], width_ratios=[1.15, 1.0, 1.2, 1.2], hspace=0.8, wspace=0.75)
    axA = fig.add_subplot(gs[0, :2])
    axB1 = fig.add_subplot(gs[0, 2:])
    bbox = axB1.get_position()
    axB1.remove()
    gsB = gridspec.GridSpec(2, 1, figure=fig, left=bbox.x0, right=bbox.x1, bottom=bbox.y0, top=bbox.y1, hspace=0.35)
    axBtop = fig.add_subplot(gsB[0, 0])
    axBbot = fig.add_subplot(gsB[1, 0])
    axC = fig.add_subplot(gs[1, :2])
    axD = fig.add_subplot(gs[1, 2])
    axE = fig.add_subplot(gs[1:, 3])
    axF = fig.add_subplot(gs[2:, :2])
    axG = fig.add_subplot(gs[2, 2])

    draw_feature_taxonomy(axA)
    add_panel_label(axA, "A")
    draw_k_selection(axBtop, axBbot, nh_data)
    add_panel_label(axBtop, "B")
    plot_centroid_heatmap(axC, nh_data.centroid_z, nh_data)
    add_panel_label(axC, "C")
    plot_pca_explained(axD, nh_data.explained)
    add_panel_label(axD, "D")
    plot_loadings_heatmap(axE, nh_data.loadings, "PCA loadings")
    add_panel_label(axE, "E")
    plot_pc_scatter(axF, nh_data)
    add_panel_label(axF, "F")
    plot_pheno_pc_means(axG, nh_data.pheno_pc_means)
    add_panel_label(axG, "G")

    ax_blank = fig.add_subplot(gs[3, 2])
    ax_blank.axis("off")
    ax_blank.text(
        0.0,
        1.0,
        "NHANES actigraphy is organized\nalong a low-dimensional latent\nspace whose k = 3 phenotypes\nmap cleanly onto PC1–PC2.",
        va="top",
        fontsize=8,
        fontweight="bold",
    )

    fig.suptitle("Figure 1. Low-dimensional latent structure of actigraphy in NHANES", fontsize=11, fontweight="bold", y=0.995)
    save_figure(fig, "figure1_latent_population")


def draw_transfer_schematic(ax: plt.Axes) -> None:
    ax.axis("off")
    boxes = [
        (0.05, 0.55, 0.25, 0.22, "NHANES\nshared feature space\nk = 3 phenotypes\nNH-PC1/2/3"),
        (0.38, 0.58, 0.22, 0.16, "OBF clinical cohort\nn = 162"),
        (0.38, 0.28, 0.22, 0.16, "Pooled MRI cohort\nn = 90"),
    ]
    for x, y, w, h, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor="#f8f8f8", edgecolor="#666666", linewidth=0.8, transform=ax.transAxes))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8, fontweight="bold")
    ax.annotate("", xy=(0.38, 0.66), xytext=(0.30, 0.66), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.annotate("", xy=(0.38, 0.36), xytext=(0.30, 0.60), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.set_title("Cross-domain projection")


def figure1(nh_data: NHData) -> None:
    def add_panel_label_f1(ax: plt.Axes, label: str) -> None:
        ax.text(
            -0.13,
            1.12,
            label,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
            ha="left",
            clip_on=False,
        )

    def title_f1(ax: plt.Axes, text: str) -> None:
        ax.set_title(text, fontsize=10, fontweight="bold", pad=14)

    def add_matrix_grid(ax: plt.Axes, nrows: int, ncols: int) -> None:
        ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
        ax.grid(which="minor", color="#4a4a4a", linestyle="-", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)

    def style_f1(ax: plt.Axes, grid_y: bool = False) -> None:
        style_ax(ax, grid_y=grid_y)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)

    short_labels = {
        "relative_amplitude": "RA",
        "interdaily_stability": "IS",
        "lag24_autocorr": "24h AC",
        "l5_mean": "L5",
        "nighttime_mean": "Night",
        "daytime_mean": "Day",
        "active_hour_value": "Active hr",
        "day_night_ratio": "D/N ratio",
        "hourly_entropy": "Entropy",
        "quietest_hour_value": "Quiet hr",
    }
    pheno_labels = {
        "intermediate_1": "Act.",
        "intermediate_2": "Noisy",
        "globally_low": "Low",
    }

    fig = plt.figure(figsize=(11.0, 11.0), dpi=600, facecolor="white")
    gs = gridspec.GridSpec(
        4,
        12,
        figure=fig,
        left=0.075,
        right=0.98,
        top=0.91,
        bottom=0.08,
        wspace=1.18,
        hspace=1.08,
    )

    axA = fig.add_subplot(gs[0, 0:3])
    axB = fig.add_subplot(gs[0, 3:6])
    axC = fig.add_subplot(gs[0, 6:9])
    axD = fig.add_subplot(gs[0, 9:12])
    axE = fig.add_subplot(gs[1, 0:4])
    axF = fig.add_subplot(gs[1, 5:12])
    axG = fig.add_subplot(gs[2, 0:4])
    axH = fig.add_subplot(gs[2, 5:7])
    axI = fig.add_subplot(gs[2, 8:12])
    axJ = fig.add_subplot(gs[3, 0:6])
    axK = fig.add_subplot(gs[3, 7:12])
    x96 = np.arange(96) / 4.0

    # Panel A
    add_panel_label_f1(axA, "A")
    title_f1(axA, "NHANES raw 24 h profile")
    nh_prof = build_nhanes_subject_hourly_profiles()
    nh_grand = build_nhanes_grand_average_profiles()
    nh_overall = nh_grand.loc[nh_grand["group"] == "overall"].sort_values("bin15")["mean_intensity"].to_numpy(dtype=float)
    nh_low = nh_grand.loc[nh_grand["group"] == "low"].sort_values("bin15")["mean_intensity"].to_numpy(dtype=float)
    nh_high = nh_grand.loc[nh_grand["group"] == "high"].sort_values("bin15")["mean_intensity"].to_numpy(dtype=float)
    bmi = pd.to_numeric(nh_prof["BMXBMI"], errors="coerce")
    q1 = float(bmi.quantile(0.25))
    q3 = float(bmi.quantile(0.75))
    low_mask = bmi <= q1
    high_mask = bmi >= q3
    nh_metrics = compute_day_night_ra_from_profile(nh_overall)
    nh_low_metrics = compute_day_night_ra_from_profile(nh_low)
    nh_high_metrics = compute_day_night_ra_from_profile(nh_high)
    plot_average_profile_panel(
        axA,
        x96,
        [
            ("Overall", nh_overall, "black", 2.2),
            ("Low adiposity", nh_low, "#4c78a8", 1.6),
            ("High adiposity", nh_high, "#e45756", 1.6),
        ],
        "Activity",
        "NHANES raw 24 h profile",
        [
            f"n = {len(nh_prof):,}",
            "BMI quartiles",
            f"low n = {int(low_mask.sum()):,}",
            f"high n = {int(high_mask.sum()):,}",
            f"RA = {nh_metrics['relative_amplitude']:.3f}",
        ],
        legend_loc="lower right",
        legend_bbox=(0.98, 0.02),
        legend_ncol=1,
        legend_fontsize=5.8,
    )

    # Panel B
    add_panel_label_f1(axB, "B")
    title_f1(axB, "OBF clinical-group profiles")
    obf_group_curves = pd.read_csv(OBF_GROUP_PROFILES)
    obf_metrics = pd.read_csv(OBF)
    obf_order = ["control", "adhd", "clinical", "depression", "schizophrenia"]
    obf_labels = {"control": "Ctrl", "adhd": "ADHD", "clinical": "Clin", "depression": "Dep", "schizophrenia": "SCZ"}
    obf_curve_list = []
    obf_ann = []
    for cohort in obf_order:
        row = obf_group_curves.loc[obf_group_curves["cohort"] == cohort].iloc[0]
        y = row[[f"bin_{i:02d}" for i in range(96)]].to_numpy(dtype=float)
        obf_curve_list.append((obf_labels[cohort], y, COHORT_COLORS[cohort], 1.6))
        g = obf_metrics.loc[obf_metrics["cohort"] == cohort]
        obf_ann.append(f"{obf_labels[cohort]} n = {len(g)}")
    plot_average_profile_panel(
        axB,
        x96,
        obf_curve_list,
        "Activity",
        "OBF clinical-group profiles",
        obf_ann,
        legend_loc="lower right",
        legend_bbox=(0.98, 0.02),
        legend_ncol=1,
        legend_fontsize=5.8,
    )

    # Panel C
    add_panel_label_f1(axC, "C")
    title_f1(axC, "NPJ raw 24 h profile")
    mri_subjects = pd.read_csv(MRI_SHARED)
    npj_subjects = sorted(mri_subjects.loc[mri_subjects["dataset"] == "npj", "subject"].astype(str).unique().tolist())
    npj_curves = pd.read_csv(NPJ_CURVES)
    npj_curves = npj_curves[npj_curves["subject"].isin(npj_subjects)].copy()
    if npj_curves.empty:
        raise RuntimeError(f"No NPJ raw profile rows matched MRI subjects in expected file: {NPJ_CURVES}")
    npj_wide = npj_curves.pivot(index="subject", columns="bin15", values="mean_acc_xyz_std").reindex(columns=range(96))
    npj_matrix = npj_wide.to_numpy(dtype=float)
    npj_avg = np.nanmean(npj_matrix, axis=0)
    npj_metrics = compute_day_night_ra_from_profile(npj_avg)
    plot_subject_profile_panel(
        axC,
        x96,
        npj_matrix,
        npj_avg,
        "ACC xyz std",
        "NPJ raw 24 h profile",
        [
            f"n = {len(npj_wide)}",
            f"Day = {npj_metrics['daytime_mean']:.3f}",
            f"Night = {npj_metrics['nighttime_mean']:.3f}",
            f"RA = {npj_metrics['relative_amplitude']:.3f}",
        ],
    )

    # Panel D
    add_panel_label_f1(axD, "D")
    title_f1(axD, "OpenNeuro raw 24 h profile")
    ds_subjects = sorted(mri_subjects.loc[mri_subjects["dataset"] == "ds006131", "subject"].astype(str).unique().tolist())
    ds_curves = build_ds006131_subject_15min_profiles(ds_subjects)
    ds_wide = ds_curves.pivot(index="subject", columns="bin15", values="mean_acc_xyz_std").reindex(columns=range(96))
    ds_matrix = ds_wide.to_numpy(dtype=float)
    ds_avg = np.nanmean(ds_matrix, axis=0)
    ds_metrics = compute_day_night_ra_from_profile(ds_avg)
    plot_subject_profile_panel(
        axD,
        x96,
        ds_matrix,
        ds_avg,
        "ACC xyz std",
        "OpenNeuro raw 24 h profile",
        [
            f"n = {len(ds_wide)}",
            f"Day = {ds_metrics['daytime_mean']:.3f}",
            f"Night = {ds_metrics['nighttime_mean']:.3f}",
            f"RA = {ds_metrics['relative_amplitude']:.3f}",
        ],
    )

    # Panel E
    axE.axis("off")
    title_f1(axE, "Shared actigraphy features")
    add_panel_label_f1(axE, "E")
    box_specs = [
        (0.02, 0.76, "Rest / night structure", "L5, Night, Quiet hr"),
        (0.02, 0.53, "Daytime activation", "Day, Active hr"),
        (0.02, 0.30, "Regularity / rhythm", "IS, 24h AC"),
        (0.02, 0.07, "Contrast / complexity", "RA, Entropy, D/N ratio"),
    ]
    for x, y, label, feats in box_specs:
        patch = FancyBboxPatch(
            (x, y),
            0.94,
            0.20,
            boxstyle="round,pad=0.018,rounding_size=0.02",
            facecolor="#f7f7f7",
            edgecolor="#b5b5b5",
            linewidth=0.8,
            transform=axE.transAxes,
        )
        axE.add_patch(patch)
        axE.text(x + 0.03, y + 0.135, label, transform=axE.transAxes, fontsize=8, fontweight="bold", va="center")
        axE.text(x + 0.03, y + 0.060, feats, transform=axE.transAxes, fontsize=7, va="center")

    # Panel F
    axF.axis("off")
    title_f1(axF, "k selection")
    add_panel_label_f1(axF, "F")
    gsB = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 5:12], height_ratios=[1.0, 1.15], hspace=0.42)
    axFtop = fig.add_subplot(gsB[0, 0])
    axFbot = fig.add_subplot(gsB[1, 0])
    k_vals = np.array([2, 3, 4])
    silhouettes = np.array([0.226894, 0.223602, 0.224509])
    axFtop.plot(k_vals, silhouettes, color="#444444", marker="o", linewidth=1.3, markersize=4)
    axFtop.axvline(3, color="#8f8f8f", linestyle="--", linewidth=0.9)
    axFtop.text(3.04, 0.22655, "retained", fontsize=7, va="bottom", ha="left")
    axFtop.set_xlim(1.8, 4.2)
    axFtop.set_ylim(0.2225, 0.2276)
    axFtop.set_xticks([2, 3, 4])
    axFtop.set_ylabel("Silhouette", fontsize=8)
    style_f1(axFtop, grid_y=True)

    size_sets = [
        ("k=2", [6455, 8209], ["#bdbdbd", "#636363"]),
        ("k=3", [4348, 3881, 6435], [PHENO_COLORS[p] for p in PHENO_ORDER]),
        ("k=4", [3873, 4353, 1, 6437], ["#b3cde3", "#ccebc5", "#fb8072", "#d9d9d9"]),
    ]
    for yi, (lab, vals, cols) in enumerate(size_sets):
        left = 0
        for v, c in zip(vals, cols):
            axFbot.barh(yi, v, left=left, color=c, edgecolor="white", height=0.58)
            if v > 450:
                txt_color = "white" if mpl.colors.to_rgb(c) != mpl.colors.to_rgb("#d9d9d9") else "black"
                axFbot.text(left + v / 2, yi, f"{v}", ha="center", va="center", fontsize=6, color=txt_color)
            if lab == "k=4" and v == 1:
                axFbot.text(left + v + 120, yi, "singleton", va="center", ha="left", fontsize=7, color="#7a1f1f")
            left += v
    axFbot.set_yticks(np.arange(3), [row[0] for row in size_sets])
    axFbot.invert_yaxis()
    axFbot.set_xlabel("Cluster size", fontsize=8)
    style_f1(axFbot)

    # Panel G
    add_panel_label_f1(axG, "G")
    title_f1(axG, "Phenotype centroids")
    centroid_mat = nh_data.centroid_z.loc[PHENO_ORDER, FEATURES10].to_numpy()
    imG = axG.imshow(centroid_mat, cmap="coolwarm", vmin=-1.8, vmax=1.8, aspect="auto")
    axG.set_xticks(range(len(FEATURES10)), [short_labels[f] for f in FEATURES10], rotation=45, ha="right")
    axG.set_yticks(range(3), ["Activated\nn=4348", "Noisy-night\nn=3881", "Low-output\nn=6435"])
    for (i, j), val in np.ndenumerate(centroid_mat):
        axG.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.5)
    style_f1(axG)
    add_matrix_grid(axG, centroid_mat.shape[0], centroid_mat.shape[1])
    axG.text(0.0, 1.04, "NHANES n = 14,664; k = 3; silhouette = 0.2236", transform=axG.transAxes, fontsize=7, ha="left", va="bottom")
    cbarG = fig.colorbar(imG, ax=axG, fraction=0.028, pad=0.02)
    cbarG.ax.tick_params(labelsize=7)

    # Panel H
    add_panel_label_f1(axH, "H")
    title_f1(axH, "NHANES PCA")
    explained = np.array([0.3468, 0.3221, 0.1001])
    axH.bar([0, 1, 2], explained, color=[PC_COLORS["PC1"], PC_COLORS["PC2"], PC_COLORS["PC3"]], width=0.7)
    for i, v in enumerate(explained):
        axH.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    axH.set_xticks([0, 1, 2], ["PC1", "PC2", "PC3"])
    axH.set_ylabel("Variance explained", fontsize=8)
    axH.set_ylim(0, 0.42)
    style_f1(axH, grid_y=True)

    # Panel I
    add_panel_label_f1(axI, "I")
    title_f1(axI, "PCA loadings")
    loadings_exact = pd.DataFrame(
        [
            [-0.376, 0.329, 0.023],
            [0.017, 0.489, -0.038],
            [0.035, 0.445, -0.055],
            [0.511, -0.025, 0.030],
            [0.415, -0.008, 0.033],
            [0.185, 0.481, 0.028],
            [0.180, 0.463, 0.043],
            [-0.021, 0.001, 0.992],
            [0.361, -0.065, -0.070],
            [0.475, -0.070, 0.032],
        ],
        index=["RA", "IS", "24h AC", "L5", "Night", "Day", "Active hr", "D/N ratio", "Entropy", "Quiet hr"],
        columns=["PC1", "PC2", "PC3"],
    )
    imI = axI.imshow(loadings_exact.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    axI.set_xticks(range(3), ["PC1", "PC2", "PC3"])
    axI.set_yticks(range(len(loadings_exact.index)), list(loadings_exact.index))
    for (i, j), val in np.ndenumerate(loadings_exact.to_numpy()):
        if abs(val) >= 0.32:
            axI.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    style_f1(axI)
    add_matrix_grid(axI, loadings_exact.shape[0], loadings_exact.shape[1])
    cbarI = fig.colorbar(imI, ax=axI, fraction=0.03, pad=0.02)
    cbarI.ax.tick_params(labelsize=7)
    axI.text(0.17, 1.02, "rest-disorg.", transform=axI.transAxes, fontsize=6.5, ha="center", va="bottom")
    axI.text(0.50, 1.02, "activation/reg.", transform=axI.transAxes, fontsize=6.5, ha="center", va="bottom")
    axI.text(0.83, 1.02, "D/N ratio", transform=axI.transAxes, fontsize=6.5, ha="center", va="bottom")

    # Panel J
    add_panel_label_f1(axJ, "J")
    title_f1(axJ, "Latent-space convergence")
    scatter = nh_data.top10_for_scatter.copy()
    if len(scatter) > 5000:
        parts = []
        for ph in PHENO_ORDER:
            sub = scatter.loc[scatter["phenotype_name"] == ph]
            parts.append(sub.sample(min(len(sub), 1666), random_state=42))
        scatter = pd.concat(parts, ignore_index=True)
    for ph in PHENO_ORDER:
        sub = scatter.loc[scatter["phenotype_name"] == ph]
        axJ.scatter(sub["PC1"], sub["PC2"], s=8, alpha=0.30, color=PHENO_COLORS[ph], edgecolors="none", label=pheno_labels[ph])
        draw_cov_ellipse(axJ, sub["PC1"].to_numpy(), sub["PC2"].to_numpy(), PHENO_COLORS[ph])
    means_exact = pd.DataFrame(
        {"PC1": [-0.058, 2.014, -1.168], "PC2": [1.913, -0.797, -0.805]},
        index=PHENO_ORDER,
    )
    for ph in PHENO_ORDER:
        axJ.scatter(means_exact.loc[ph, "PC1"], means_exact.loc[ph, "PC2"], s=78, color=PHENO_COLORS[ph], edgecolor="black", linewidth=0.7, zorder=5)
    axJ.set_xlabel("PC1: rest disorganization", fontsize=8)
    axJ.set_ylabel("PC2: activation / regularity", fontsize=8)
    style_f1(axJ)
    axJ.legend(frameon=False, loc="upper right", fontsize=7, handletextpad=0.3, borderpad=0.2)

    # Panel K
    add_panel_label_f1(axK, "K")
    title_f1(axK, "NHANES health odds ratios")
    or_df = compute_nhanes_pc_binary_or()
    outcome_order = ["Obesity", "Diabetes", "Hypertension", "Depression+", "Sleep disorder", "Sleep trouble"]
    pc_order = ["NH_PC1", "NH_PC2", "NH_PC3"]
    pc_label_map = {"NH_PC1": "NH-PC1", "NH_PC2": "NH-PC2", "NH_PC3": "NH-PC3"}
    pc_color_map = {"NH_PC1": PC_COLORS["PC1"], "NH_PC2": PC_COLORS["PC2"], "NH_PC3": PC_COLORS["PC3"]}
    ybase = (np.arange(len(outcome_order))[::-1] * 1.15).astype(float)
    offsets = {"NH_PC1": 0.24, "NH_PC2": 0.0, "NH_PC3": -0.24}
    axK.axvline(1.0, color="#666666", linestyle="--", linewidth=1.0, zorder=0)
    for pc in pc_order:
        sub = or_df.loc[or_df["pc"] == pc].set_index("label").loc[outcome_order].reset_index()
        y = ybase + offsets[pc]
        sig = sub["q"] < 0.05
        axK.scatter(
            sub["or"],
            y,
            s=32,
            facecolors=np.where(sig, pc_color_map[pc], "white"),
            edgecolors=pc_color_map[pc],
            linewidths=1.0,
            zorder=3,
            label=pc_label_map[pc],
        )
    xvals = or_df.loc[or_df["pc"].isin(pc_order), "or"].to_numpy(dtype=float)
    xmin = float(np.nanmin(xvals))
    xmax = float(np.nanmax(xvals))
    pad = max(0.03, 0.10 * (xmax - xmin))
    axK.set_xlim(xmin - pad, xmax + pad)
    tick_start = np.floor((xmin - pad) / 0.1) * 0.1
    tick_end = np.ceil((xmax + pad) / 0.1) * 0.1
    xticks = np.round(np.arange(tick_start, tick_end + 0.001, 0.1), 2).tolist()
    xticks = [t for t in xticks if (xmin - pad) <= t <= (xmax + pad)]
    axK.set_xticks(xticks)
    axK.set_xticklabels([f"{t:.2f}" for t in xticks])
    axK.set_yticks(ybase, outcome_order)
    axK.set_ylim(ybase.min() - 0.65, ybase.max() + 0.65)
    axK.set_xlabel("OR per 1-SD higher PC", fontsize=8)
    style_f1(axK)
    axK.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.10, 1.0),
        fontsize=6.5,
        handletextpad=0.4,
        borderpad=0.2,
    )
    axK.text(
        0.01,
        1.03,
        "Common complete-case NHANES subset: n = 8,672; filled points q < 0.05",
        transform=axK.transAxes,
        fontsize=6.7,
        ha="left",
        va="bottom",
    )

    fig.suptitle("Figure 1. Low-dimensional latent structure of actigraphy in NHANES", fontsize=15, fontweight="bold", y=0.985)
    for ax in [axA, axB, axC, axD, axE, axFtop, axG, axH, axI, axJ, axK]:
        assert "Fig. 1" not in ax.get_title()
    fig.canvas.draw()
    save_figure(fig, "figure1_latent_population")


def plot_rowprop_stacked(ax: plt.Axes) -> None:
    rowprops = pd.read_csv(NH_PHENO_ROWPROPS).set_index("cohort").loc[COHORT_ORDER]
    bottoms = np.zeros(len(rowprops))
    x = np.arange(len(rowprops))
    for ph in PHENO_ORDER:
        vals = rowprops[ph].to_numpy()
        ax.bar(x, vals, bottom=bottoms, color=PHENO_COLORS[ph], width=0.72, label=ph)
        bottoms += vals
    style_ax(ax)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x, ["control", "ADHD", "clinical", "depression", "schizophrenia"], rotation=30, ha="right")
    ax.set_ylabel("Row proportion")
    ax.set_title("NHANES phenotype transfer into OBF")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))


def plot_group_box(ax: plt.Axes, df: pd.DataFrame, value_col: str, title: str, stat_text: str, ylab: str = "") -> None:
    positions = np.arange(len(COHORT_ORDER))
    data = [df.loc[df["cohort"] == c, value_col].dropna().to_numpy(float) for c in COHORT_ORDER]
    bp = ax.boxplot(data, positions=positions, widths=0.55, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], [COHORT_COLORS[c] for c in COHORT_ORDER]):
        patch.set(facecolor=mpl.colors.to_rgba(c, 0.25), edgecolor=c, linewidth=1.0)
    for med in bp["medians"]:
        med.set(color="#333333", linewidth=1.0)
    rng = np.random.default_rng(42)
    for i, (c, vals) in enumerate(zip(COHORT_ORDER, data)):
        jitter = rng.normal(0, 0.05, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=10, alpha=0.45, color=COHORT_COLORS[c], edgecolor="none")
    ax.set_xticks(positions, ["control", "ADHD", "clinical", "depression", "schizophrenia"], rotation=30, ha="right")
    ax.set_title(title)
    if ylab:
        ax.set_ylabel(ylab)
    style_ax(ax)
    ax.text(0.99, 1.02, stat_text, transform=ax.transAxes, ha="right", va="bottom", fontsize=7)


def plot_transport_heatmap(ax: plt.Axes, transport: pd.DataFrame) -> None:
    cols = ["l5_mean", "quietest_hour_value", "relative_amplitude", "hourly_entropy", "nighttime_mean", "interdaily_stability", "lag24_autocorr", "daytime_mean", "active_hour_value", "day_night_ratio"]
    rows = ["NH_PC1", "NH_PC2", "NH_PC3"]
    mat = np.array([[transport.query("pc == @pc and feature == @feat")["r"].iloc[0] for feat in cols] for pc in rows])
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), [FEATURE_LABELS[c] for c in cols], rotation=45, ha="right")
    ax.set_yticks(range(3), ["NH-PC1", "NH-PC2", "NH-PC3"])
    for (i, j), val in np.ndenumerate(mat):
        if abs(val) >= 0.38 or (rows[i] == "NH_PC3" and cols[j] == "day_night_ratio"):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6)
    style_ax(ax)
    ax.set_title("OBF transportability of projected NHANES PCs")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)


def plot_global_heatmap(ax: plt.Axes, df: pd.DataFrame, pred_names: list[str], outcomes: list[str], title: str, qcol: str = "q_all12") -> None:
    mat = np.zeros((len(pred_names), len(outcomes)))
    annot = [["" for _ in outcomes] for _ in pred_names]
    for i, pred in enumerate(pred_names):
        for j, out in enumerate(outcomes):
            row = df[(df["predictor"] == pred) & (df["outcome"] == out)].iloc[0]
            mat[i, j] = row["beta"]
            annot[i][j] = f"{row['beta']:.2f}\n{p_fmt(row['p']).replace('p = ', 'p=')}"
    im = ax.imshow(mat, cmap="PuOr", vmin=-0.32, vmax=0.32, aspect="auto")
    ax.set_xticks(range(len(outcomes)), ["MeanCurv", "ThickAvg", "GrayVol", "gray fraction"])
    ax.set_yticks(range(len(pred_names)), [p.replace("_z", "").replace("NH_", "NH-").replace("OBF_", "OBF-") for p in pred_names])
    for i in range(len(pred_names)):
        for j in range(len(outcomes)):
            ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=6)
    ax.set_title(title)
    style_ax(ax)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)


def plot_ra_overlap(ax_scatter: plt.Axes, ax_text: plt.Axes, mri_data: MRIData) -> None:
    df = mri_data.df.copy()
    for ds, grp in df.groupby("dataset"):
        ax_scatter.scatter(grp["relative_amplitude_z"], grp["NH_PC1_z"], s=18, alpha=0.7, label=ds)
    style_ax(ax_scatter)
    ax_scatter.set_xlabel("RA (z)")
    ax_scatter.set_ylabel("NH-PC1 (z)")
    ax_scatter.set_title("RA overlap with NH-PC1")
    ax_scatter.legend(frameon=False, loc="lower left")
    ax_scatter.text(0.98, 0.02, f"r = {mri_data.nh_ra_overlap['corr']:.3f}", transform=ax_scatter.transAxes, ha="right", va="bottom", fontsize=7)
    ax_text.axis("off")
    txt = (
        f"RA only:\nβ = {mri_data.nh_ra_overlap['ra_beta']:.3f}\n{p_fmt(mri_data.nh_ra_overlap['ra_p'])}\n\n"
        f"Joint model:\nRA {p_fmt(mri_data.nh_ra_overlap['joint_ra_p'])}\nNH-PC1 {p_fmt(mri_data.nh_ra_overlap['joint_nhpc1_p'])}"
    )
    ax_text.text(0.02, 0.95, txt, va="top", fontsize=7)


def figure2(nh_data: NHData, obf_data: OBFData, mri_data: MRIData) -> None:
    def add_panel_label_f2(ax: plt.Axes, label: str) -> None:
        ax.text(
            -0.13,
            1.12,
            label,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
            ha="left",
            clip_on=False,
        )

    def title_f2(ax: plt.Axes, text: str) -> None:
        ax.set_title(text, fontsize=10, fontweight="bold", pad=14)

    def add_matrix_grid(ax: plt.Axes, nrows: int, ncols: int) -> None:
        ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
        ax.grid(which="minor", color="#4a4a4a", linestyle="-", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

    def style_f2(ax: plt.Axes, grid_y: bool = False) -> None:
        style_ax(ax, grid_y=grid_y)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)

    def fit_line(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, lw: float = 1.5, alpha: float = 1.0) -> None:
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            return
        slope, intercept = np.polyfit(x[mask], y[mask], 1)
        xx = np.linspace(np.nanmin(x[mask]), np.nanmax(x[mask]), 100)
        ax.plot(xx, intercept + slope * xx, color=color, linewidth=lw, alpha=alpha)

    def render_surface_view_dark(ax, coords, faces, labels, stat_values, hemi: str, view: str, cmap, vmin, vmax):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        from matplotlib.colors import Normalize

        face_idx = faces
        face_labels = labels[face_idx]
        face_vals = np.full(face_idx.shape[0], np.nan, dtype=float)
        for i in range(face_idx.shape[0]):
            labs = face_labels[i]
            labs = labs[labs >= 0]
            if len(labs) == 0:
                continue
            uniq, counts = np.unique(labs, return_counts=True)
            maj = uniq[np.argmax(counts)]
            roi_vals = stat_values[labels == maj]
            roi_vals = roi_vals[np.isfinite(roi_vals)]
            if roi_vals.size:
                face_vals[i] = roi_vals[0]

        polys = coords[face_idx]
        base_gray = np.array([0.24, 0.24, 0.24, 1.0])
        facecolors = np.tile(base_gray, (face_idx.shape[0], 1))
        finite = np.isfinite(face_vals)
        if np.any(finite):
            norm = Normalize(vmin=vmin, vmax=vmax)
            facecolors[finite] = cmap(norm(np.clip(face_vals[finite], vmin, vmax)))

        coll = Poly3DCollection(polys, facecolors=facecolors, edgecolors="none", linewidths=0, antialiaseds=True)
        ax.add_collection3d(coll)
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        centers = (mins + maxs) / 2
        max_range = (maxs - mins).max() / 2 * 0.82
        ax.set_xlim(centers[0] - max_range, centers[0] + max_range)
        ax.set_ylim(centers[1] - max_range, centers[1] + max_range)
        ax.set_zlim(centers[2] - max_range, centers[2] + max_range)
        elev_az = {
            ("lh", "lateral"): (8, 180),
            ("lh", "medial"): (8, 0),
            ("rh", "lateral"): (8, 0),
            ("rh", "medial"): (8, 180),
        }
        elev, azim = elev_az[(hemi, view)]
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 0.8))

    def plot_surface_panel(fig_obj: plt.Figure, subspec, assets, surfmod, roi_df: pd.DataFrame, sig_df: pd.DataFrame,
                           title: str, panel_label: str, note: str | None = None) -> None:
        parent = fig_obj.add_subplot(subspec)
        parent.set_axis_off()
        add_panel_label_f2(parent, panel_label)
        title_f2(parent, title)

        gs_s = gridspec.GridSpecFromSubplotSpec(
            2, 4, subplot_spec=subspec, height_ratios=[1.0, 0.06], hspace=0.04, wspace=0.02
        )
        roi_use = sig_df.copy()
        surf_vals = surfmod.map_desikan_results_to_fsaverage(assets, roi_use, "q")
        all_vals = np.concatenate(
            [pd.Series(surf_vals["lh"]).dropna().to_numpy(), pd.Series(surf_vals["rh"]).dropna().to_numpy()]
        )
        vmax = float(np.nanmax(all_vals)) if all_vals.size else 0.05
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 0.05
        vmin = 0.0
        cmap = mpl.colormaps["YlOrRd"]
        surf_axes = [
            fig_obj.add_subplot(gs_s[0, 0], projection="3d"),
            fig_obj.add_subplot(gs_s[0, 1], projection="3d"),
            fig_obj.add_subplot(gs_s[0, 2], projection="3d"),
            fig_obj.add_subplot(gs_s[0, 3], projection="3d"),
        ]
        render_surface_view_dark(surf_axes[0], assets.left_coords, assets.left_faces, assets.left_labels, surf_vals["lh"], "lh", "lateral", cmap, vmin, vmax)
        render_surface_view_dark(surf_axes[1], assets.left_coords, assets.left_faces, assets.left_labels, surf_vals["lh"], "lh", "medial", cmap, vmin, vmax)
        render_surface_view_dark(surf_axes[2], assets.right_coords, assets.right_faces, assets.right_labels, surf_vals["rh"], "rh", "lateral", cmap, vmin, vmax)
        render_surface_view_dark(surf_axes[3], assets.right_coords, assets.right_faces, assets.right_labels, surf_vals["rh"], "rh", "medial", cmap, vmin, vmax)
        for ax, lbl in zip(surf_axes, ["LH lat", "LH med", "RH lat", "RH med"]):
            ax.text2D(0.03, 0.03, lbl, transform=ax.transAxes, fontsize=6.4, color="#4A5568")
        cax = fig_obj.add_subplot(gs_s[1, 1:3])
        sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        cb = fig_obj.colorbar(sm, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=6.6, length=2)
        cb.set_label("FDR q", fontsize=7, labelpad=2)
        cb.outline.set_linewidth(0.6)
        if note:
            parent.text(0.5, -0.18, note, transform=parent.transAxes, ha="center", va="top", fontsize=7)

    cohort_order = ["control", "adhd", "clinical", "depression", "schizophrenia"]
    cohort_short = ["Ctrl", "ADHD", "Clin", "Dep", "SCZ"]
    pc_panel_stats = {
        "NH_PC1": "F = 2.18, p = 0.0736, eta = 0.053",
        "NH_PC2": "F = 0.24, p = 0.9169, eta = 0.006",
        "NH_PC3": "F = 5.09, p = 0.00070, eta = 0.115",
    }
    feature_order_f = [
        "l5_mean",
        "quietest_hour_value",
        "relative_amplitude",
        "hourly_entropy",
        "nighttime_mean",
        "interdaily_stability",
        "lag24_autocorr",
        "daytime_mean",
        "active_hour_value",
        "day_night_ratio",
    ]
    short_labels = {
        "l5_mean": "L5",
        "quietest_hour_value": "Quiet hr",
        "relative_amplitude": "RA",
        "hourly_entropy": "Entropy",
        "nighttime_mean": "Night",
        "interdaily_stability": "IS",
        "lag24_autocorr": "24h AC",
        "daytime_mean": "Day",
        "active_hour_value": "Active hr",
        "day_night_ratio": "D/N ratio",
    }

    import importlib.util

    surf_spec = importlib.util.spec_from_file_location(
        "surfmod_fig2", BASE / "paper_figures_3axis_v2" / "generate_three_axis_figures_v2.py"
    )
    if surf_spec is None or surf_spec.loader is None:
        raise RuntimeError("Could not load surface helper module for Figure 2")
    surfmod = importlib.util.module_from_spec(surf_spec)
    import sys
    sys.modules[surf_spec.name] = surfmod
    surf_spec.loader.exec_module(surfmod)
    surface_assets = surfmod.load_fsaverage_surface_assets()

    fig = plt.figure(figsize=(12.8, 11.2), dpi=600, facecolor="white")
    gs = gridspec.GridSpec(
        4,
        12,
        figure=fig,
        left=0.06,
        right=0.985,
        top=0.92,
        bottom=0.06,
        wspace=1.32,
        hspace=1.28,
    )
    axA = fig.add_subplot(gs[0, 0:3])
    axB = fig.add_subplot(gs[0, 3:12])
    axC = fig.add_subplot(gs[1, 0:3])
    axD = fig.add_subplot(gs[1, 4:7])
    axE = fig.add_subplot(gs[1, 8:11])
    axF = fig.add_subplot(gs[2, 0:4])
    axG = fig.add_subplot(gs[2, 5:12])
    bottom = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[3, :], width_ratios=[3.1, 7.9], wspace=0.25
    )
    axI = fig.add_subplot(bottom[0, 0])

    # Panel A
    axA.axis("off")
    title_f2(axA, "Cross-domain projection")
    add_panel_label_f2(axA, "A")
    boxes = [
        (0.08, 0.77, 0.36, 0.13, "NHANES\nshared features\nn = 14,664"),
        (0.16, 0.44, 0.52, 0.16, "NHANES PCs +\nk = 3 phenotypes"),
        (0.02, 0.08, 0.30, 0.17, "OBF clinical\ncohort\nn = 162"),
        (0.56, 0.08, 0.30, 0.17, "Pooled MRI\ncohort\nn = 90"),
    ]
    for x, y, w, h, txt in boxes:
        axA.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.025",
                facecolor="#f8f8f8",
                edgecolor="#888888",
                linewidth=0.8,
                transform=axA.transAxes,
            )
        )
        axA.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=5.6, transform=axA.transAxes)
    axA.annotate(
        "",
        xy=(0.41, 0.59),
        xytext=(0.26, 0.77),
        xycoords=axA.transAxes,
        textcoords=axA.transAxes,
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0),
    )
    axA.annotate(
        "",
        xy=(0.18, 0.25),
        xytext=(0.34, 0.46),
        xycoords=axA.transAxes,
        textcoords=axA.transAxes,
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0),
    )
    axA.annotate(
        "",
        xy=(0.71, 0.25),
        xytext=(0.49, 0.46),
        xycoords=axA.transAxes,
        textcoords=axA.transAxes,
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0),
    )

    # Panel B
    title_f2(axB, "NHANES phenotype transfer into OBF")
    add_panel_label_f2(axB, "B")
    rowprops = pd.read_csv(NH_PHENO_ROWPROPS).set_index("cohort").loc[cohort_order]
    x = np.arange(len(cohort_order))
    bottoms = np.zeros(len(cohort_order))
    pos = axB.get_position()
    main_w = pos.width * 0.76
    gap_w = pos.width * 0.02
    info_w = pos.width - main_w - gap_w
    axB.set_position([pos.x0, pos.y0, main_w, pos.height])
    axBinfo = fig.add_axes([pos.x0 + main_w + gap_w, pos.y0, info_w, pos.height])
    axBinfo.axis("off")
    ordered_pheno = [("intermediate_1", "Activated"), ("intermediate_2", "Noisy-night"), ("globally_low", "Low-output")]
    for ph, disp in ordered_pheno:
        vals = rowprops[ph].to_numpy()
        axB.bar(x, vals, bottom=bottoms, width=0.62, color=PHENO_COLORS[ph], edgecolor="white", label=disp)
        bottoms += vals
    style_f2(axB)
    axB.set_ylim(0, 1.0)
    axB.set_ylabel("Row proportion", fontsize=8)
    axB.set_xticks(x, cohort_short, rotation=0)
    handles = [mpl.patches.Patch(facecolor=PHENO_COLORS[ph], edgecolor="none", label=disp) for ph, disp in ordered_pheno]
    axBinfo.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.98),
        ncol=1,
        frameon=False,
        fontsize=7,
        title="NH phenotypes",
        title_fontsize=7,
        handlelength=1.2,
        borderaxespad=0.0,
        labelspacing=0.5,
    )
    axBinfo.text(
        0.0,
        0.46,
        "chi2 = 24.79\np = 0.0017\nV = 0.277",
        transform=axBinfo.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=(1, 1, 1, 0.92), edgecolor="#d0d0d0", linewidth=0.6),
    )

    # Panels C/D/E
    def plot_projected_pc(ax: plt.Axes, value_col: str, title: str, stat_text: str, extra_text: str | None = None, ylabel: str = "") -> None:
        title_f2(ax, title)
        data = [obf_data.nh_proj.loc[obf_data.nh_proj["cohort"] == c, value_col].dropna().to_numpy(float) for c in cohort_order]
        bp = ax.boxplot(data, positions=np.arange(len(cohort_order)), widths=0.55, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], [COHORT_COLORS[c] for c in cohort_order]):
            patch.set(facecolor=mpl.colors.to_rgba(c, 0.24), edgecolor=c, linewidth=1.0)
        for med in bp["medians"]:
            med.set(color="#333333", linewidth=1.0)
        rng = np.random.default_rng(42)
        for i, (c, vals) in enumerate(zip(cohort_order, data)):
            jitter = rng.normal(0, 0.05, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=7, alpha=0.25, color=COHORT_COLORS[c], edgecolor="none")
        ax.set_xticks(np.arange(len(cohort_order)), cohort_short, rotation=35, ha="right")
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=8)
        style_f2(ax)
        ax.text(
            0.03,
            0.97,
            stat_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.8), edgecolor="none"),
        )
        if extra_text:
            ax.text(
                0.97,
                0.07,
                extra_text,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
                bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.8), edgecolor="none"),
            )

    plot_projected_pc(axC, "NH_PC1", "Projected NH-PC1", pc_panel_stats["NH_PC1"], ylabel="Projected score")
    add_panel_label_f2(axC, "C")
    plot_projected_pc(axD, "NH_PC2", "Projected NH-PC2", pc_panel_stats["NH_PC2"])
    add_panel_label_f2(axD, "D")
    plot_projected_pc(axE, "NH_PC3", "Projected NH-PC3", pc_panel_stats["NH_PC3"], extra_text="SCZ vs Ctrl:\np = 0.0050, d = -0.824")
    add_panel_label_f2(axE, "E")

    # Panel F
    title_f2(axF, "OBF transportability of projected NHANES PCs")
    add_panel_label_f2(axF, "F")
    transport = obf_data.nh_transport_corr.copy()
    transport["pc"] = transport["pc"].replace({"NH_PC1": "NH-PC1", "NH_PC2": "NH-PC2", "NH_PC3": "NH-PC3"})
    heatF = transport.pivot(index="pc", columns="feature", values="r").reindex(index=["NH-PC1", "NH-PC2", "NH-PC3"], columns=feature_order_f)
    matF = heatF.to_numpy(dtype=float)
    cmapF = mpl.cm.get_cmap("coolwarm").copy()
    cmapF.set_bad("#e6e6e6")
    imF = axF.imshow(np.ma.masked_invalid(matF), cmap=cmapF, vmin=-1, vmax=1, aspect="auto")
    axF.set_xticks(range(len(feature_order_f)), [short_labels[f] for f in feature_order_f], rotation=35, ha="right")
    axF.set_yticks(range(3), ["NH-PC1", "NH-PC2", "NH-PC3"])
    axF.tick_params(axis="y", labelsize=6.6, pad=2)
    for i in range(matF.shape[0]):
        for j in range(matF.shape[1]):
            val = matF[i, j]
            if not np.isfinite(val):
                continue
            if abs(val) >= 0.35 or (i == 2 and feature_order_f[j] == "day_night_ratio"):
                axF.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5)
            else:
                axF.text(j, i, "ns", ha="center", va="center", fontsize=6.2, color="#555555")
    style_f2(axF)
    add_matrix_grid(axF, matF.shape[0], matF.shape[1])
    axF.text(0.0, 1.04, "NH-PC1/2 retain feature meaning; NH-PC3 does not", transform=axF.transAxes, ha="left", va="bottom", fontsize=7)
    cbarF = fig.colorbar(imF, ax=axF, fraction=0.050, pad=0.03)
    cbarF.ax.tick_params(labelsize=7)

    # Panel G
    title_f2(axG, "Pooled MRI global associations")
    add_panel_label_f2(axG, "G")
    rows_g = ["NH_PC1_z", "NH_PC2_z", "NH_PC3_z"]
    cols_g = ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"]
    label_rows_g = ["NH-PC1", "NH-PC2", "NH-PC3"]
    label_cols_g = ["MeanCurv", "ThickAvg", "GrayVol", "GrayFrac"]
    matG = np.zeros((3, 4))
    annG = [["ns" for _ in cols_g] for _ in rows_g]
    for i, pred in enumerate(rows_g):
        for j, out in enumerate(cols_g):
            row = mri_data.nh_global[(mri_data.nh_global["predictor"] == pred) & (mri_data.nh_global["outcome"] == out)].iloc[0]
            beta = row["beta"] if np.isfinite(row["beta"]) else 0.0
            matG[i, j] = beta
            p = float(row["p"])
            if pred == "NH_PC1_z" and out == "global_MeanCurv":
                annG[i][j] = "beta=-0.279\np=0.006"
            elif pred == "NH_PC2_z" and out == "global_MeanCurv":
                annG[i][j] = "beta=0.203\np=0.057"
            elif pred == "NH_PC3_z" and out == "global_GrayVol":
                annG[i][j] = "beta=0.067\np=0.106"
            elif p >= 0.10:
                annG[i][j] = "ns"
            else:
                annG[i][j] = f"p={p:.3f}"
    imG = axG.imshow(matG, cmap="PuOr", vmin=-0.32, vmax=0.32, aspect="auto")
    axG.set_xticks(range(4), label_cols_g)
    axG.set_yticks(range(3), label_rows_g)
    axG.tick_params(axis="y", labelsize=6.4, pad=2)
    for i in range(3):
        for j in range(4):
            axG.text(j, i, annG[i][j], ha="center", va="center", fontsize=7)
    style_f2(axG)
    add_matrix_grid(axG, matG.shape[0], matG.shape[1])
    cbarG = fig.colorbar(imG, ax=axG, fraction=0.032, pad=0.02)
    cbarG.ax.tick_params(labelsize=7)
    axG.text(
        0.0,
        -0.24,
        "Targeted 3-test q: NH-PC1-MeanCurv = 0.0179; NH-PC2-ThickAvg = 0.7527; NH-PC3-GrayVol = 0.1597",
        transform=axG.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )

    # Panel H
    title_f2(axI, "MeanCurv vs NH-PC1")
    add_panel_label_f2(axI, "H")
    pooled = mri_data.df.dropna(subset=["NH_PC1_z", "global_MeanCurv_z", "dataset"]).copy()
    ds_colors = {"npj": "#4c78a8", "ds006131": "#e45756"}
    for ds_name, grp in pooled.groupby("dataset"):
        axI.scatter(
            grp["NH_PC1_z"],
            grp["global_MeanCurv_z"],
            s=20,
            alpha=0.72,
            color=ds_colors.get(ds_name, "#777777"),
            edgecolors="none",
            label=ds_name,
        )
        fit_line(axI, grp["NH_PC1_z"].to_numpy(float), grp["global_MeanCurv_z"].to_numpy(float), ds_colors.get(ds_name, "#777777"), lw=1.3, alpha=0.95)
    fit_line(axI, pooled["NH_PC1_z"].to_numpy(float), pooled["global_MeanCurv_z"].to_numpy(float), "#111111", lw=1.8, alpha=1.0)
    style_f2(axI)
    axI.set_xlabel("NH-PC1 (z)")
    axI.set_ylabel("MeanCurv (z)")
    axI.legend(frameon=False, loc="upper left", fontsize=7)
    axI.text(
        0.97,
        0.05,
        "Pooled:\nbeta = -0.279\np = 0.0060",
        transform=axI.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.85), edgecolor="none"),
    )

    # Panel I
    nhpc1_roi = mri_data.nh_roi_npj[
        (mri_data.nh_roi_npj["predictor"] == "NH_PC1") & (mri_data.nh_roi_npj["family"] == "MeanCurv")
    ].copy()
    nhpc1_sig = nhpc1_roi[nhpc1_roi["q"] < 0.05].copy()
    plot_surface_panel(
        fig,
        bottom[0, 1],
        surface_assets,
        surfmod,
        nhpc1_roi,
        nhpc1_sig,
        "NPJ ROI map: NH-PC1 -> MeanCurv",
        "I",
        "Only FDR-significant parcels colored",
    )

    fig.suptitle(
        "Figure 2. Population-derived actigraphy axes transfer across clinical and MRI cohorts",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    for ax in [axA, axB, axC, axD, axE, axF, axG, axI]:
        assert not ax.get_title().startswith("Fig.")
    fig.canvas.draw()
    save_figure(fig, "figure2_domain_transfer")


def plot_obf_loadings(ax: plt.Axes, obf_data: OBFData) -> None:
    mat = obf_data.loadings.loc[FEATURES10, ["OBF_PC1", "OBF_PC2", "OBF_PC3"]].to_numpy()
    im = ax.imshow(mat, cmap="coolwarm", vmin=-0.7, vmax=0.7, aspect="auto")
    ax.set_xticks(range(3), ["OBF-PC1", "OBF-PC2", "OBF-PC3"])
    ax.set_yticks(range(len(FEATURES10)), [FEATURE_LABELS[f] for f in FEATURES10])
    for (i, j), val in np.ndenumerate(mat):
        if abs(val) >= 0.30:
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("OBF-only PCA loadings")
    style_ax(ax)
    ax.text(0.99, 1.02, f"Var: {obf_data.explained[0]:.3f}, {obf_data.explained[1]:.3f}, {obf_data.explained[2]:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)


def plot_eta_summary(ax: plt.Axes, obf_data: OBFData) -> None:
    df = obf_data.obf_anova.copy()
    cols = [PC_COLORS["PC1"], PC_COLORS["PC2"], PC_COLORS["PC3"]]
    ax.bar(df["pc"], df["eta2"], color=cols, width=0.7)
    for i, row in df.iterrows():
        ax.text(i, row["eta2"] + 0.01, f"{row['eta2']:.3f}\n{p_fmt(row['p'])}", ha="center", va="bottom", fontsize=6)
    ax.set_ylim(0, max(df["eta2"]) + 0.08)
    ax.set_ylabel("η²")
    ax.set_title("Clinical enrichment of OBF PCs")
    style_ax(ax, grid_y=True)


def plot_obf_global_heatmap(ax: plt.Axes, mri_data: MRIData) -> None:
    plot_global_heatmap(
        ax,
        mri_data.obf_global,
        ["OBF_PC1_z", "OBF_PC2_z", "OBF_PC3_z"],
        ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"],
        "OBF-derived PCs in pooled MRI",
    )


def clean_roi_label(col: str) -> str:
    return (
        col.replace("lh_aparc_pial__", "L ")
        .replace("rh_aparc_pial__", "R ")
        .replace("__MeanCurv", "")
        .replace("__ThickAvg", "")
        .replace("__GrayVol", "")
        .replace("_", " ")
    )


def plot_npj_roi_panel(ax: plt.Axes, nh_roi: pd.DataFrame) -> None:
    main = nh_roi[(nh_roi["predictor"] == "NH_PC1") & (nh_roi["family"] == "MeanCurv")].sort_values("q").head(10)
    colors = ["#4c78a8" if q < 0.05 else "#bdbdbd" for q in main["q"]]
    ax.barh(np.arange(len(main)), main["beta"], color=colors)
    ax.set_yticks(np.arange(len(main)), [clean_roi_label(r) for r in main["roi"]])
    ax.invert_yaxis()
    ax.set_xlabel("β")
    ax.set_title("NPJ ROI localization of NH-PC1 → MeanCurv")
    style_ax(ax)
    ax.text(0.98, 0.02, "16 / 68 parcels FDR-significant", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)


def plot_clinical_metric_panel(ax_left: plt.Axes, ax_right: plt.Axes, mri_data: MRIData) -> None:
    # left: top group separators
    obf = pd.read_csv(OBF)
    sub = obf[obf["cohort"].isin(["control", "depression", "adhd"])].copy()
    rows = []
    for feat in TOP3GROUP_METRICS:
        if feat not in sub.columns:
            continue
        groups = [sub.loc[sub["cohort"] == c, feat].dropna().to_numpy(float) for c in ["control", "depression", "adhd"]]
        if min(len(g) for g in groups) < 3:
            continue
        f_stat, p_val = stats.f_oneway(*groups)
        grand = np.concatenate(groups)
        gm = grand.mean()
        ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
        sst = ((grand - gm) ** 2).sum()
        rows.append({"feature": feat, "eta2": ssb / sst, "p": p_val})
    top = pd.DataFrame(rows).sort_values("eta2", ascending=False).head(7)
    top["q"] = bh_q(top["p"])
    ax_left.barh(np.arange(len(top)), top["eta2"], color="#777777")
    ax_left.set_yticks(np.arange(len(top)), [FEATURE_LABELS.get(f, f) for f in top["feature"]])
    ax_left.invert_yaxis()
    ax_left.set_xlabel("η²")
    ax_left.set_title("Control vs depression vs ADHD\nmovement-feature separators")
    style_ax(ax_left)

    # right: only significant MRI ROI follow-up
    sig = mri_data.metric_roi[mri_data.metric_roi["q"] < 0.05].copy()
    if sig.empty:
        ax_right.axis("off")
        ax_right.text(0.0, 0.8, "No FDR-significant\nMRI follow-up hits", fontsize=8)
    else:
        sig["label"] = sig["metric"].map(FEATURE_LABELS).fillna(sig["metric"]) + "\n" + sig["roi"].map(clean_roi_label)
        sig = sig.sort_values("q")
        ax_right.scatter(sig["beta"], np.arange(len(sig)), s=36, color=[OUTCOME_COLORS["ThickAvg"]] * len(sig))
        ax_right.axvline(0, color="#999999", linewidth=0.8)
        ax_right.set_yticks(np.arange(len(sig)), sig["label"])
        ax_right.set_xlabel("β")
        ax_right.set_title("Limited ROI structural carryover")
        style_ax(ax_right)
        ax_right.text(0.98, 0.02, "No FDR-significant\nMeanCurv or GrayVol hits", transform=ax_right.transAxes, ha="right", va="bottom", fontsize=7)


def figure3(obf_data: OBFData, mri_data: MRIData) -> None:
    fig = plt.figure(figsize=(7.2, 9.0), constrained_layout=False)
    gs = gridspec.GridSpec(4, 4, figure=fig, height_ratios=[1.0, 1.0, 1.1, 1.2], width_ratios=[1.15, 1.0, 1.0, 1.2], hspace=0.85, wspace=0.85)
    axA = fig.add_subplot(gs[0, :2])
    axB = fig.add_subplot(gs[0, 2])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    axE = fig.add_subplot(gs[1, 2])
    axF = fig.add_subplot(gs[2, :2])
    axG = fig.add_subplot(gs[2:, 2])
    subH = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2:, 3], wspace=0.45)
    axH1 = fig.add_subplot(subH[0, 0])
    axH2 = fig.add_subplot(subH[0, 1])

    plot_obf_loadings(axA, obf_data)
    add_panel_label(axA, "A")
    plot_eta_summary(axB, obf_data)
    add_panel_label(axB, "B")

    stats_map = {
        "OBF_PC1": "F = 0.69, p = 0.601, η² = 0.017",
        "OBF_PC2": "F = 6.87, p = 4.0e-5, η² = 0.149",
        "OBF_PC3": "F = 6.07, p = 1.4e-4, η² = 0.134",
    }
    plot_group_box(axC, obf_data.obf_scores, "OBF_PC1", "Fig. 3C  OBF-PC1", stats_map["OBF_PC1"], "Score")
    add_panel_label(axC, "C")
    plot_group_box(axD, obf_data.obf_scores, "OBF_PC2", "Fig. 3D  OBF-PC2", stats_map["OBF_PC2"])
    axD.text(0.99, 0.02, "ADHD vs control: p = 0.0108\nSCZ vs control: p = 0.0146", transform=axD.transAxes, ha="right", va="bottom", fontsize=6)
    add_panel_label(axD, "D")
    plot_group_box(axE, obf_data.obf_scores, "OBF_PC3", "Fig. 3E  OBF-PC3", stats_map["OBF_PC3"])
    axE.text(0.99, 0.02, "SCZ vs control:\np = 0.00021, d = 1.13", transform=axE.transAxes, ha="right", va="bottom", fontsize=6)
    add_panel_label(axE, "E")

    plot_obf_global_heatmap(axF, mri_data)
    axF.text(0.98, -0.12, "Only OBF-PC1 shows a nominal MeanCurv signal;\nclinically enriched OBF-PC2/3 do not carry strong structural coupling.", transform=axF.transAxes, ha="right", va="top", fontsize=6)
    add_panel_label(axF, "F")

    plot_npj_roi_panel(axG, mri_data.nh_roi_npj)
    axG.text(0.01, -0.16, "Inset finding: NH-PC3 → GrayVol\n2 / 68 parcels (bilateral frontal pole)", transform=axG.transAxes, ha="left", va="top", fontsize=6)
    add_panel_label(axG, "G")

    plot_clinical_metric_panel(axH1, axH2, mri_data)
    add_panel_label(axH1, "H")

    fig.suptitle("Figure 3. Clinical enrichment and neuroanatomical coupling dissociate across the actigraphy manifold", fontsize=11, fontweight="bold", y=0.995)
    save_figure(fig, "figure3_dissociation_mechanism")


def figure3(obf_data: OBFData, mri_data: MRIData) -> None:
    def add_panel_label_f3(ax: plt.Axes, label: str) -> None:
        ax.text(
            -0.13,
            1.12,
            label,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
            ha="left",
            clip_on=False,
        )

    def title_f3(ax: plt.Axes, text: str) -> None:
        ax.set_title(text, fontsize=10, fontweight="bold", pad=14)

    def add_matrix_grid(ax: plt.Axes, nrows: int, ncols: int) -> None:
        ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
        ax.grid(which="minor", color="#4a4a4a", linestyle="-", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)

    def style_f3(ax: plt.Axes, grid_y: bool = False) -> None:
        style_ax(ax, grid_y=grid_y)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)

    cohort_order = ["control", "adhd", "clinical", "depression", "schizophrenia"]
    cohort_short = ["Ctrl", "ADHD", "Clin", "Dep", "SCZ"]
    short_features = {
        "relative_amplitude": "RA",
        "interdaily_stability": "IS",
        "lag24_autocorr": "24h AC",
        "l5_mean": "L5",
        "nighttime_mean": "Night",
        "daytime_mean": "Day",
        "active_hour_value": "Active hr",
        "day_night_ratio": "D/N ratio",
        "hourly_entropy": "Entropy",
        "quietest_hour_value": "Quiet hr",
    }

    fig = plt.figure(figsize=(11.4, 10.2), dpi=600, facecolor="white")
    gs = gridspec.GridSpec(
        4,
        12,
        figure=fig,
        left=0.08,
        right=0.98,
        top=0.92,
        bottom=0.07,
        wspace=1.32,
        hspace=1.20,
    )
    axA = fig.add_subplot(gs[0, 0:7])
    axB = fig.add_subplot(gs[0, 8:12])
    axC = fig.add_subplot(gs[1, 0:3])
    axD = fig.add_subplot(gs[1, 4:7])
    axE = fig.add_subplot(gs[1, 8:11])
    axF = fig.add_subplot(gs[2, 0:4])
    axG = fig.add_subplot(gs[2, 6:12])
    subH = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[3, 0:12], width_ratios=[1.05, 0.82], wspace=0.92)
    axHleft = fig.add_subplot(subH[0, 0])
    axHright = fig.add_subplot(subH[0, 1])

    # Panel A
    title_f3(axA, "OBF-only PCA loadings")
    add_panel_label_f3(axA, "A")
    load = obf_data.loadings.loc[FEATURES10, ["OBF_PC1", "OBF_PC2", "OBF_PC3"]].copy()
    load.index = [short_features[f] for f in load.index]
    load.columns = ["OBF-PC1", "OBF-PC2", "OBF-PC3"]
    imA = axA.imshow(load.to_numpy(), cmap="coolwarm", vmin=-0.7, vmax=0.7, aspect="auto")
    axA.set_xticks(range(3), list(load.columns))
    axA.set_yticks(range(len(load.index)), list(load.index))
    for (i, j), val in np.ndenumerate(load.to_numpy()):
        if abs(val) >= 0.32:
            axA.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    style_f3(axA)
    add_matrix_grid(axA, load.shape[0], load.shape[1])
    axA.text(0.0, 1.04, "Variance explained: 0.484, 0.279, 0.085", transform=axA.transAxes, ha="left", va="bottom", fontsize=7)
    cbarA = fig.colorbar(imA, ax=axA, fraction=0.02, pad=0.015)
    cbarA.ax.tick_params(labelsize=7)

    # Panel B
    title_f3(axB, "Clinical enrichment")
    add_panel_label_f3(axB, "B")
    enrich = pd.DataFrame(
        {
            "pc": ["OBF-PC1", "OBF-PC2", "OBF-PC3"],
            "eta": [0.017221, 0.148886, 0.133996],
            "p": [0.601443, 0.000040, 0.000143],
        }
    )
    colors_b = [PC_COLORS["PC1"], PC_COLORS["PC2"], PC_COLORS["PC3"]]
    axB.bar(enrich["pc"], enrich["eta"], color=colors_b, width=0.68)
    for i, row in enrich.iterrows():
        ptxt = f"p={row['p']:.3f}" if row["p"] >= 1e-3 else f"p={row['p']:.1e}"
        axB.text(i, row["eta"] + 0.006, f"η={row['eta']:.3f}\n{ptxt}", ha="center", va="bottom", fontsize=6.8)
    axB.set_ylim(0, 0.20)
    axB.set_ylabel("η", fontsize=8)
    style_f3(axB, grid_y=True)

    # Panels C/D/E
    stat_boxes = {
        "OBF_PC1": "F = 0.69, p = 0.601, η = 0.017",
        "OBF_PC2": "F = 6.87, p = 4.0e-5, η = 0.149",
        "OBF_PC3": "F = 6.07, p = 1.4e-4, η = 0.134",
    }

    def plot_obf_pc(ax: plt.Axes, value_col: str, title: str, stat_text: str, extra: str | None = None, ylabel: str = "") -> None:
        title_f3(ax, title)
        data = [obf_data.obf_scores.loc[obf_data.obf_scores["cohort"] == c, value_col].dropna().to_numpy(float) for c in cohort_order]
        bp = ax.boxplot(data, positions=np.arange(len(cohort_order)), widths=0.55, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], [COHORT_COLORS[c] for c in cohort_order]):
            patch.set(facecolor=mpl.colors.to_rgba(c, 0.24), edgecolor=c, linewidth=1.0)
        for med in bp["medians"]:
            med.set(color="#333333", linewidth=1.0)
        rng = np.random.default_rng(42)
        for i, (c, vals) in enumerate(zip(cohort_order, data)):
            jitter = rng.normal(0, 0.05, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=7, alpha=0.22, color=COHORT_COLORS[c], edgecolor="none")
        ax.set_xticks(np.arange(len(cohort_order)), cohort_short, rotation=30, ha="right")
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=8)
        style_f3(ax)
        ax.text(
            0.03,
            0.97,
            stat_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.82), edgecolor="none"),
        )
        if extra:
            ax.text(
                0.97,
                0.05,
                extra,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
                bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.82), edgecolor="none"),
            )

    plot_obf_pc(axC, "OBF_PC1", "OBF-PC1", stat_boxes["OBF_PC1"], ylabel="Score")
    add_panel_label_f3(axC, "C")
    plot_obf_pc(axD, "OBF_PC2", "OBF-PC2", stat_boxes["OBF_PC2"], extra="ADHD vs Ctrl: p=0.0108, d=-0.597\nSCZ vs Ctrl: p=0.0146, d=0.674")
    add_panel_label_f3(axD, "D")
    plot_obf_pc(axE, "OBF_PC3", "OBF-PC3", stat_boxes["OBF_PC3"], extra="SCZ vs Ctrl: p=0.000211, d=1.132")
    add_panel_label_f3(axE, "E")

    # Panel F
    title_f3(axF, "OBF-derived PCs in pooled MRI")
    add_panel_label_f3(axF, "F")
    rows_f = ["OBF_PC1_z", "OBF_PC2_z", "OBF_PC3_z"]
    cols_f = ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"]
    matF = np.zeros((3, 4))
    annF = [["ns" for _ in cols_f] for _ in rows_f]
    for i, pred in enumerate(rows_f):
        for j, out in enumerate(cols_f):
            hit = mri_data.obf_global[(mri_data.obf_global["predictor"] == pred) & (mri_data.obf_global["outcome"] == out)]
            if hit.empty:
                continue
            row = hit.iloc[0]
            if np.isfinite(row["beta"]):
                matF[i, j] = row["beta"]
            if pred == "OBF_PC1_z" and out == "global_MeanCurv":
                annF[i][j] = "β=0.236\np=0.0236\nq=0.283"
            elif pred == "OBF_PC2_z" and out == "global_MeanCurv":
                annF[i][j] = "p=0.068"
            elif pred == "OBF_PC3_z" and out == "global_ThickAvg":
                annF[i][j] = "p=0.110"
            else:
                annF[i][j] = "ns"
    imF = axF.imshow(matF, cmap="PuOr", vmin=-0.32, vmax=0.32, aspect="auto")
    axF.set_xticks(range(4), ["MeanCurv", "ThickAvg", "GrayVol", "GrayFrac"])
    axF.set_yticks(range(3), ["OBF-PC1", "OBF-PC2", "OBF-PC3"])
    for i in range(3):
        for j in range(4):
            axF.text(j, i, annF[i][j], ha="center", va="center", fontsize=7)
    style_f3(axF)
    add_matrix_grid(axF, matF.shape[0], matF.shape[1])
    cbarF = fig.colorbar(imF, ax=axF, fraction=0.028, pad=0.02)
    cbarF.ax.tick_params(labelsize=7)
    axF.text(0.02, -0.33, "Clinical OBF-PC2/3 show weak structural carryover.", transform=axF.transAxes, ha="left", va="top", fontsize=7)

    # Panel G
    title_f3(axG, "NPJ ROI localization of NH-PC1 → MeanCurv")
    add_panel_label_f3(axG, "G")
    roi_main = mri_data.nh_roi_npj[(mri_data.nh_roi_npj["predictor"] == "NH_PC1") & (mri_data.nh_roi_npj["family"] == "MeanCurv")].copy()
    roi_main = roi_main.sort_values(["beta", "q"], ascending=[True, True]).head(5)
    def roi_short(name: str) -> str:
        cleaned = (
            name.replace("lh_aparc_pial__", "L ")
            .replace("rh_aparc_pial__", "R ")
            .replace("__MeanCurv", "")
            .replace("_", " ")
        )
        replacements = {
            "superiorfrontal": "sup front",
            "supramarginal": "supramarg",
            "isthmuscingulate": "isthm cing",
            "rostralmiddlefrontal": "rost mid fr",
            "caudalmiddlefrontal": "caud mid fr",
            "parsorbitalis": "pars orb",
            "postcentral": "postcent",
            "precentral": "precent",
            "middletemporal": "mid temp",
            "pericalcarine": "pericalc",
        }
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        return cleaned
    ypos = np.arange(len(roi_main))
    colors_g = ["#4c78a8" if q < 0.05 else "#bdbdbd" for q in roi_main["q"]]
    axG.barh(ypos, roi_main["beta"], color=colors_g)
    axG.axvline(0, color="#999999", linewidth=0.8)
    axG.set_yticks(ypos, [roi_short(r) for r in roi_main["roi"]])
    axG.invert_yaxis()
    axG.set_xlabel("β", fontsize=8)
    style_f3(axG)
    axG.tick_params(axis="y", labelsize=5.8, pad=0)
    axG.text(0.98, 0.04, "16 / 68 FDR-significant", transform=axG.transAxes, ha="right", va="bottom", fontsize=7)
    axG.text(0.02, -0.33, "Inset: NH-PC3–GrayVol, 2/68 frontal pole parcels", transform=axG.transAxes, ha="left", va="top", fontsize=6.5)

    # Panel H
    title_f3(axHleft, "Control vs depression vs ADHD")
    add_panel_label_f3(axHleft, "H")
    clinical_sep = pd.DataFrame(
        {
            "feature": [
                "Daily total CV",
                "Daily mean CV",
                "Transition rate",
                "IS",
                "Longest inactive bout",
                "Active-value consistency",
                "Median activity",
            ],
            "eta": [0.281316, 0.276664, 0.249324, 0.209740, 0.204890, 0.200688, 0.188196],
            "q": ["3e-6", "3e-6", "1e-5", "9.4e-5", "1.1e-4", "1.1e-4", "2.0e-4"],
        }
    )
    yp = np.arange(len(clinical_sep))
    axHleft.barh(yp, clinical_sep["eta"], color="#b7c9e2")
    axHleft.set_yticks(yp, clinical_sep["feature"])
    axHleft.invert_yaxis()
    axHleft.set_xlabel("η", fontsize=8)
    style_f3(axHleft)
    for i in range(3):
        axHleft.text(clinical_sep["eta"].iloc[i] + 0.005, i, f"q={clinical_sep['q'].iloc[i]}", va="center", fontsize=7)
    title_f3(axHright, "MRI ROI carryover")
    carry = pd.DataFrame(
        {
            "label": [
                "Daytime mean\nL paracentral",
                "M10 mean\nL pars opercularis",
                "M10 mean\nL paracentral",
            ],
            "beta": [0.390924, 0.351353, 0.349788],
            "q": [0.018094, 0.039336, 0.039336],
        }
    )
    yp2 = np.arange(len(carry))
    axHright.scatter(carry["beta"], yp2, s=42, color=OUTCOME_COLORS["ThickAvg"])
    axHright.set_yticks(yp2, carry["label"])
    axHright.invert_yaxis()
    axHright.set_xlim(0.25, 0.45)
    axHright.set_xlabel("β", fontsize=8)
    style_f3(axHright)
    for i, row in carry.iterrows():
        axHright.text(row["beta"] + 0.006, i, f"q={row['q']:.3f}", va="center", fontsize=7)
    axHright.text(0.0, -0.18, "No FDR-significant MeanCurv or GrayVol hits", transform=axHright.transAxes, ha="left", va="top", fontsize=7)

    fig.text(0.075, 0.225, "Clinical movement separators show limited structural carryover", fontsize=10, fontweight="bold")
    fig.suptitle(
        "Figure 3. Clinical enrichment and neuroanatomical coupling dissociate across the actigraphy manifold",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    for ax in [axA, axB, axC, axD, axE, axF, axG, axHleft, axHright]:
        assert not ax.get_title().startswith("Fig.")
    fig.canvas.draw()
    save_figure(fig, "figure3_dissociation_mechanism")


def figure3(obf_data: OBFData, mri_data: MRIData) -> None:
    def add_panel_label_f3(ax: plt.Axes, label: str) -> None:
        ax.text(
            -0.13,
            1.12,
            label,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            va="top",
            ha="left",
            clip_on=False,
        )

    def title_f3(ax: plt.Axes, text: str) -> None:
        ax.set_title(text, fontsize=10, fontweight="bold", pad=14)

    def add_matrix_grid_f3(ax: plt.Axes, nrows: int, ncols: int) -> None:
        ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
        ax.grid(which="minor", color="#4a4a4a", linestyle="-", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)

    def style_f3(ax: plt.Axes, grid_y: bool = False) -> None:
        style_ax(ax, grid_y=grid_y)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)

    cohort_order = ["control", "adhd", "clinical", "depression", "schizophrenia"]
    cohort_short = ["Ctrl", "ADHD", "Clin", "Dep", "SCZ"]
    short_features = {
        "relative_amplitude": "RA",
        "interdaily_stability": "IS",
        "lag24_autocorr": "24h AC",
        "l5_mean": "L5",
        "nighttime_mean": "Night",
        "daytime_mean": "Day",
        "active_hour_value": "Active hr",
        "day_night_ratio": "D/N ratio",
        "hourly_entropy": "Entropy",
        "quietest_hour_value": "Quiet hr",
    }

    fig = plt.figure(figsize=(11.4, 8.6), dpi=600, facecolor="white")
    gs = gridspec.GridSpec(
        3,
        12,
        figure=fig,
        left=0.09,
        right=0.975,
        top=0.92,
        bottom=0.07,
        wspace=2.15,
        hspace=0.88,
    )
    axA = fig.add_subplot(gs[0, 0:3])
    axB = fig.add_subplot(gs[0, 4:7])
    axC = fig.add_subplot(gs[0, 8:11])
    axD = fig.add_subplot(gs[1, 0:4])
    axE = fig.add_subplot(gs[1, 4:8])
    axF = fig.add_subplot(gs[1, 8:12])
    axG = fig.add_subplot(gs[2, 0:5])
    axH = fig.add_subplot(gs[2, 6:12])

    # Panel A: OBF-only loadings
    title_f3(axA, "OBF-only PCA loadings")
    add_panel_label_f3(axA, "A")
    load = obf_data.loadings.loc[FEATURES10, ["OBF_PC1", "OBF_PC2", "OBF_PC3"]].copy()
    load.index = [short_features[f] for f in load.index]
    load.columns = ["OBF-PC1", "OBF-PC2", "OBF-PC3"]
    imA = axA.imshow(load.to_numpy(), cmap="coolwarm", vmin=-0.7, vmax=0.7, aspect="auto")
    axA.set_xticks(range(3), list(load.columns))
    axA.set_yticks(range(len(load.index)), list(load.index))
    for (i, j), val in np.ndenumerate(load.to_numpy()):
        if abs(val) >= 0.32:
            axA.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    style_f3(axA)
    add_matrix_grid_f3(axA, load.shape[0], load.shape[1])
    axA.text(0.0, 1.04, "Variance explained: 0.484, 0.279, 0.085", transform=axA.transAxes, ha="left", va="bottom", fontsize=7)
    cbarA = fig.colorbar(imA, ax=axA, fraction=0.02, pad=0.015)
    cbarA.ax.tick_params(labelsize=7)

    # Panel B: NHANES vs OBF loading similarity
    title_f3(axB, "NHANES vs OBF loading similarity")
    add_panel_label_f3(axB, "B")
    nh = pd.read_csv(NHANES)
    islag = pd.read_csv(IS_LAG24)
    nh["SEQN"] = pd.to_numeric(nh["SEQN"], errors="coerce")
    islag["SEQN"] = pd.to_numeric(islag["SEQN"], errors="coerce")
    nh = nh.merge(islag, on="SEQN", how="left").dropna(subset=FEATURES10).copy()
    nh_scaler = StandardScaler().fit(nh[FEATURES10])
    nh_pca = PCA(n_components=3, random_state=42).fit(nh_scaler.transform(nh[FEATURES10]))
    nh_load = pd.DataFrame(nh_pca.components_.T, index=FEATURES10, columns=["NH-PC1", "NH-PC2", "NH-PC3"])
    if not (nh_load.loc["l5_mean", "NH-PC1"] > 0 and nh_load.loc["relative_amplitude", "NH-PC1"] < 0):
        nh_pca.components_[0] *= -1
    nh_load = pd.DataFrame(nh_pca.components_.T, index=FEATURES10, columns=["NH-PC1", "NH-PC2", "NH-PC3"])
    if not (nh_load.loc["daytime_mean", "NH-PC2"] > 0 and nh_load.loc["interdaily_stability", "NH-PC2"] > 0):
        nh_pca.components_[1] *= -1
    nh_load = pd.DataFrame(nh_pca.components_.T, index=FEATURES10, columns=["NH-PC1", "NH-PC2", "NH-PC3"])
    if nh_load.loc["day_night_ratio", "NH-PC3"] < 0:
        nh_pca.components_[2] *= -1
    nh_load = pd.DataFrame(nh_pca.components_.T, index=FEATURES10, columns=["NH-PC1", "NH-PC2", "NH-PC3"])
    obf_load = obf_data.loadings.loc[FEATURES10, ["OBF_PC1", "OBF_PC2", "OBF_PC3"]].copy()
    obf_load.columns = ["OBF-PC1", "OBF-PC2", "OBF-PC3"]
    sim = pd.DataFrame(index=nh_load.columns, columns=obf_load.columns, dtype=float)
    for a in nh_load.columns:
        for b in obf_load.columns:
            sim.loc[a, b] = float(np.corrcoef(nh_load[a], obf_load[b])[0, 1])
    imB = axB.imshow(sim.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    axB.set_xticks(range(3), list(sim.columns))
    axB.set_yticks(range(3), list(sim.index))
    for (i, j), val in np.ndenumerate(sim.to_numpy()):
        axB.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    style_f3(axB)
    add_matrix_grid_f3(axB, 3, 3)
    cbarB = fig.colorbar(imB, ax=axB, fraction=0.05, pad=0.03)
    cbarB.ax.tick_params(labelsize=7)

    # Panel C: paired enrichment
    title_f3(axC, "Clinical enrichment of projected and OBF axes")
    add_panel_label_f3(axC, "C")
    nh_eta = obf_data.nh_anova.set_index("pc").reindex(["NH_PC1", "NH_PC2", "NH_PC3"])[["eta2", "p"]]
    obf_eta = obf_data.obf_anova.set_index("pc").reindex(["OBF_PC1", "OBF_PC2", "OBF_PC3"])[["eta2", "p"]]
    xpos = np.arange(3)
    width = 0.33
    axC.bar(xpos - width / 2, nh_eta["eta2"].to_numpy(), width=width, color="#d0d0d0", edgecolor="#666666", label="NH projection")
    axC.bar(xpos + width / 2, obf_eta["eta2"].to_numpy(), width=width, color="#5b8cc0", edgecolor="#3f668f", label="OBF PCA")
    axC.set_xticks(xpos, ["PC1", "PC2", "PC3"])
    axC.set_ylabel("η")
    axC.set_ylim(0, 0.20)
    style_f3(axC, grid_y=True)
    axC.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.2)
    for i in range(3):
        p_nh = float(nh_eta.iloc[i]["p"])
        p_obf = float(obf_eta.iloc[i]["p"])
        t_nh = f"p={p_nh:.3f}" if p_nh >= 1e-3 else f"p={p_nh:.1e}"
        t_obf = f"p={p_obf:.3f}" if p_obf >= 1e-3 else f"p={p_obf:.1e}"
        axC.text(xpos[i] - width / 2, float(nh_eta.iloc[i]["eta2"]) + 0.004, t_nh, ha="center", va="bottom", fontsize=6.2, rotation=90)
        axC.text(xpos[i] + width / 2, float(obf_eta.iloc[i]["eta2"]) + 0.004, t_obf, ha="center", va="bottom", fontsize=6.2, rotation=90)

    stat_boxes = {
        "OBF_PC1": "F = 0.69, p = 0.601, η = 0.017",
        "OBF_PC2": "F = 6.87, p = 4.0e-5, η = 0.149",
        "OBF_PC3": "F = 6.07, p = 1.4e-4, η = 0.134",
    }

    def plot_obf_pc(ax: plt.Axes, value_col: str, title: str, stat_text: str, extra: str | None = None, ylabel: str = "") -> None:
        title_f3(ax, title)
        data = [obf_data.obf_scores.loc[obf_data.obf_scores["cohort"] == c, value_col].dropna().to_numpy(float) for c in cohort_order]
        bp = ax.boxplot(data, positions=np.arange(len(cohort_order)), widths=0.55, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], [COHORT_COLORS[c] for c in cohort_order]):
            patch.set(facecolor=mpl.colors.to_rgba(c, 0.24), edgecolor=c, linewidth=1.0)
        for med in bp["medians"]:
            med.set(color="#333333", linewidth=1.0)
        rng = np.random.default_rng(42)
        for i, (c, vals) in enumerate(zip(cohort_order, data)):
            jitter = rng.normal(0, 0.05, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=7, alpha=0.22, color=COHORT_COLORS[c], edgecolor="none")
        ax.set_xticks(np.arange(len(cohort_order)), cohort_short, rotation=30, ha="right")
        if ylabel:
            ax.set_ylabel(ylabel)
        style_f3(ax)
        ax.text(
            0.03,
            0.97,
            stat_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.82), edgecolor="none"),
        )
        if extra:
            ax.text(
                0.97,
                0.05,
                extra,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
                bbox=dict(boxstyle="round,pad=0.2", facecolor=(1, 1, 1, 0.82), edgecolor="none"),
            )

    title_f3(axD, "OBF-PC1")
    plot_obf_pc(axD, "OBF_PC1", "OBF-PC1", stat_boxes["OBF_PC1"], ylabel="Score")
    add_panel_label_f3(axD, "D")
    plot_obf_pc(axE, "OBF_PC2", "OBF-PC2", stat_boxes["OBF_PC2"], extra="ADHD vs Ctrl: p=0.0108, d=-0.597\nSCZ vs Ctrl: p=0.0146, d=0.674")
    add_panel_label_f3(axE, "E")
    plot_obf_pc(axF, "OBF_PC3", "OBF-PC3", stat_boxes["OBF_PC3"], extra="SCZ vs Ctrl: p=0.000211, d=1.132")
    add_panel_label_f3(axF, "F")

    # Panel G: global MRI matrix
    title_f3(axG, "OBF-derived PCs in pooled MRI")
    add_panel_label_f3(axG, "G")
    rows_g = ["OBF_PC1_z", "OBF_PC2_z", "OBF_PC3_z"]
    cols_g = ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"]
    matG = np.zeros((3, 4))
    annG = [["ns" for _ in cols_g] for _ in rows_g]
    for i, pred in enumerate(rows_g):
        for j, out in enumerate(cols_g):
            hit = mri_data.obf_global[(mri_data.obf_global["predictor"] == pred) & (mri_data.obf_global["outcome"] == out)]
            if hit.empty:
                continue
            row = hit.iloc[0]
            if np.isfinite(row["beta"]):
                matG[i, j] = float(row["beta"])
            if pred == "OBF_PC1_z" and out == "global_MeanCurv":
                annG[i][j] = "β=0.236\np=0.0236\nq=0.283"
            elif pred == "OBF_PC2_z" and out == "global_MeanCurv":
                annG[i][j] = "p=0.068"
            elif pred == "OBF_PC3_z" and out == "global_ThickAvg":
                annG[i][j] = "p=0.110"
            else:
                annG[i][j] = "ns"
    imG = axG.imshow(matG, cmap="PuOr", vmin=-0.32, vmax=0.32, aspect="auto")
    axG.set_xticks(range(4), ["MeanCurv", "ThickAvg", "GrayVol", "GrayFrac"])
    axG.set_yticks(range(3), ["OBF-PC1", "OBF-PC2", "OBF-PC3"])
    for i in range(3):
        for j in range(4):
            axG.text(j, i, annG[i][j], ha="center", va="center", fontsize=7)
    style_f3(axG)
    add_matrix_grid_f3(axG, 3, 4)
    cbarG = fig.colorbar(imG, ax=axG, fraction=0.03, pad=0.02)
    cbarG.ax.tick_params(labelsize=7)
    axG.text(0.02, -0.28, "Only OBF-PC1 shows a nominal MeanCurv signal.", transform=axG.transAxes, ha="left", va="top", fontsize=7)

    # pooled ROI partial R^2 for OBF PCs
    roi = pd.read_csv(ROI_MERGED)
    roi_cols = ["dataset", "subject"] + [
        c for c in roi.columns if "__MeanCurv" in c or "__ThickAvg" in c or ("__GrayVol" in c and not c.startswith("global_"))
    ]
    pooled_roi = mri_data.df[["dataset", "subject", "age_z", "male", "BrainSegVol_z", "OBF_PC1_z", "OBF_PC2_z", "OBF_PC3_z"]].merge(
        roi[roi_cols], on=["dataset", "subject"], how="inner"
    )
    roi_metric_cols = [c for c in pooled_roi.columns if "__MeanCurv" in c or "__ThickAvg" in c or "__GrayVol" in c]
    for col in roi_metric_cols:
        pooled_roi[f"{col}_z"] = pooled_roi.groupby("dataset")[col].transform(zscore)
    pooled_rows = []
    for fam, roi_list in [
        ("MeanCurv", [c for c in roi_metric_cols if "__MeanCurv" in c]),
        ("ThickAvg", [c for c in roi_metric_cols if "__ThickAvg" in c]),
        ("GrayVol", [c for c in roi_metric_cols if "__GrayVol" in c]),
    ]:
        for pred in ["OBF_PC1_z", "OBF_PC2_z", "OBF_PC3_z"]:
            cov = "age_z + male + C(dataset)"
            if fam == "GrayVol":
                cov += " + BrainSegVol_z"
            for roi_col in roi_list:
                fit = smf.ols(f"{roi_col}_z ~ {pred} + {cov}", data=pooled_roi).fit()
                t = float(fit.tvalues[pred])
                partial_r2 = (t * t) / (t * t + fit.df_resid) if np.isfinite(t) else np.nan
                pooled_rows.append(
                    {
                        "family": fam,
                        "predictor": pred.replace("_z", ""),
                        "roi": roi_col,
                        "beta": float(fit.params[pred]),
                        "p": float(fit.pvalues[pred]),
                        "partial_r2": float(partial_r2),
                    }
                )
    pooled_roi_effects = pd.DataFrame(pooled_rows)

    # Panel H: dissociation scatter
    title_f3(axH, "Clinical enrichment vs global anatomical embedding")
    add_panel_label_f3(axH, "H")
    clinical_eta = obf_data.obf_anova.set_index("pc")["eta2"]
    global_lookup = (
        mri_data.obf_global.assign(
            pc=lambda d: d["predictor"].str.replace("_z", "", regex=False),
            family=lambda d: d["outcome"].replace(
                {
                    "global_MeanCurv": "MeanCurv",
                    "global_ThickAvg": "ThickAvg",
                    "global_GrayVol": "GrayVol",
                }
            ),
        )
        .set_index(["pc", "family"])
    )
    embed_rows = []
    for pred in ["OBF_PC1", "OBF_PC2", "OBF_PC3"]:
        for fam in ["MeanCurv", "ThickAvg", "GrayVol"]:
            global_r = float(global_lookup.loc[(pred, fam), "partial_r"])
            embed_rows.append(
                {
                    "pc": pred,
                    "clinical_eta": float(clinical_eta.loc[pred]),
                    "embed_strength": global_r,
                    "family": fam,
                }
            )
    embed_df = pd.DataFrame(embed_rows)
    fam_colors = {"MeanCurv": OUTCOME_COLORS["MeanCurv"], "ThickAvg": OUTCOME_COLORS["ThickAvg"], "GrayVol": OUTCOME_COLORS["GrayVol"]}
    marker_map = {"OBF_PC1": "o", "OBF_PC2": "s", "OBF_PC3": "^"}
    for _, row in embed_df.iterrows():
        axH.scatter(row["clinical_eta"], row["embed_strength"], s=68, color=fam_colors[row["family"]], marker=marker_map[row["pc"]], edgecolor="black", linewidth=0.7, zorder=3)
    xvals = embed_df["clinical_eta"].to_numpy(float)
    yvals = embed_df["embed_strength"].to_numpy(float)
    corr_r, corr_p = stats.pearsonr(xvals, yvals)
    slope, intercept = np.polyfit(xvals, yvals, 1)
    xx = np.linspace(xvals.min() - 0.002, xvals.max() + 0.002, 100)
    axH.plot(xx, intercept + slope * xx, color="#333333", linestyle="--", linewidth=1.1, zorder=2)
    axH.set_xlabel("Clinical enrichment (eta)")
    axH.set_ylabel("Global partial r")
    style_f3(axH, grid_y=True)
    axH.set_xlim(0, 0.17)
    y_min = float(embed_df["embed_strength"].min())
    y_max = float(embed_df["embed_strength"].max())
    y_pad = max(0.015, 0.12 * max(abs(y_min), abs(y_max)))
    axH.set_ylim(y_min - y_pad, y_max + y_pad)
    legend_handles = [
        mpl.lines.Line2D([], [], marker="o", linestyle="None", markersize=6, markerfacecolor=fam_colors["MeanCurv"], markeredgecolor="black", label="MeanCurv"),
        mpl.lines.Line2D([], [], marker="o", linestyle="None", markersize=6, markerfacecolor=fam_colors["ThickAvg"], markeredgecolor="black", label="ThickAvg"),
        mpl.lines.Line2D([], [], marker="o", linestyle="None", markersize=6, markerfacecolor=fam_colors["GrayVol"], markeredgecolor="black", label="GrayVol"),
        mpl.lines.Line2D([], [], marker=marker_map["OBF_PC1"], linestyle="None", markersize=6, markerfacecolor="white", markeredgecolor="black", label="OBF-PC1"),
        mpl.lines.Line2D([], [], marker=marker_map["OBF_PC2"], linestyle="None", markersize=6, markerfacecolor="white", markeredgecolor="black", label="OBF-PC2"),
        mpl.lines.Line2D([], [], marker=marker_map["OBF_PC3"], linestyle="None", markersize=6, markerfacecolor="white", markeredgecolor="black", label="OBF-PC3"),
    ]
    axH.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=6.2, ncol=2, handletextpad=0.4, columnspacing=0.9, borderpad=0.2)
    axH.text(
        0.03,
        0.08,
        f"r = {corr_r:.3f}\np = {corr_p:.3f}",
        transform=axH.transAxes,
        fontsize=6.5,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    fig.suptitle(
        "Figure 3. Clinical and cortical dissociation across the actigraphy manifold",
        fontsize=15,
        fontweight="bold",
        y=0.994,
    )
    for ax in [axA, axB, axC, axD, axE, axF, axG, axH]:
        assert not ax.get_title().startswith("Fig.")
    fig.canvas.draw()
    save_figure(fig, "figure3_dissociation_mechanism")


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        out = BASE / f"{stem}.{ext}"
        fig.savefig(out, dpi=600 if ext == "png" else None)
    plt.close(fig)


def write_notes(summary_anchor_path: str) -> None:
    text = f"""# Figure Notes and Data Sources

Summary anchor used:

- `{summary_anchor_path}`

If `Pasted markdown.md` was not present in the working directory, the script used:

- `master_results_nhanes_3pc_followups_2026-05-05.md`

## Figure 1

- Panel A: schematic built directly in the script from the shared top-10 actigraphy taxonomy
- Panel B: raw recomputation from `nhanes_pam_merged_subject_table.csv` + `shared10_nhanes_is_lag24.csv`
- Panel C: raw centroids from `nhanes_obf_nhanes_subject_phenotypes.csv` + NHANES feature table
- Panel D: raw NHANES PCA from `nhanes_pam_merged_subject_table.csv` + `shared10_nhanes_is_lag24.csv`
- Panel E: raw NHANES PCA loadings from the same source table
- Panel F: raw NHANES PCA scores with stored phenotype assignments from `nhanes_obf_nhanes_subject_phenotypes.csv`
- Panel G: raw phenotype means in PC space from the same merged NHANES table

## Figure 2

- Panel A: schematic built directly in the script
- Panel B: `nhanes_obf_obf_cohort_by_phenotype_rowprops.csv`
- Panels C-E: raw projection of fixed NHANES PCA into `obf_metric_analysis/subject_metrics.csv`
- Panel F: raw OBF correlations between projected NHANES PC scores and OBF actigraphy features
- Panel G: raw pooled MRI global models from `shared_mri_acc_metrics_subject_table.csv`
- Panel H: raw pooled MRI RA overlap and joint-model comparison from `shared_mri_acc_metrics_subject_table.csv`

## Figure 3

- Panel A: raw OBF-only PCA from `obf_metric_analysis/subject_metrics.csv`
- Panel B: raw OBF cohort omnibus tests on OBF PCs
- Panels C-E: raw OBF PC score distributions by cohort
- Panel F: raw pooled MRI global models for OBF-derived PCs from `shared_mri_acc_metrics_subject_table.csv`
- Panel G: NPJ-only ROI fallback representation using parcel bar plots, built from `shared_mri_acc_metrics_subject_table.csv` merged with `obf_clinical_axis_roi_grayvol_merged.csv`
- Panel H left: raw control/depression/ADHD feature ranking from `obf_metric_analysis/subject_metrics.csv`
- Panel H right: raw pooled MRI ROI follow-up from `obf_clinical_axis_roi_grayvol_merged.csv`

## Fallbacks used

- Surface maps were not required; parcel-level ranked bar plots were used for NPJ ROI localization to keep the figure self-contained and reproducible from available parcel tables.
- Schematic panels (Fig. 1A, Fig. 2A) were drawn directly rather than sourced from data files.

## Primary source files

- `nhanes_actigraphy_associations/nhanes_pam_merged_subject_table.csv`
- `cross_dataset_results/shared10_nhanes_is_lag24.csv`
- `cross_dataset_results/nhanes_obf_nhanes_subject_phenotypes.csv`
- `cross_dataset_results/nhanes_obf_obf_cohort_by_phenotype_rowprops.csv`
- `obf_metric_analysis/subject_metrics.csv`
- `cross_dataset_results/shared_mri_acc_metrics_subject_table.csv`
- `cross_dataset_results/obf_clinical_axis_roi_grayvol_merged.csv`
"""
    OUT_NOTES.write_text(text, encoding="utf-8")


def print_terminal_summary(summary_anchor_path: str) -> None:
    print("Core figures generated.")
    print("")
    print("Summary anchor:")
    print(f"- {summary_anchor_path}")
    print("")
    print("Panel source summary:")
    print("- Figure 1: raw NHANES feature table + stored phenotype assignments; schematic panel drawn directly")
    print("- Figure 2: raw OBF projection and pooled MRI global models; transfer stacked bar from stored row-proportion table")
    print("- Figure 3: raw OBF-only PCA, pooled MRI globals, NPJ ROI parcel bars, and pooled MRI movement-metric ROI follow-up")
    print("")
    print("Fallback representations used:")
    print("- NPJ ROI localization shown as ranked parcel bar plots instead of cortical surface maps")
    print("- Schematic panels built directly in matplotlib")


def main() -> None:
    set_style()
    _, summary_anchor_path = read_summary_anchor()
    nh_data = prepare_nhanes()
    obf_data = prepare_obf(nh_data)
    mri_data = prepare_mri(nh_data, obf_data)
    figure1(nh_data)
    figure2(nh_data, obf_data, mri_data)
    figure3(obf_data, mri_data)
    write_notes(summary_anchor_path)
    print_terminal_summary(summary_anchor_path)


if __name__ == "__main__":
    main()
