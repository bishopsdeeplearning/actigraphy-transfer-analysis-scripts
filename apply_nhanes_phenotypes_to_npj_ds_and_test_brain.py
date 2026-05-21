from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

NPJ_PARQUET_DIR = BASE / "npj_dataset" / "smartwatch_parquets"
DS_PARQUET_DIR = BASE / "ds006131_parquet"
DS_MANIFEST = DS_PARQUET_DIR / "ds006131_page_parquet_manifest.csv"
GLOBAL_BRAIN = OUT_DIR / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"
CENTROIDS = OUT_DIR / "nhanes_obf_phenotype_centroids_z.csv"

MIN_DS_VALID_DAYS = 10
BRAIN_METRICS = ["global_GrayVol", "gray_fraction", "global_ThickAvg", "global_MeanCurv"]
FEATURES = [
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
NPJ_TZ = "America/Toronto"


def natural_key(text: str) -> list[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def zscore_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        sd = s.std(ddof=0)
        out[col] = (s - s.mean()) / sd if np.isfinite(sd) and sd > 0 else np.nan
    return out


def circular_rolling_mean(values: np.ndarray, window: int, mode: str) -> tuple[float, int]:
    doubled = np.concatenate([values, values])
    means = np.array([float(np.mean(doubled[start : start + window])) for start in range(len(values))], dtype=float)
    if mode == "min":
        idx = int(np.argmin(means))
        return float(means[idx]), idx
    idx = int(np.argmax(means))
    return float(means[idx]), idx


def profile_to_features(hourly_profile: pd.Series) -> dict[str, float]:
    hourly_profile = hourly_profile.astype(float).reindex(range(24))
    quietest_hour = int(hourly_profile.idxmin())
    active_hour = int(hourly_profile.idxmax())
    quietest_value = float(hourly_profile.min())
    active_value = float(hourly_profile.max())

    l5_mean, l5_start = circular_rolling_mean(hourly_profile.to_numpy(dtype=float), 5, "min")
    m10_mean, m10_start = circular_rolling_mean(hourly_profile.to_numpy(dtype=float), 10, "max")
    ra = float((m10_mean - l5_mean) / (m10_mean + l5_mean)) if (m10_mean + l5_mean) > 0 else np.nan

    daytime_mean = float(hourly_profile.loc[8:19].mean())
    nighttime_mean = float(pd.concat([hourly_profile.loc[0:5], hourly_profile.loc[22:23]]).mean())
    total = float(hourly_profile.sum())
    if total > 0 and np.isfinite(total):
        hourly_distribution = hourly_profile / total
        hourly_entropy = float(-np.sum(hourly_distribution * np.log(hourly_distribution + 1e-12)) / np.log(24))
    else:
        hourly_entropy = np.nan

    return {
        "quietest_hour_value": quietest_value,
        "quietest_hour_clock": float(quietest_hour),
        "active_hour_value": active_value,
        "active_hour_clock": float(active_hour),
        "active_quiet_amplitude": float(active_value - quietest_value),
        "l5_mean": l5_mean,
        "l5_start_hour": float(l5_start),
        "m10_mean": m10_mean,
        "m10_start_hour": float(m10_start),
        "relative_amplitude": ra,
        "daytime_mean": daytime_mean,
        "nighttime_mean": nighttime_mean,
        "day_night_ratio": float(daytime_mean / (nighttime_mean + 1e-9)),
        "hourly_entropy": hourly_entropy,
    }


def compute_npj_features(parquet_path: Path) -> dict[str, object]:
    subject = parquet_path.name.replace("_raw_watch.parquet", "")
    df = pd.read_parquet(parquet_path, columns=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"])
    for col in ["file_epoch_s", "acc_x", "acc_y", "acc_z"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"]).copy()
    if df.empty:
        return {"dataset": "npj", "subject": subject}

    rec = (
        df.groupby("csv_index", sort=False)
        .agg(
            file_epoch_s=("file_epoch_s", "first"),
            acc_x_std=("acc_x", "std"),
            acc_y_std=("acc_y", "std"),
            acc_z_std=("acc_z", "std"),
        )
        .reset_index()
    )
    rec["activity"] = rec[["acc_x_std", "acc_y_std", "acc_z_std"]].mean(axis=1)
    rec = rec.replace([np.inf, -np.inf], np.nan).dropna(subset=["file_epoch_s", "activity"]).copy()
    dt = pd.to_datetime(rec["file_epoch_s"], unit="s", utc=True).dt.tz_convert(NPJ_TZ)
    rec["hour"] = dt.dt.hour
    hourly_profile = rec.groupby("hour")["activity"].mean().reindex(range(24))
    out = profile_to_features(hourly_profile)
    out.update({"dataset": "npj", "subject": subject, "n_activity_rows": int(len(rec))})
    return out


def compute_ds_features(parquet_path: Path, n_valid_days: float) -> dict[str, object]:
    subject = parquet_path.name.replace("_page_summary.parquet", "")
    df = pd.read_parquet(parquet_path, columns=["clock_hour", "mean_acc_xyz_std", "n_valid_hours", "local_date"])
    df["clock_hour"] = pd.to_numeric(df["clock_hour"], errors="coerce")
    df["mean_acc_xyz_std"] = pd.to_numeric(df["mean_acc_xyz_std"], errors="coerce")
    df["n_valid_hours"] = pd.to_numeric(df["n_valid_hours"], errors="coerce")
    df = df[(df["n_valid_hours"] > 0) & np.isfinite(df["mean_acc_xyz_std"])].copy()
    if df.empty:
        return {"dataset": "ds006131", "subject": subject, "n_valid_days_gt0h": n_valid_days}

    hourly_profile = df.groupby("clock_hour")["mean_acc_xyz_std"].mean().reindex(range(24))
    out = profile_to_features(hourly_profile)
    out.update(
        {
            "dataset": "ds006131",
            "subject": subject,
            "n_valid_days_gt0h": float(n_valid_days),
            "n_valid_dates": int(pd.Series(df["local_date"]).astype(str).nunique()),
            "n_activity_rows": int(len(df)),
        }
    )
    return out


def assign_phenotypes(df: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    z = zscore_frame(df, FEATURES)
    df = df.copy()
    for col in FEATURES:
        df[f"{col}_z"] = z[col]

    centroid_matrix = centroids[FEATURES].to_numpy(dtype=float)
    subj_matrix = z[FEATURES].to_numpy(dtype=float)
    dists = ((subj_matrix[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2)
    labels = dists.argmin(axis=1)

    id_to_name = centroids.set_index("phenotype_id")["phenotype_name"].to_dict()
    df["phenotype_id"] = labels
    df["phenotype_name"] = df["phenotype_id"].map(id_to_name)
    df["nearest_centroid_sqdist"] = dists.min(axis=1)
    return df


def bh(df: pd.DataFrame, p_col: str) -> pd.Series:
    p = pd.to_numeric(df[p_col], errors="coerce")
    out = pd.Series(np.nan, index=df.index, dtype=float)
    mask = p.notna()
    if mask.any():
        out.loc[mask] = multipletests(p.loc[mask], method="fdr_bh")[1]
    return out


def fit_individual_dataset_model(df: pd.DataFrame, metric: str) -> dict[str, object]:
    sub = df[["phenotype_name", "age", "male", metric]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 15 or sub["phenotype_name"].nunique() < 2:
        return {"brain_metric": metric, "n": len(sub)}
    full = smf.ols(f"{metric} ~ C(phenotype_name) + age + male", data=sub).fit()
    reduced = smf.ols(f"{metric} ~ age + male", data=sub).fit()
    cmp = anova_lm(reduced, full)
    p = float(cmp["Pr(>F)"].iloc[1])
    f = float(cmp["F"].iloc[1])
    means = sub.groupby("phenotype_name")[metric].mean().to_dict()
    return {
        "brain_metric": metric,
        "n": int(len(sub)),
        "phenotype_levels": int(sub["phenotype_name"].nunique()),
        "f_stat": f,
        "p_value": p,
        "r2_full": float(full.rsquared),
        "best_group": max(means, key=means.get),
        "worst_group": min(means, key=means.get),
        **{f"mean_{k}": float(v) for k, v in means.items()},
    }


def fit_pooled_model(df: pd.DataFrame, metric: str) -> dict[str, object]:
    sub = df[["dataset", "phenotype_name", "age", "male", metric]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 20 or sub["phenotype_name"].nunique() < 2:
        return {"brain_metric": metric, "n": len(sub)}

    sub["age_z_within_dataset"] = np.nan
    sub[f"{metric}_z_within_dataset"] = np.nan
    for dataset, idx in sub.groupby("dataset").groups.items():
        age_vals = pd.to_numeric(sub.loc[idx, "age"], errors="coerce")
        age_sd = age_vals.std(ddof=0)
        if np.isfinite(age_sd) and age_sd > 0:
            sub.loc[idx, "age_z_within_dataset"] = (age_vals - age_vals.mean()) / age_sd
        metric_vals = pd.to_numeric(sub.loc[idx, metric], errors="coerce")
        metric_sd = metric_vals.std(ddof=0)
        if np.isfinite(metric_sd) and metric_sd > 0:
            sub.loc[idx, f"{metric}_z_within_dataset"] = (metric_vals - metric_vals.mean()) / metric_sd

    sub = sub.dropna(subset=["age_z_within_dataset", f"{metric}_z_within_dataset"]).copy()
    full = smf.ols(f"Q('{metric}_z_within_dataset') ~ C(phenotype_name) + age_z_within_dataset + male + C(dataset)", data=sub).fit()
    reduced = smf.ols(f"Q('{metric}_z_within_dataset') ~ age_z_within_dataset + male + C(dataset)", data=sub).fit()
    cmp = anova_lm(reduced, full)
    p = float(cmp["Pr(>F)"].iloc[1])
    f = float(cmp["F"].iloc[1])
    means = sub.groupby("phenotype_name")[f"{metric}_z_within_dataset"].mean().to_dict()
    return {
        "brain_metric": metric,
        "n": int(len(sub)),
        "phenotype_levels": int(sub["phenotype_name"].nunique()),
        "f_stat": f,
        "p_value": p,
        "r2_full": float(full.rsquared),
        "best_group": max(means, key=means.get),
        "worst_group": min(means, key=means.get),
        **{f"mean_{k}": float(v) for k, v in means.items()},
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    centroids = pd.read_csv(CENTROIDS)
    brain = pd.read_csv(GLOBAL_BRAIN)

    npj_rows = [compute_npj_features(path) for path in sorted(NPJ_PARQUET_DIR.glob("*_raw_watch.parquet"), key=lambda p: natural_key(p.name))]
    npj_feat = assign_phenotypes(pd.DataFrame(npj_rows).dropna(subset=FEATURES), centroids)

    manifest = pd.read_csv(DS_MANIFEST)
    manifest["n_valid_days_gt0h"] = pd.to_numeric(manifest["n_valid_days_gt0h"], errors="coerce")
    ds_rows = []
    for _, row in manifest[manifest["n_valid_days_gt0h"] >= MIN_DS_VALID_DAYS].sort_values("subject", key=lambda s: s.map(natural_key)).iterrows():
        ds_rows.append(compute_ds_features(DS_PARQUET_DIR / f"{row['subject']}_page_summary.parquet", float(row["n_valid_days_gt0h"])))
    ds_feat = assign_phenotypes(pd.DataFrame(ds_rows).dropna(subset=FEATURES), centroids)

    npj_feat.to_csv(OUT_DIR / "nhanes_phenotypes_applied_to_npj.csv", index=False)
    ds_feat.to_csv(OUT_DIR / "nhanes_phenotypes_applied_to_ds006131.csv", index=False)

    all_feat = pd.concat([npj_feat, ds_feat], ignore_index=True)
    merged = brain.merge(all_feat[["dataset", "subject", "phenotype_id", "phenotype_name", "nearest_centroid_sqdist"] + FEATURES], on=["dataset", "subject"], how="inner")
    merged.to_csv(OUT_DIR / "nhanes_phenotypes_applied_to_npj_ds_brain_merged.csv", index=False)

    individual_rows = []
    for dataset_name in ["npj", "ds006131"]:
        sub = merged[merged["dataset"] == dataset_name].copy()
        for metric in BRAIN_METRICS:
            row = fit_individual_dataset_model(sub, metric)
            row["dataset"] = dataset_name
            individual_rows.append(row)
    individual = pd.DataFrame(individual_rows)
    individual["q_value_bh"] = np.nan
    for dataset_name in ["npj", "ds006131"]:
        mask = individual["dataset"] == dataset_name
        individual.loc[mask, "q_value_bh"] = bh(individual.loc[mask].copy(), "p_value").to_numpy()
    individual.to_csv(OUT_DIR / "nhanes_phenotype_brain_differences_individual_datasets.csv", index=False)

    pooled_rows = [fit_pooled_model(merged.copy(), metric) for metric in BRAIN_METRICS]
    pooled = pd.DataFrame(pooled_rows)
    pooled["dataset"] = "pooled"
    pooled["q_value_bh"] = bh(pooled.copy(), "p_value")
    pooled.to_csv(OUT_DIR / "nhanes_phenotype_brain_differences_pooled_zmetrics.csv", index=False)

    count_rows = []
    for dataset_name, df in [("npj", npj_feat), ("ds006131", ds_feat)]:
        counts = df["phenotype_name"].value_counts().sort_index()
        for phenotype_name, n in counts.items():
            count_rows.append({"dataset": dataset_name, "phenotype_name": phenotype_name, "n": int(n)})
    counts_df = pd.DataFrame(count_rows)
    counts_df.to_csv(OUT_DIR / "nhanes_phenotype_npj_ds_counts.csv", index=False)

    lines = []
    lines.append("NHANES-learned phenotypes applied to NPJ and ds006131")
    lines.append("")
    for dataset_name, df in [("npj", npj_feat), ("ds006131", ds_feat)]:
        lines.append(f"{dataset_name} phenotype counts:")
        counts = df["phenotype_name"].value_counts().sort_index()
        for phenotype_name, n in counts.items():
            lines.append(f"  {phenotype_name}: {int(n)}")
        lines.append("")

    lines.append("Individual dataset brain differences (BH-FDR within dataset across 4 global metrics):")
    for dataset_name in ["npj", "ds006131"]:
        lines.append(dataset_name)
        sub = individual[individual["dataset"] == dataset_name].sort_values(["q_value_bh", "p_value"])
        for _, row in sub.iterrows():
            lines.append(
                f"  {row['brain_metric']}: p={row['p_value']:.4g}, q={row['q_value_bh']:.4g}, F={row['f_stat']:.3f}, "
                f"best={row['best_group']}, worst={row['worst_group']}"
            )
        lines.append("")

    lines.append("Pooled within-dataset z-scored brain metrics (BH-FDR across 4 metrics):")
    for _, row in pooled.sort_values(["q_value_bh", "p_value"]).iterrows():
        lines.append(
            f"  {row['brain_metric']}: p={row['p_value']:.4g}, q={row['q_value_bh']:.4g}, F={row['f_stat']:.3f}, "
            f"best={row['best_group']}, worst={row['worst_group']}"
        )

    report_path = OUT_DIR / "nhanes_phenotype_npj_ds_brain_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
