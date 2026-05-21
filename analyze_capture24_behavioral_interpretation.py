from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import f_oneway, spearmanr


BASE = Path(r"C:\shared\acc")
CAPTURE24_PARQUET = BASE / "capture24_parquet"
CAPTURE24_DICT = BASE / "capture24" / "annotation-label-dictionary.csv"
CAPTURE24_META = BASE / "capture24" / "metadata.csv"
RESULTS = BASE / "cross_dataset_results"

CENTROIDS_CSV = RESULTS / "nhanes_obf_phenotype_centroids_z.csv"
LOADINGS_CSV = RESULTS / "hypothesis_nhanes_pca_loadings.csv"

OUT_SUBJECT = RESULTS / "capture24_behavior_subject_table.csv"
OUT_ACTION = RESULTS / "capture24_behavior_action_summary.csv"
OUT_ANOVA = RESULTS / "capture24_behavior_action_anova.csv"
OUT_CORR = RESULTS / "capture24_behavior_action_axis_correlations.csv"
OUT_REPORT = RESULTS / "capture24_behavior_interpretation_report.txt"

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


def bh_fdr(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = np.array(p_values, dtype=float)[order]
    adjusted = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        value = ranked[i] * m / rank
        prev = min(prev, value)
        adjusted[i] = min(prev, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out.tolist()


def circular_rolling_mean(values: np.ndarray, window: int, mode: str) -> tuple[float, int]:
    doubled = np.concatenate([values, values])
    means = np.array([float(np.mean(doubled[start : start + window])) for start in range(24)])
    if mode == "min":
        idx = int(np.argmin(means))
        return float(means[idx]), idx
    idx = int(np.argmax(means))
    return float(means[idx]), idx


def zscore_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        mean = out[col].mean()
        sd = out[col].std(ddof=0)
        out[f"{col}_z"] = 0.0 if sd == 0 or pd.isna(sd) else (out[col] - mean) / sd
    return out


def analyze_subject(parquet_path: Path, label_map: dict[str, str]) -> dict[str, float | str]:
    subject = parquet_path.stem
    pf = pq.ParquetFile(parquet_path)

    hour_sums = np.zeros(24, dtype=np.float64)
    hour_counts = np.zeros(24, dtype=np.int64)
    raw_annotation_counts: Counter[str] = Counter()
    total_rows = 0

    for batch in pf.iter_batches(columns=["time", "x", "y", "z", "annotation"], batch_size=500_000):
        df = batch.to_pandas()
        total_rows += len(df)

        acc = np.sqrt(df["x"].to_numpy(dtype=np.float64) ** 2 + df["y"].to_numpy(dtype=np.float64) ** 2 + df["z"].to_numpy(dtype=np.float64) ** 2)
        enmo = np.maximum(acc - 1.0, 0.0)
        hours = df["time"].dt.hour.to_numpy(dtype=np.int64)

        hour_sums += np.bincount(hours, weights=enmo, minlength=24)
        hour_counts += np.bincount(hours, minlength=24)
        raw_annotation_counts.update(df["annotation"].value_counts().to_dict())

    hourly_profile = hour_sums / np.maximum(hour_counts, 1)

    quietest_hour = int(np.argmin(hourly_profile))
    active_hour = int(np.argmax(hourly_profile))
    quietest_value = float(np.min(hourly_profile))
    active_value = float(np.max(hourly_profile))
    l5_mean, l5_start = circular_rolling_mean(hourly_profile, 5, "min")
    m10_mean, m10_start = circular_rolling_mean(hourly_profile, 10, "max")
    ra = float((m10_mean - l5_mean) / (m10_mean + l5_mean)) if (m10_mean + l5_mean) > 0 else float("nan")

    hourly_distribution = hourly_profile / float(np.sum(hourly_profile))
    hourly_entropy = float(-np.sum(hourly_distribution * np.log(hourly_distribution + 1e-12)) / np.log(24))
    daytime_mean = float(np.mean(hourly_profile[8:20]))
    nighttime_mean = float(np.mean(np.concatenate([hourly_profile[0:6], hourly_profile[22:24]])))
    day_night_ratio = float(daytime_mean / (nighttime_mean + 1e-9))

    specific_counts: Counter[str] = Counter()
    for raw_label, count in raw_annotation_counts.items():
        specific_counts[label_map.get(raw_label, "unknown")] += int(count)

    wake_total = int(total_rows - specific_counts.get("sleep", 0))

    out: dict[str, float | str] = {
        "subject": subject,
        "n_rows": int(total_rows),
        "quietest_hour_value": quietest_value,
        "quietest_hour_clock": quietest_hour,
        "active_hour_value": active_value,
        "active_hour_clock": active_hour,
        "active_quiet_amplitude": float(active_value - quietest_value),
        "l5_mean": l5_mean,
        "m10_mean": m10_mean,
        "relative_amplitude": ra,
        "daytime_mean": daytime_mean,
        "nighttime_mean": nighttime_mean,
        "day_night_ratio": day_night_ratio,
        "hourly_entropy": hourly_entropy,
        "sleep_fraction": float(specific_counts.get("sleep", 0) / total_rows),
    }

    for label, count in sorted(specific_counts.items()):
        out[f"prop_all_{label}"] = float(count / total_rows)
        if label != "sleep":
            out[f"prop_wake_{label}"] = float(count / wake_total) if wake_total > 0 else float("nan")

    return out


def assign_phenotypes(subject_df: pd.DataFrame, centroids: pd.DataFrame, loadings: pd.DataFrame) -> pd.DataFrame:
    df = zscore_frame(subject_df, FEATURES)
    zcols = [f"{f}_z" for f in FEATURES]

    centroid_matrix = centroids[FEATURES].to_numpy(dtype=float)
    subj_matrix = df[zcols].to_numpy(dtype=float)
    dists = np.sqrt(((subj_matrix[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2))
    best_idx = np.argmin(dists, axis=1)

    df["phenotype_id"] = best_idx
    phenotype_name_map = centroids.set_index("phenotype_id")["phenotype_name"].to_dict()
    df["phenotype_name"] = df["phenotype_id"].map(phenotype_name_map)

    pc1_weights = loadings.set_index("feature")["pc1_loading"].to_dict()
    pc2_weights = loadings.set_index("feature")["pc2_loading"].to_dict()
    df["nh_pc1"] = sum(df[f"{f}_z"] * pc1_weights[f] for f in FEATURES)
    df["nh_pc2"] = sum(df[f"{f}_z"] * pc2_weights[f] for f in FEATURES)
    df["activation_score"] = df[[f"{x}_z" for x in ["active_hour_value", "active_quiet_amplitude", "m10_mean", "daytime_mean"]]].mean(axis=1)
    return df


def phenotype_action_summary(df: pd.DataFrame, prop_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    anova_rows = []
    for col in prop_cols:
        group = df.groupby("phenotype_name")[col]
        means = group.mean()
        ns = group.count()
        for phenotype, mean_val in means.items():
            summary_rows.append({
                "phenotype_name": phenotype,
                "action_prop": col,
                "mean": float(mean_val),
                "sd": float(group.std().get(phenotype, np.nan)),
                "n": int(ns.get(phenotype, 0)),
            })
        groups = [df.loc[df["phenotype_name"] == phenotype, col].dropna() for phenotype in sorted(df["phenotype_name"].unique())]
        if min(len(g) for g in groups) >= 2:
            f_stat, p_value = f_oneway(*groups)
            ordered_means = means.to_dict()
            anova_rows.append({
                "action_prop": col,
                "f_stat": float(f_stat),
                "p_value": float(p_value),
                "highest_group": max(ordered_means, key=ordered_means.get),
                "highest_mean": float(max(ordered_means.values())),
                "lowest_group": min(ordered_means, key=ordered_means.get),
                "lowest_mean": float(min(ordered_means.values())),
            })
    anova_df = pd.DataFrame(anova_rows).sort_values("p_value").reset_index(drop=True)
    if not anova_df.empty:
        anova_df["q_value_bh"] = bh_fdr(anova_df["p_value"].tolist())
    return pd.DataFrame(summary_rows), anova_df


def axis_correlations(df: pd.DataFrame, prop_cols: list[str]) -> pd.DataFrame:
    rows = []
    for axis in ["nh_pc1", "nh_pc2", "activation_score", "relative_amplitude"]:
        for col in prop_cols:
            valid = df[[axis, col]].dropna()
            if len(valid) < 10:
                continue
            rho, pval = spearmanr(valid[axis], valid[col])
            rows.append({
                "axis": axis,
                "action_prop": col,
                "spearman_rho": float(rho),
                "p_value": float(pval),
                "n": int(len(valid)),
            })
    corr_df = pd.DataFrame(rows).sort_values(["axis", "p_value"]).reset_index(drop=True)
    qvals = []
    for axis, sub in corr_df.groupby("axis", sort=False):
        qvals.extend(bh_fdr(sub["p_value"].tolist()))
    corr_df["q_value_bh_within_axis"] = qvals
    return corr_df


def main() -> None:
    label_dict = pd.read_csv(CAPTURE24_DICT)
    label_map = dict(zip(label_dict["annotation"], label_dict["label:WillettsSpecific2018"]))
    metadata = pd.read_csv(CAPTURE24_META).rename(columns={"pid": "subject"})
    centroids = pd.read_csv(CENTROIDS_CSV)
    loadings = pd.read_csv(LOADINGS_CSV)

    rows = []
    files = sorted([p for p in CAPTURE24_PARQUET.glob("P*.parquet") if p.is_file()])
    for idx, parquet_path in enumerate(files, start=1):
        print(f"[{idx}/{len(files)}] {parquet_path.name}", flush=True)
        rows.append(analyze_subject(parquet_path, label_map))

    subject_df = pd.DataFrame(rows)
    subject_df = subject_df.merge(metadata, on="subject", how="left")
    subject_df = assign_phenotypes(subject_df, centroids, loadings)

    prop_cols = [c for c in subject_df.columns if c.startswith("prop_all_") or c.startswith("prop_wake_")]
    action_summary, anova_df = phenotype_action_summary(subject_df, prop_cols)
    corr_df = axis_correlations(subject_df, prop_cols)

    subject_df.to_csv(OUT_SUBJECT, index=False)
    action_summary.to_csv(OUT_ACTION, index=False)
    anova_df.to_csv(OUT_ANOVA, index=False)
    corr_df.to_csv(OUT_CORR, index=False)

    phenotype_counts = subject_df["phenotype_name"].value_counts().to_dict()
    top_anova = anova_df.head(15)
    top_pc1 = corr_df[corr_df["axis"] == "nh_pc1"].head(10)
    top_pc2 = corr_df[corr_df["axis"] == "nh_pc2"].head(10)

    lines = []
    lines.append("CAPTURE-24 behavioral interpretation of NHANES-derived ACC phenotypes")
    lines.append("")
    lines.append(f"Subjects processed: {len(subject_df)}")
    lines.append("Phenotype counts:")
    for k, v in phenotype_counts.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("Top action differences across phenotype clusters (ANOVA, BH-FDR):")
    for _, row in top_anova.iterrows():
        lines.append(
            f"  {row['action_prop']}: F={row['f_stat']:.3f}, p={row['p_value']:.3e}, q={row['q_value_bh']:.3e}, "
            f"highest={row['highest_group']} ({row['highest_mean']:.3f}), lowest={row['lowest_group']} ({row['lowest_mean']:.3f})"
        )
    lines.append("")
    lines.append("Top nh_pc1 (daytime activation axis) action correlations:")
    for _, row in top_pc1.iterrows():
        lines.append(
            f"  {row['action_prop']}: rho={row['spearman_rho']:.3f}, p={row['p_value']:.3e}, q={row['q_value_bh_within_axis']:.3e}, n={int(row['n'])}"
        )
    lines.append("")
    lines.append("Top nh_pc2 (rest-disorganization / low-RA axis) action correlations:")
    for _, row in top_pc2.iterrows():
        lines.append(
            f"  {row['action_prop']}: rho={row['spearman_rho']:.3f}, p={row['p_value']:.3e}, q={row['q_value_bh_within_axis']:.3e}, n={int(row['n'])}"
        )
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
