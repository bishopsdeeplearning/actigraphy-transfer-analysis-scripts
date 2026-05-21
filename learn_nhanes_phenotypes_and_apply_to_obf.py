from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

NHANES = BASE / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
OBF = BASE / "obf_metric_analysis" / "subject_metrics.csv"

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
MIN_CLUSTER_FRACTION = 0.05

NHANES_META = [
    "age_years",
    "female",
    "phq9_total",
    "depression_positive",
    "sleep_hours",
    "sleep_trouble",
    "sleep_disorder",
    "BMXBMI",
    "BMXWAIST",
    "obesity",
    "systolic_avg",
    "diastolic_avg",
    "hypertension",
    "diabetes_yes",
]


def zscore_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        sd = s.std(ddof=0)
        out[col] = (s - s.mean()) / sd if np.isfinite(sd) and sd > 0 else np.nan
    return out


def phenotype_name_from_centroid(row: pd.Series) -> str:
    ra = row["relative_amplitude"]
    day = row["daytime_mean"]
    night = row["nighttime_mean"]
    phase = row["quietest_hour_clock"]
    if ra > 0.5 and day > 0.4 and night < -0.2:
        return "robust_active"
    if ra < -0.4 and day < -0.3 and night > 0.2:
        return "flat_noisy"
    if phase > 0.4:
        return "delayed"
    if day < -0.2 and night < -0.2:
        return "globally_low"
    return "intermediate"


def cramers_v(table: pd.DataFrame, chi2: float) -> float:
    n = table.to_numpy().sum()
    if n <= 0:
        return np.nan
    r, k = table.shape
    denom = min(k - 1, r - 1)
    return float(np.sqrt(chi2 / (n * denom))) if denom > 0 else np.nan


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    nh = pd.read_csv(NHANES)
    obf = pd.read_csv(OBF)

    nh = nh.dropna(subset=FEATURES).copy()
    obf = obf.dropna(subset=FEATURES + ["cohort"]).copy()

    X_nh = zscore_frame(nh, FEATURES)
    X_obf = zscore_frame(obf, FEATURES)

    # choose between 3 and 4 clusters on NHANES only, but reject pathological tiny clusters
    sil_rows = []
    fit_by_k: dict[int, tuple[KMeans, np.ndarray]] = {}
    for k in [3, 4]:
        model = KMeans(n_clusters=k, n_init=50, random_state=42)
        labels = model.fit_predict(X_nh[FEATURES])
        sil = silhouette_score(X_nh[FEATURES], labels)
        counts = pd.Series(labels).value_counts().sort_index()
        min_fraction = float(counts.min() / len(labels))
        sil_rows.append(
            {
                "k": k,
                "silhouette": float(sil),
                "min_cluster_n": int(counts.min()),
                "min_cluster_fraction": min_fraction,
                "acceptable": bool(min_fraction >= MIN_CLUSTER_FRACTION),
            }
        )
        fit_by_k[k] = (model, labels)

    sil_df = pd.DataFrame(sil_rows)
    acceptable = sil_df[sil_df["acceptable"]].sort_values("silhouette", ascending=False)
    if acceptable.empty:
        chosen_row = sil_df.sort_values(["min_cluster_fraction", "silhouette"], ascending=[False, False]).iloc[0]
    else:
        chosen_row = acceptable.iloc[0]
    sil_df = sil_df.sort_values(["acceptable", "silhouette"], ascending=[False, False]).reset_index(drop=True)
    chosen_k = int(chosen_row["k"])
    model, nh_labels = fit_by_k[chosen_k]

    nh = nh.copy()
    nh["phenotype_id"] = nh_labels

    centroids = pd.DataFrame(model.cluster_centers_, columns=FEATURES)
    centroids["phenotype_id"] = range(chosen_k)
    centroids["phenotype_base"] = centroids.apply(phenotype_name_from_centroid, axis=1)
    base_counts: dict[str, int] = {}
    names = []
    for base in centroids["phenotype_base"]:
        base_counts[base] = base_counts.get(base, 0) + 1
        suffix = base_counts[base]
        names.append(f"{base}_{suffix}" if list(centroids["phenotype_base"]).count(base) > 1 else base)
    centroids["phenotype_name"] = names

    id_to_name = centroids.set_index("phenotype_id")["phenotype_name"].to_dict()
    nh["phenotype_name"] = nh["phenotype_id"].map(id_to_name)

    # project OBF by nearest NHANES centroid in OBF's own z-scored feature space
    centroid_matrix = centroids[FEATURES].to_numpy(dtype=float)
    obf_mat = X_obf[FEATURES].to_numpy(dtype=float)
    dists = ((obf_mat[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2)
    obf_labels = dists.argmin(axis=1)
    obf = obf.copy()
    obf["phenotype_id"] = obf_labels
    obf["phenotype_name"] = obf["phenotype_id"].map(id_to_name)
    obf["nearest_centroid_sqdist"] = dists.min(axis=1)

    # NHANES cluster summaries
    nh_feature_summary = nh.groupby(["phenotype_id", "phenotype_name"])[FEATURES].mean().reset_index()
    nh_meta_summary = nh.groupby(["phenotype_id", "phenotype_name"])[NHANES_META].mean(numeric_only=True).reset_index()
    nh_counts = nh.groupby(["phenotype_id", "phenotype_name"]).size().reset_index(name="n")

    # OBF separation
    table = pd.crosstab(obf["cohort"], obf["phenotype_name"])
    chi2, p, dof, expected = chi2_contingency(table)
    expected_df = pd.DataFrame(expected, index=table.index, columns=table.columns)
    residuals = (table - expected_df) / np.sqrt(expected_df)
    row_props = table.div(table.sum(axis=1), axis=0)

    # Save
    sil_df.to_csv(OUT_DIR / "nhanes_obf_phenotype_silhouette.csv", index=False)
    centroids.to_csv(OUT_DIR / "nhanes_obf_phenotype_centroids_z.csv", index=False)
    nh_counts.to_csv(OUT_DIR / "nhanes_obf_nhanes_cluster_counts.csv", index=False)
    nh_feature_summary.to_csv(OUT_DIR / "nhanes_obf_nhanes_cluster_feature_summary.csv", index=False)
    nh_meta_summary.to_csv(OUT_DIR / "nhanes_obf_nhanes_cluster_metadata_summary.csv", index=False)
    nh.to_csv(OUT_DIR / "nhanes_obf_nhanes_subject_phenotypes.csv", index=False)
    obf.to_csv(OUT_DIR / "nhanes_obf_obf_subject_phenotypes.csv", index=False)
    table.to_csv(OUT_DIR / "nhanes_obf_obf_cohort_by_phenotype_counts.csv")
    row_props.to_csv(OUT_DIR / "nhanes_obf_obf_cohort_by_phenotype_rowprops.csv")
    residuals.to_csv(OUT_DIR / "nhanes_obf_obf_cohort_by_phenotype_stdresid.csv")

    stats_df = pd.DataFrame(
        [
            {
                "chosen_k": chosen_k,
                "silhouette": float(sil_df.iloc[0]["silhouette"]),
                "obf_n": int(len(obf)),
                "nhanes_n": int(len(nh)),
                "chi2": float(chi2),
                "p_value": float(p),
                "dof": int(dof),
                "cramers_v": cramers_v(table, chi2),
            }
        ]
    )
    stats_df.to_csv(OUT_DIR / "nhanes_obf_obf_cohort_by_phenotype_stats.csv", index=False)

    lines = []
    lines.append("NHANES-learned shared actigraphy phenotypes projected to OBF clinical dataset")
    lines.append("")
    lines.append(f"Shared features: {', '.join(FEATURES)}")
    lines.append(
        f"Chosen k: {chosen_k} (silhouette={float(chosen_row['silhouette']):.4f}, min cluster n={int(chosen_row['min_cluster_n'])})"
    )
    lines.append(f"NHANES n: {len(nh)}")
    lines.append(f"OBF n: {len(obf)}")
    lines.append("")
    lines.append("NHANES phenotype sizes:")
    for _, row in nh_counts.sort_values("phenotype_id").iterrows():
        lines.append(f"  {int(row['phenotype_id'])} {row['phenotype_name']}: n={int(row['n'])}")
    lines.append("")
    lines.append("OBF cohort x phenotype:")
    lines.append(f"  chi2={chi2:.3f}, p={p:.4g}, dof={dof}, Cramer's V={cramers_v(table, chi2):.3f}")
    lines.append("")
    lines.append("OBF row proportions:")
    for cohort in row_props.index:
        vals = ", ".join(f"{col}={row_props.loc[cohort, col]:.2f}" for col in row_props.columns)
        lines.append(f"  {cohort}: {vals}")
    lines.append("")
    lines.append("Top positive standardized residual enrichments:")
    resid_long = (
        residuals.stack()
        .reset_index()
        .rename(columns={"level_0": "cohort", "level_1": "phenotype_name", 0: "std_resid"})
        .sort_values("std_resid", ascending=False)
    )
    for _, row in resid_long.head(8).iterrows():
        lines.append(f"  {row['cohort']} in {row['phenotype_name']}: std resid={row['std_resid']:.3f}")

    report_path = OUT_DIR / "nhanes_obf_phenotype_transfer_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
