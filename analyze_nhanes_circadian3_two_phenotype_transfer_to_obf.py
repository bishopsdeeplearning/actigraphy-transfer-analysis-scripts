from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway, kruskal


ROOT = Path(r"C:\shared\acc")
NHANES_SUBJECT = ROOT / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
NHANES_IS = ROOT / "cross_dataset_results" / "nhanes_interdaily_stability_from_hourly.csv"
NHANES_CENT = ROOT / "cross_dataset_results" / "nhanes_circadian3_cluster_centroids.csv"
OBF = ROOT / "obf_metric_analysis" / "subject_metrics.csv"
OUTDIR = ROOT / "cross_dataset_results"

FEATURES = ["relative_amplitude", "interdaily_stability", "l5_mean"]
TARGET_LABELS = ["organized_quiet", "disorganized_noisy_night"]


def winsorize_bounds(s: pd.Series, qlo: float = 0.01, qhi: float = 0.99) -> tuple[float, float]:
    return float(s.quantile(qlo)), float(s.quantile(qhi))


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = n * max(min(r - 1, c - 1), 1)
    return float(np.sqrt(chi2 / denom))


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    nh = pd.read_csv(NHANES_SUBJECT)
    nh["SEQN"] = nh["SEQN"].astype(float).astype(int)
    is_df = pd.read_csv(NHANES_IS)
    is_df["SEQN"] = is_df["SEQN"].astype(float).astype(int)
    nh = nh.merge(is_df[["SEQN", "interdaily_stability"]], on="SEQN", how="inner")

    cent = pd.read_csv(NHANES_CENT)
    cent = cent[cent["cluster_label"].isin(TARGET_LABELS)].copy()

    bounds: dict[str, tuple[float, float]] = {}
    means: dict[str, float] = {}
    sds: dict[str, float] = {}

    nh_z = pd.DataFrame(index=nh.index)
    for feat in FEATURES:
        lo, hi = winsorize_bounds(nh[feat].astype(float))
        bounds[feat] = (lo, hi)
        clipped = nh[feat].astype(float).clip(lo, hi)
        means[feat] = float(clipped.mean())
        sds[feat] = float(clipped.std(ddof=0))
        nh_z[feat] = (clipped - means[feat]) / sds[feat]

    centroid_z = []
    for _, row in cent.iterrows():
        zvals = {}
        for feat in FEATURES:
            zvals[feat] = (float(row[feat]) - means[feat]) / sds[feat]
        zvals["cluster"] = int(row["cluster"])
        zvals["cluster_label"] = row["cluster_label"]
        centroid_z.append(zvals)
    centroid_z_df = pd.DataFrame(centroid_z)

    obf = pd.read_csv(OBF)
    obf_z = pd.DataFrame(index=obf.index)
    for feat in FEATURES:
        lo, hi = bounds[feat]
        clipped = obf[feat].astype(float).clip(lo, hi)
        obf[f"{feat}_clipped"] = clipped
        obf_z[feat] = (clipped - means[feat]) / sds[feat]
        obf[f"{feat}_nhanes_z"] = obf_z[feat]

    org_cent = centroid_z_df.loc[centroid_z_df["cluster_label"] == "organized_quiet", FEATURES].iloc[0].to_numpy(dtype=float)
    noisy_cent = centroid_z_df.loc[centroid_z_df["cluster_label"] == "disorganized_noisy_night", FEATURES].iloc[0].to_numpy(dtype=float)
    X = obf_z[FEATURES].to_numpy(dtype=float)
    d_org = np.sqrt(np.sum((X - org_cent) ** 2, axis=1))
    d_noisy = np.sqrt(np.sum((X - noisy_cent) ** 2, axis=1))
    obf["dist_organized_quiet"] = d_org
    obf["dist_disorganized_noisy_night"] = d_noisy
    obf["organized_minus_noisy_distance"] = d_noisy - d_org
    obf["two_phenotype_label"] = np.where(d_org <= d_noisy, "organized_quiet", "disorganized_noisy_night")

    counts = pd.crosstab(obf["cohort"], obf["two_phenotype_label"])
    chi2, p, dof, expected = chi2_contingency(counts)
    stdresid = (counts - expected) / np.sqrt(expected)
    rowprops = counts.div(counts.sum(axis=1), axis=0)

    groups = [g["organized_minus_noisy_distance"].dropna().to_numpy() for _, g in obf.groupby("cohort")]
    f_stat, anova_p = f_oneway(*groups)
    h_stat, kruskal_p = kruskal(*groups)
    means_by_cohort = obf.groupby("cohort")["organized_minus_noisy_distance"].mean().reset_index()

    centroids_raw = cent[["cluster", "cluster_label"] + FEATURES].copy()
    centroids_z = centroid_z_df.copy()

    counts.to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_obf_counts.csv")
    rowprops.to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_obf_rowprops.csv")
    stdresid.to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_obf_stdresid.csv")
    obf.to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_obf_subject_projection.csv", index=False)
    centroids_raw.to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_centroids_raw.csv", index=False)
    centroids_z.to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_centroids_z.csv", index=False)
    means_by_cohort.to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_obf_score_means.csv", index=False)
    pd.DataFrame([{
        "chi2": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "cramers_v": cramers_v(chi2, int(counts.to_numpy().sum()), counts.shape[0], counts.shape[1]),
        "anova_F": float(f_stat),
        "anova_p": float(anova_p),
        "kruskal_H": float(h_stat),
        "kruskal_p": float(kruskal_p),
    }]).to_csv(OUTDIR / "nhanes_circadian3_two_phenotype_obf_stats.csv", index=False)

    report_lines = []
    report_lines.append("OBF transfer of two NHANES circadian phenotypes")
    report_lines.append("Phenotypes: organized_quiet vs disorganized_noisy_night")
    report_lines.append("Transfer rule: nearest NHANES centroid in frozen standardized 3-metric space")
    report_lines.append("Features: relative_amplitude, interdaily_stability, l5_mean")
    report_lines.append("")
    report_lines.append("NHANES target centroids (raw)")
    report_lines.append(centroids_raw.to_string(index=False))
    report_lines.append("")
    report_lines.append("OBF cohort x phenotype counts")
    report_lines.append(counts.to_string())
    report_lines.append("")
    report_lines.append(f"chi2 = {chi2:.6f}")
    report_lines.append(f"p = {p:.6g}")
    report_lines.append(f"Cramer's V = {cramers_v(chi2, int(counts.to_numpy().sum()), counts.shape[0], counts.shape[1]):.6f}")
    report_lines.append("")
    report_lines.append("Standardized residuals")
    report_lines.append(stdresid.round(3).to_string())
    report_lines.append("")
    report_lines.append("Continuous organized-vs-noisy score by cohort")
    report_lines.append(means_by_cohort.to_string(index=False))
    report_lines.append(f"ANOVA p = {anova_p:.6g}")
    report_lines.append(f"Kruskal p = {kruskal_p:.6g}")

    report_path = OUTDIR / "nhanes_circadian3_two_phenotype_obf_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    summary = {
        "features": FEATURES,
        "labels": TARGET_LABELS,
        "chi2": float(chi2),
        "p_value": float(p),
        "anova_p": float(anova_p),
        "kruskal_p": float(kruskal_p),
    }
    (OUTDIR / "nhanes_circadian3_two_phenotype_obf_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(report_path.resolve())


if __name__ == "__main__":
    main()
