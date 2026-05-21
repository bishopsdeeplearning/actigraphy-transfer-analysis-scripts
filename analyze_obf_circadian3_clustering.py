from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway, kruskal
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


ROOT = Path(r"C:\shared\acc")
OBF = ROOT / "obf_metric_analysis" / "subject_metrics.csv"
OUTDIR = ROOT / "cross_dataset_results"

FEATURES = ["relative_amplitude", "interdaily_stability", "l5_mean"]
SALIENT = [
    "nighttime_mean",
    "daytime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
    "daily_total_cv",
    "daily_mean_cv",
    "active_value_consistency",
    "transition_rate",
    "lag24_autocorr",
]


def winsorize(series: pd.Series, qlo: float = 0.01, qhi: float = 0.99) -> pd.Series:
    lo = float(series.quantile(qlo))
    hi = float(series.quantile(qhi))
    return series.clip(lo, hi)


def zscore(series: pd.Series) -> pd.Series:
    sd = float(series.std(ddof=0))
    if sd == 0 or not np.isfinite(sd):
        return pd.Series(np.nan, index=series.index)
    return (series - float(series.mean())) / sd


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = n * max(min(r - 1, c - 1), 1)
    return float(np.sqrt(chi2 / denom))


def label_cluster(row: pd.Series) -> str:
    ra = row["relative_amplitude"]
    isv = row["interdaily_stability"]
    l5 = row["l5_mean"]
    night = row.get("nighttime_mean", np.nan)
    daytime = row.get("daytime_mean", np.nan)
    if ra < 0.45 and isv < 0.20:
        return "disorganized_low_RA"
    if l5 < 45 and daytime < 250:
        return "compressed_quiet_low_output"
    if ra > 0.78 and isv > 0.35 and l5 < 80:
        return "organized_quiet"
    if np.isfinite(night) and night > 120:
        return "noisy_night_intermediate"
    return "intermediate"


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OBF)
    use = df[["cohort", "subject"] + FEATURES + SALIENT].dropna(subset=FEATURES).copy()

    for feat in FEATURES:
        use[f"{feat}_w"] = winsorize(use[feat].astype(float))
        use[f"{feat}_z"] = zscore(use[f"{feat}_w"])

    X = use[[f"{f}_z" for f in FEATURES]].to_numpy()
    grid = []
    best = None
    for k in range(1, 7):
        for cov in ["diag", "full", "tied"]:
            gm = GaussianMixture(n_components=k, covariance_type=cov, n_init=30, random_state=42, reg_covar=1e-6)
            gm.fit(X)
            labels = gm.predict(X)
            bic = gm.bic(X)
            sil = silhouette_score(X, labels) if k > 1 and len(np.unique(labels)) > 1 else np.nan
            grid.append({"k": k, "covariance_type": cov, "bic": bic, "silhouette": sil})
            if best is None or bic < best[0]:
                best = (bic, k, cov, gm, labels)

    assert best is not None
    _, best_k, best_cov, gm, labels = best
    probs = gm.predict_proba(X)
    use["cluster"] = labels
    use["cluster_prob_max"] = probs.max(axis=1)
    for i in range(best_k):
        use[f"cluster_prob_{i}"] = probs[:, i]

    cent = use.groupby("cluster")[FEATURES + SALIENT].mean().reset_index()
    cent["n"] = use["cluster"].value_counts().sort_index().values
    cent["cluster_label"] = cent.apply(label_cluster, axis=1)
    label_map = dict(zip(cent["cluster"], cent["cluster_label"]))
    use["cluster_label"] = use["cluster"].map(label_map)

    counts = pd.crosstab(use["cohort"], use["cluster"])
    chi2, p, dof, expected = chi2_contingency(counts)
    stdresid = (counts - expected) / np.sqrt(expected)
    rowprops = counts.div(counts.sum(axis=1), axis=0)

    counts_label = pd.crosstab(use["cohort"], use["cluster_label"])
    chi2_label, p_label, dof_label, expected_label = chi2_contingency(counts_label)
    stdresid_label = (counts_label - expected_label) / np.sqrt(expected_label)

    tests = []
    for score in [f"{f}_z" for f in FEATURES]:
        groups = [g[score].dropna().to_numpy() for _, g in use.groupby("cohort")]
        if all(len(a) > 1 for a in groups):
            f_stat, p_a = f_oneway(*groups)
            h_stat, p_k = kruskal(*groups)
            tests.append({"score": score, "anova_F": float(f_stat), "anova_p": float(p_a), "kruskal_H": float(h_stat), "kruskal_p": float(p_k)})
    tests_df = pd.DataFrame(tests)

    grid_df = pd.DataFrame(grid).sort_values("bic").reset_index(drop=True)
    grid_df.to_csv(OUTDIR / "obf_circadian3_gmm_grid.csv", index=False)
    use.to_csv(OUTDIR / "obf_circadian3_subject_clusters.csv", index=False)
    cent.to_csv(OUTDIR / "obf_circadian3_cluster_centroids.csv", index=False)
    counts.to_csv(OUTDIR / "obf_circadian3_cohort_by_cluster_counts.csv")
    rowprops.to_csv(OUTDIR / "obf_circadian3_cohort_by_cluster_rowprops.csv")
    stdresid.to_csv(OUTDIR / "obf_circadian3_cohort_by_cluster_stdresid.csv")
    counts_label.to_csv(OUTDIR / "obf_circadian3_cohort_by_clusterlabel_counts.csv")
    stdresid_label.to_csv(OUTDIR / "obf_circadian3_cohort_by_clusterlabel_stdresid.csv")
    tests_df.to_csv(OUTDIR / "obf_circadian3_feature_group_tests.csv", index=False)

    stats_df = pd.DataFrame([
        {
            "best_k": int(best_k),
            "best_covariance_type": best_cov,
            "bic": float(best[0]),
            "silhouette": float(grid_df.iloc[0]["silhouette"]) if pd.notna(grid_df.iloc[0]["silhouette"]) else np.nan,
            "n_subjects": int(len(use)),
            "chi2_cluster": float(chi2),
            "p_cluster": float(p),
            "cramers_v_cluster": cramers_v(chi2, int(counts.to_numpy().sum()), counts.shape[0], counts.shape[1]),
            "chi2_clusterlabel": float(chi2_label),
            "p_clusterlabel": float(p_label),
            "cramers_v_clusterlabel": cramers_v(chi2_label, int(counts_label.to_numpy().sum()), counts_label.shape[0], counts_label.shape[1]),
        }
    ])
    stats_df.to_csv(OUTDIR / "obf_circadian3_cluster_stats.csv", index=False)

    lines = []
    lines.append("OBF clustering on 3 circadian metrics")
    lines.append("Features: relative_amplitude, interdaily_stability, l5_mean")
    lines.append(f"n = {len(use)}")
    lines.append(f"Best GMM by BIC: k={best_k}, covariance={best_cov}, BIC={best[0]:.3f}")
    best_sil = grid_df[(grid_df['k'] == best_k) & (grid_df['covariance_type'] == best_cov)]['silhouette'].iloc[0]
    if pd.notna(best_sil):
        lines.append(f"Silhouette = {best_sil:.3f}")
    lines.append("")
    lines.append("Cluster centroids")
    for _, row in cent.sort_values("cluster").iterrows():
        lines.append(f"cluster {int(row['cluster'])} | {row['cluster_label']} | n={int(row['n'])}")
        for feat in FEATURES + ["nighttime_mean", "daytime_mean", "day_night_ratio", "hourly_entropy"]:
            if feat in row.index:
                lines.append(f"  {feat}: {float(row[feat]):.3f}")
        lines.append("")
    lines.append("Cohort x cluster enrichment")
    lines.append(f"chi2 = {chi2:.6f}")
    lines.append(f"p = {p:.6g}")
    lines.append(f"Cramer's V = {cramers_v(chi2, int(counts.to_numpy().sum()), counts.shape[0], counts.shape[1]):.6f}")
    lines.append(counts.to_string())
    lines.append("")
    lines.append("Standardized residuals")
    lines.append(stdresid.round(3).to_string())
    lines.append("")
    lines.append("Per-feature cohort tests")
    if not tests_df.empty:
        lines.append(tests_df.round(6).to_string(index=False))
    report_path = OUTDIR / "obf_circadian3_clustering_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "features": FEATURES,
        "best_k": int(best_k),
        "best_covariance_type": best_cov,
        "chi2_cluster": float(chi2),
        "p_cluster": float(p),
        "chi2_clusterlabel": float(chi2_label),
        "p_clusterlabel": float(p_label),
    }
    (OUTDIR / "obf_circadian3_clustering_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(report_path.resolve())


if __name__ == "__main__":
    main()
