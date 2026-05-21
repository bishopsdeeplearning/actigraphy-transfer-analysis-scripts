from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


ROOT = Path(r"C:\shared\acc")
OUTDIR = ROOT / "cross_dataset_results"
NHANES = ROOT / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
OBF = ROOT / "obf_metric_analysis" / "subject_metrics.csv"

FEATURES = [
    "relative_amplitude",
    "nighttime_mean",
    "l5_mean",
    "daytime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
]

KEY_OBF_METRICS = [
    "relative_amplitude",
    "nighttime_mean",
    "day_night_ratio",
    "daytime_mean",
    "active_hour_value",
    "daily_total_cv",
    "daily_mean_cv",
    "active_value_consistency",
    "transition_rate",
]


def winsor_bounds(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> tuple[float, float]:
    return float(s.quantile(lower)), float(s.quantile(upper))


def fit_nhanes_model():
    df = pd.read_csv(NHANES)
    Xraw = df[FEATURES].copy()
    bounds = {col: winsor_bounds(Xraw[col].astype(float)) for col in FEATURES}
    Xw = Xraw.copy()
    for col, (lo, hi) in bounds.items():
        Xw[col] = Xw[col].astype(float).clip(lo, hi)
    means = Xw.mean().to_dict()
    sds = Xw.std(ddof=0).replace(0, 1).to_dict()
    Xz = Xw.copy()
    for col in FEATURES:
        Xz[col] = (Xw[col] - means[col]) / sds[col]

    # Reconstruct same retained dimensionality/model family from previous run.
    summary = json.loads((OUTDIR / "nhanes_compact7_clustering_summary.json").read_text(encoding="utf-8"))
    n_keep = int(summary["pca_components_kept"])
    best_cov = summary["best_model"]["covariance_type"]
    best_k = int(summary["best_model"]["n_components"])

    pca = PCA(n_components=n_keep).fit(Xz[FEATURES].to_numpy())
    scores = pca.transform(Xz[FEATURES].to_numpy())
    gm = GaussianMixture(
        n_components=best_k,
        covariance_type=best_cov,
        n_init=20,
        random_state=42,
        reg_covar=1e-6,
    ).fit(scores)

    label_map_df = pd.read_csv(OUTDIR / "nhanes_compact7_cluster_salient_centroids.csv")
    label_map = dict(zip(label_map_df["cluster"], label_map_df["cluster_label"]))
    return bounds, means, sds, pca, gm, label_map


def transform_obf(bounds, means, sds, pca, gm, label_map):
    obf = pd.read_csv(OBF)
    cols = ["cohort", "subject"] + FEATURES + KEY_OBF_METRICS
    cols = list(dict.fromkeys(cols))
    use = obf[cols].copy()
    for col, (lo, hi) in bounds.items():
        use[col] = use[col].astype(float).clip(lo, hi)
    Xz = pd.DataFrame(index=use.index)
    for col in FEATURES:
        Xz[col] = (use[col].astype(float) - means[col]) / sds[col]
    scores = pca.transform(Xz[FEATURES].to_numpy())
    probs = gm.predict_proba(scores)
    labels = gm.predict(scores)
    out = use.copy()
    out = pd.concat([out, Xz.add_suffix("_nhanes_z")], axis=1)
    for i in range(scores.shape[1]):
        out[f"NHANES_PC{i+1}"] = scores[:, i]
    out["nhanes_compact7_cluster"] = labels
    out["nhanes_compact7_cluster_label"] = pd.Series(labels).map(label_map).to_numpy()
    out["nhanes_compact7_cluster_prob_max"] = probs.max(axis=1)
    for i in range(probs.shape[1]):
        out[f"cluster_prob_{i}"] = probs[:, i]
    return out


def contingency_stats(df: pd.DataFrame):
    ct = pd.crosstab(df["cohort"], df["nhanes_compact7_cluster_label"])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    r, c = ct.shape
    cramers_v = np.sqrt(chi2 / (n * max(1, min(r - 1, c - 1))))
    stdresid = (ct.to_numpy() - expected) / np.sqrt(expected)
    stdresid_df = pd.DataFrame(stdresid, index=ct.index, columns=ct.columns)
    rowprops = ct.div(ct.sum(axis=1), axis=0)
    return ct, rowprops, stdresid_df, {"chi2": chi2, "p_value": p, "dof": dof, "n": int(n), "cramers_v": cramers_v}


def summarize_posteriors(df: pd.DataFrame):
    prob_cols = [c for c in df.columns if c.startswith("cluster_prob_")]
    cohort_post = df.groupby("cohort")[prob_cols + ["nhanes_compact7_cluster_prob_max"]].mean().reset_index()
    return cohort_post


def summarize_metrics_by_pheno(df: pd.DataFrame):
    rows = []
    for (cohort, pheno), sub in df.groupby(["cohort", "nhanes_compact7_cluster_label"]):
        row = {"cohort": cohort, "phenotype": pheno, "n": len(sub), "mean_max_posterior": sub["nhanes_compact7_cluster_prob_max"].mean()}
        for col in KEY_OBF_METRICS:
            row[f"{col}_mean"] = sub[col].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cohort", "phenotype"])


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    bounds, means, sds, pca, gm, label_map = fit_nhanes_model()
    obf_proj = transform_obf(bounds, means, sds, pca, gm, label_map)
    obf_proj.to_csv(OUTDIR / "nhanes_compact7_obf_subject_projection.csv", index=False)

    ct, rowprops, stdresid, stats_out = contingency_stats(obf_proj)
    ct.to_csv(OUTDIR / "nhanes_compact7_obf_cohort_by_phenotype_counts.csv")
    rowprops.to_csv(OUTDIR / "nhanes_compact7_obf_cohort_by_phenotype_rowprops.csv")
    stdresid.to_csv(OUTDIR / "nhanes_compact7_obf_cohort_by_phenotype_stdresid.csv")
    pd.DataFrame([stats_out]).to_csv(OUTDIR / "nhanes_compact7_obf_cohort_by_phenotype_stats.csv", index=False)

    cohort_post = summarize_posteriors(obf_proj)
    cohort_post.to_csv(OUTDIR / "nhanes_compact7_obf_cohort_posterior_summary.csv", index=False)

    metric_summary = summarize_metrics_by_pheno(obf_proj)
    metric_summary.to_csv(OUTDIR / "nhanes_compact7_obf_metric_summary_by_phenotype.csv", index=False)

    # Cohort-level max-posterior confidence.
    confidence = obf_proj.groupby("cohort")["nhanes_compact7_cluster_prob_max"].agg(["mean", "std", "median", "min", "max"]).reset_index()
    confidence.to_csv(OUTDIR / "nhanes_compact7_obf_assignment_confidence.csv", index=False)

    lines = []
    lines.append("NHANES compact7 phenotype transfer to OBF")
    lines.append("")
    lines.append(f"Features: {', '.join(FEATURES)}")
    lines.append(f"OBF n = {len(obf_proj)}")
    lines.append(f"NHANES model: {gm.covariance_type} GMM, k={gm.n_components}, PCA dims={pca.n_components_}")
    lines.append("")
    lines.append("Cohort x phenotype enrichment")
    lines.append(f"  chi2 = {stats_out['chi2']:.3f}")
    lines.append(f"  p = {stats_out['p_value']:.6g}")
    lines.append(f"  Cramer's V = {stats_out['cramers_v']:.3f}")
    lines.append("")
    lines.append("Most salient positive standardized residuals")
    flat = []
    for cohort in stdresid.index:
        for ph in stdresid.columns:
            flat.append((cohort, ph, float(stdresid.loc[cohort, ph]), int(ct.loc[cohort, ph]), float(rowprops.loc[cohort, ph])))
    flat = sorted(flat, key=lambda x: x[2], reverse=True)
    for cohort, ph, z, ncell, prop in flat[:10]:
        lines.append(f"  {cohort} -> {ph}: stdresid={z:.3f}, n={ncell}, rowprop={prop:.3f}")
    lines.append("")
    lines.append("Most salient negative standardized residuals")
    for cohort, ph, z, ncell, prop in sorted(flat, key=lambda x: x[2])[:10]:
        lines.append(f"  {cohort} -> {ph}: stdresid={z:.3f}, n={ncell}, rowprop={prop:.3f}")
    lines.append("")
    lines.append("Mean assignment confidence by cohort")
    for _, row in confidence.iterrows():
        lines.append(f"  {row['cohort']}: mean max posterior = {row['mean']:.3f}, median = {row['median']:.3f}")
    (OUTDIR / "nhanes_compact7_obf_transfer_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print((OUTDIR / "nhanes_compact7_obf_transfer_report.txt").resolve())


if __name__ == "__main__":
    main()
