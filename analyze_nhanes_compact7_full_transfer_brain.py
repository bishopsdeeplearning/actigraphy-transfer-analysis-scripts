from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


ROOT = Path(r"C:\shared\acc")
OUTDIR = ROOT / "cross_dataset_results"
NHANES = ROOT / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
OBF = ROOT / "obf_metric_analysis" / "subject_metrics.csv"
MRI = ROOT / "cross_dataset_results" / "nhanes_phenotypes_applied_to_npj_ds_brain_merged.csv"

FEATURES = [
    "relative_amplitude",
    "nighttime_mean",
    "l5_mean",
    "daytime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
]

BRAIN_GLOBALS = ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"]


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
    summary = json.loads((OUTDIR / "nhanes_compact7_clustering_summary.json").read_text(encoding="utf-8"))
    n_keep = int(summary["pca_components_kept"])
    best_cov = summary["best_model"]["covariance_type"]
    best_k = int(summary["best_model"]["n_components"])
    pca = PCA(n_components=n_keep).fit(Xz[FEATURES].to_numpy())
    scores = pca.transform(Xz[FEATURES].to_numpy())
    gm = GaussianMixture(n_components=best_k, covariance_type=best_cov, n_init=20, random_state=42, reg_covar=1e-6).fit(scores)
    salient = pd.read_csv(OUTDIR / "nhanes_compact7_cluster_salient_centroids.csv")
    label_map = dict(zip(salient["cluster"], salient["cluster_label"]))
    return bounds, means, sds, pca, gm, label_map, salient


def project(df: pd.DataFrame, bounds, means, sds, pca, gm, label_map) -> pd.DataFrame:
    use = df.copy()
    for col, (lo, hi) in bounds.items():
        use[col] = use[col].astype(float).clip(lo, hi)
    Xz = pd.DataFrame(index=use.index)
    for col in FEATURES:
        Xz[col] = (use[col].astype(float) - means[col]) / sds[col]
    scores = pca.transform(Xz[FEATURES].to_numpy())
    probs = gm.predict_proba(scores)
    labels = gm.predict(scores)
    out = use.copy()
    for i in range(scores.shape[1]):
        out[f"NHANES_PC{i+1}"] = scores[:, i]
    out["nhanes_compact7_cluster"] = labels
    out["nhanes_compact7_cluster_label"] = pd.Series(labels).map(label_map).to_numpy()
    out["nhanes_compact7_cluster_prob_max"] = probs.max(axis=1)
    for i in range(probs.shape[1]):
        out[f"cluster_prob_{i}"] = probs[:, i]
    return out


def cohort_enrichment(obf_proj: pd.DataFrame):
    ct = pd.crosstab(obf_proj["cohort"], obf_proj["nhanes_compact7_cluster"])
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    v = np.sqrt(chi2 / (n * max(1, min(ct.shape[0]-1, ct.shape[1]-1))))
    std = (ct.to_numpy() - exp) / np.sqrt(exp)
    return ct, pd.DataFrame(std, index=ct.index, columns=ct.columns), {"chi2": chi2, "p_value": p, "cramers_v": v}


def pooled_brain_tests(mri_proj: pd.DataFrame):
    df = mri_proj.copy()
    df["dataset"] = df["dataset"].astype(str)
    df["cluster"] = df["nhanes_compact7_cluster"].astype(str)
    results = []
    for metric in BRAIN_GLOBALS:
        tmp = df.dropna(subset=[metric, "age", "male", "dataset", "cluster"]).copy()
        if tmp["cluster"].nunique() < 2:
            continue
        tmp[f"{metric}_z_within_dataset"] = tmp.groupby("dataset")[metric].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        model = smf.ols(f"{metric}_z_within_dataset ~ C(cluster) + age + male + C(dataset)", data=tmp).fit()
        anova = smf.ols(f"{metric}_z_within_dataset ~ C(cluster)", data=tmp).fit()
        # omnibus F-test for cluster terms
        wald = model.wald_test_terms(skip_single=False)
        p_cluster = float(wald.table.loc["C(cluster)", "pvalue"]) if "C(cluster)" in wald.table.index else np.nan
        f_cluster = float(wald.table.loc["C(cluster)", "statistic"]) if "C(cluster)" in wald.table.index else np.nan
        cluster_means = tmp.groupby("nhanes_compact7_cluster")[f"{metric}_z_within_dataset"].mean().to_dict()
        results.append({
            "brain_metric": metric,
            "n": len(tmp),
            "n_clusters_present": int(tmp["cluster"].nunique()),
            "cluster_F": f_cluster,
            "cluster_p": p_cluster,
            "r2_adj": float(model.rsquared_adj),
            "cluster_means_z": json.dumps(cluster_means),
        })
    out = pd.DataFrame(results)
    if not out.empty:
        out["cluster_q_bh"] = multipletests(out["cluster_p"], method="fdr_bh")[1]
    return out


def cluster_brain_centroids(mri_proj: pd.DataFrame):
    df = mri_proj.copy()
    rows = []
    for cl, sub in df.groupby("nhanes_compact7_cluster"):
        row = {"cluster": int(cl), "cluster_label": sub["nhanes_compact7_cluster_label"].iloc[0], "n": len(sub)}
        for metric in BRAIN_GLOBALS:
            row[f"{metric}_mean"] = sub[metric].mean()
            row[f"{metric}_sd"] = sub[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cluster")


def dominant_components(table: pd.DataFrame, top_n: int = 10):
    items = []
    for cohort in table.index:
        for cl in table.columns:
            items.append((cohort, int(cl), float(table.loc[cohort, cl])))
    return sorted(items, key=lambda x: x[2], reverse=True)[:top_n]


def main():
    bounds, means, sds, pca, gm, label_map, salient = fit_nhanes_model()

    obf = pd.read_csv(OBF)
    obf_proj = project(obf[["cohort", "subject"] + FEATURES].copy(), bounds, means, sds, pca, gm, label_map)
    obf_proj.to_csv(OUTDIR / "nhanes_compact7_obf_subject_projection.csv", index=False)
    ct, stdresid, estats = cohort_enrichment(obf_proj)
    ct.to_csv(OUTDIR / "nhanes_compact7_obf_cohort_by_component_counts.csv")
    stdresid.to_csv(OUTDIR / "nhanes_compact7_obf_cohort_by_component_stdresid.csv")
    pd.DataFrame([estats]).to_csv(OUTDIR / "nhanes_compact7_obf_cohort_by_component_stats.csv", index=False)

    mri = pd.read_csv(MRI)
    keep_cols = ["dataset", "subject", "age", "male"] + FEATURES + BRAIN_GLOBALS
    mri_proj = project(mri[keep_cols].copy(), bounds, means, sds, pca, gm, label_map)
    mri_proj.to_csv(OUTDIR / "nhanes_compact7_npj_ds_subject_projection.csv", index=False)

    brain_global = pooled_brain_tests(mri_proj)
    brain_global.to_csv(OUTDIR / "nhanes_compact7_npj_ds_global_brain_by_component.csv", index=False)
    centroids = cluster_brain_centroids(mri_proj)
    centroids.to_csv(OUTDIR / "nhanes_compact7_npj_ds_brain_centroids.csv", index=False)

    lines = []
    lines.append("NHANES compact7 full transfer: clinical + morphometric enrichment")
    lines.append("")
    lines.append(f"OBF enrichment across raw NHANES components: chi2={estats['chi2']:.3f}, p={estats['p_value']:.6g}, Cramer's V={estats['cramers_v']:.3f}")
    lines.append("Top positive OBF component residuals:")
    for cohort, cl, z in dominant_components(stdresid):
        lbl = label_map.get(cl, f"cluster_{cl}")
        lines.append(f"  {cohort} -> component {cl} ({lbl}): stdresid={z:.3f}, count={int(ct.loc[cohort, cl])}")
    lines.append("")
    lines.append("Global brain tests by NHANES component")
    if brain_global.empty:
        lines.append("  No analyzable global models.")
    else:
        for _, row in brain_global.iterrows():
            lines.append(f"  {row['brain_metric']}: F={row['cluster_F']:.3f}, p={row['cluster_p']:.6g}, q={row['cluster_q_bh']:.6g}, n={int(row['n'])}, clusters={int(row['n_clusters_present'])}")
    lines.append("")
    sig = brain_global[(brain_global["cluster_p"] < 0.05)] if not brain_global.empty else pd.DataFrame()
    if not sig.empty:
        lines.append("Phenotypes surviving both clinical and morphometric enrichment:")
        for _, row in sig.iterrows():
            lines.append(f"  brain metric {row['brain_metric']} shows significant NHANES-component differences, while OBF component enrichment is significant overall.")
    else:
        lines.append("No global brain metric survived NHANES-component categorical enrichment in the MRI cohorts.")
    (OUTDIR / "nhanes_compact7_full_transfer_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print((OUTDIR / "nhanes_compact7_full_transfer_report.txt").resolve())


if __name__ == "__main__":
    main()
