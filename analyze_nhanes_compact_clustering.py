from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture


ROOT = Path(r"C:\shared\acc")
INFILE = ROOT / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
OUTDIR = ROOT / "cross_dataset_results"

FEATURES = [
    "relative_amplitude",
    "nighttime_mean",
    "l5_mean",
    "daytime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
]

SALIENT = [
    "age_years",
    "BMXBMI",
    "BMXWAIST",
    "sleep_hours",
    "phq9_total",
    "depression_positive",
    "obesity",
    "diabetes_yes",
]

DISPLAY = {
    "relative_amplitude": "RA",
    "nighttime_mean": "Nighttime mean",
    "l5_mean": "L5 mean",
    "daytime_mean": "Daytime mean",
    "active_hour_value": "Active-hour value",
    "day_night_ratio": "Day-night ratio",
    "hourly_entropy": "Hourly entropy",
    "age_years": "Age",
    "BMXBMI": "BMI",
    "BMXWAIST": "Waist",
    "sleep_hours": "Sleep hours",
    "phq9_total": "PHQ-9",
    "depression_positive": "Depression+",
    "obesity": "Obesity",
    "diabetes_yes": "Diabetes",
}


def winsorize_series(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    lo = s.quantile(lower)
    hi = s.quantile(upper)
    return s.clip(lo, hi)


def zscore_df(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        vals = df[col].astype(float)
        out[col] = (vals - vals.mean()) / vals.std(ddof=0)
    return out


def parallel_analysis(X: np.ndarray, n_iter: int = 200, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pca = PCA().fit(X)
    actual = pca.explained_variance_
    null_eigs = np.zeros((n_iter, X.shape[1]), dtype=float)
    for i in range(n_iter):
        Xp = X.copy()
        for j in range(X.shape[1]):
            Xp[:, j] = rng.permutation(Xp[:, j])
        null_eigs[i, :] = PCA().fit(Xp).explained_variance_
    null95 = np.percentile(null_eigs, 95, axis=0)
    n_keep = int(np.sum(actual > null95))
    n_keep = max(2, n_keep)
    return {
        "actual_eigenvalues": actual.tolist(),
        "null95_eigenvalues": null95.tolist(),
        "n_components_keep": n_keep,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "components": pca.components_,
        "pca_full": pca,
    }


def fit_gmm_grid(X: np.ndarray, seed: int = 42) -> pd.DataFrame:
    rows = []
    for cov in ["full", "diag", "tied", "spherical"]:
        for k in range(1, 9):
            gm = GaussianMixture(
                n_components=k,
                covariance_type=cov,
                n_init=10,
                random_state=seed,
                reg_covar=1e-6,
            )
            gm.fit(X)
            labels = gm.predict(X)
            sil = np.nan
            if k > 1 and len(np.unique(labels)) > 1:
                sil = silhouette_score(X, labels, metric="euclidean")
            rows.append(
                {
                    "covariance_type": cov,
                    "n_components": k,
                    "bic": gm.bic(X),
                    "aic": gm.aic(X),
                    "log_likelihood": gm.score(X) * len(X),
                    "silhouette": sil,
                }
            )
    return pd.DataFrame(rows).sort_values("bic")


def stability_subsample(X: np.ndarray, best_cov: str, best_k: int, full_labels: np.ndarray, n_iter: int = 60, frac: float = 0.8, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    n = X.shape[0]
    m = int(round(frac * n))
    for i in range(n_iter):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        gm = GaussianMixture(
            n_components=best_k,
            covariance_type=best_cov,
            n_init=5,
            random_state=seed + i + 1,
            reg_covar=1e-6,
        )
        gm.fit(X[idx])
        pred = gm.predict(X[idx])
        ari = adjusted_rand_score(full_labels[idx], pred) if best_k > 1 else np.nan
        rows.append({"iter": i + 1, "subsample_n": m, "ari_vs_full": ari})
    return pd.DataFrame(rows)


def summarize_clusters(df: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    tmp = df.copy()
    tmp["cluster"] = labels
    feature_centroids = tmp.groupby("cluster")[FEATURES].agg(["mean", "std", "median"])
    salient_rows = []
    for cluster, sub in tmp.groupby("cluster"):
        row = {"cluster": cluster, "n": len(sub)}
        for col in FEATURES + SALIENT:
            vals = sub[col].dropna()
            row[f"{col}_mean"] = vals.mean() if len(vals) else np.nan
            row[f"{col}_sd"] = vals.std(ddof=1) if len(vals) > 1 else np.nan
        salient_rows.append(row)
    salient = pd.DataFrame(salient_rows).sort_values("cluster")
    return feature_centroids, salient


def label_clusters(salient: pd.DataFrame) -> pd.DataFrame:
    df = salient.copy()
    feat_means = df[[f"{c}_mean" for c in FEATURES]].copy()
    feat_means.columns = FEATURES
    z = (feat_means - feat_means.mean()) / feat_means.std(ddof=0)
    names = []
    for _, r in z.iterrows():
        if r["relative_amplitude"] > 0.7 and r["nighttime_mean"] < -0.5 and r["daytime_mean"] > 0:
            nm = "rest_organized_active"
        elif r["relative_amplitude"] < -0.7 and r["nighttime_mean"] > 0.6 and r["hourly_entropy"] > 0.4:
            nm = "noisy_night_disorganized"
        elif r["daytime_mean"] < -0.7 and r["active_hour_value"] < -0.7 and r["day_night_ratio"] > 0:
            nm = "globally_low_compressed"
        elif r["daytime_mean"] > 0.6 and r["active_hour_value"] > 0.6 and r["relative_amplitude"] >= 0:
            nm = "daytime_activated"
        else:
            nm = "intermediate_mixed"
        names.append(nm)
    df["cluster_label"] = names
    return df


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INFILE)
    use = df[FEATURES + SALIENT + ["SEQN"]].copy()
    for col in FEATURES:
        use[col] = winsorize_series(use[col].astype(float))
    Xdf = zscore_df(use[FEATURES])
    X = Xdf.to_numpy()

    pa = parallel_analysis(X)
    n_keep = pa["n_components_keep"]
    pca = PCA(n_components=n_keep).fit(X)
    scores = pca.transform(X)

    loadings = pd.DataFrame(
        pca.components_.T,
        index=FEATURES,
        columns=[f"PC{i+1}" for i in range(n_keep)],
    )
    loadings.to_csv(OUTDIR / "nhanes_compact7_pca_loadings.csv")

    grid = fit_gmm_grid(scores)
    grid.to_csv(OUTDIR / "nhanes_compact7_gmm_model_grid.csv", index=False)
    best = grid.iloc[0]
    best_cov = str(best["covariance_type"])
    best_k = int(best["n_components"])

    gm = GaussianMixture(
        n_components=best_k,
        covariance_type=best_cov,
        n_init=20,
        random_state=42,
        reg_covar=1e-6,
    )
    gm.fit(scores)
    labels = gm.predict(scores)
    probs = gm.predict_proba(scores)
    stability = stability_subsample(scores, best_cov, best_k, labels)
    stability.to_csv(OUTDIR / "nhanes_compact7_gmm_stability.csv", index=False)

    subj = use.copy()
    subj = pd.concat([subj, Xdf.add_suffix("_z")], axis=1)
    for i in range(n_keep):
        subj[f"PC{i+1}"] = scores[:, i]
    subj["cluster"] = labels
    subj["cluster_prob_max"] = probs.max(axis=1)

    feature_centroids, salient = summarize_clusters(use, labels)
    feature_centroids.to_csv(OUTDIR / "nhanes_compact7_cluster_feature_centroids.csv")
    salient = label_clusters(salient)
    salient.to_csv(OUTDIR / "nhanes_compact7_cluster_salient_centroids.csv", index=False)

    label_map = dict(zip(salient["cluster"], salient["cluster_label"]))
    subj["cluster_label"] = subj["cluster"].map(label_map)
    subj.to_csv(OUTDIR / "nhanes_compact7_subject_clusters.csv", index=False)

    counts = subj.groupby(["cluster", "cluster_label"]).size().reset_index(name="n").sort_values("cluster")
    counts.to_csv(OUTDIR / "nhanes_compact7_cluster_counts.csv", index=False)

    summary = {
        "input_file": str(INFILE),
        "n_subjects": int(len(subj)),
        "features": FEATURES,
        "pca_components_kept": n_keep,
        "explained_variance_ratio_kept": pca.explained_variance_ratio_.tolist(),
        "parallel_analysis_actual": pa["actual_eigenvalues"],
        "parallel_analysis_null95": pa["null95_eigenvalues"],
        "best_model": {
            "covariance_type": best_cov,
            "n_components": best_k,
            "bic": float(best["bic"]),
            "aic": float(best["aic"]),
            "silhouette": None if pd.isna(best["silhouette"]) else float(best["silhouette"]),
        },
        "stability": {
            "mean_ari_vs_full": float(stability["ari_vs_full"].mean()) if best_k > 1 else None,
            "sd_ari_vs_full": float(stability["ari_vs_full"].std(ddof=1)) if best_k > 1 else None,
        },
    }
    with open(OUTDIR / "nhanes_compact7_clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = []
    lines.append("NHANES compact shared-feature clustering")
    lines.append("")
    lines.append(f"Input: {INFILE}")
    lines.append(f"n = {len(subj)}")
    lines.append(f"Features: {', '.join(FEATURES)}")
    lines.append("")
    lines.append("Parallel analysis")
    lines.append(f"  Components retained: {n_keep}")
    lines.append(f"  Explained variance kept: {', '.join(f'{x:.3f}' for x in pca.explained_variance_ratio_)}")
    lines.append("")
    lines.append("Best GMM by BIC")
    lines.append(f"  covariance_type = {best_cov}")
    lines.append(f"  n_components = {best_k}")
    lines.append(f"  BIC = {best['bic']:.2f}")
    if not pd.isna(best["silhouette"]):
        lines.append(f"  silhouette = {best['silhouette']:.3f}")
    if best_k > 1:
        lines.append(f"  bootstrap/subsample stability ARI mean = {stability['ari_vs_full'].mean():.3f}")
        lines.append(f"  bootstrap/subsample stability ARI sd = {stability['ari_vs_full'].std(ddof=1):.3f}")
    lines.append("")
    lines.append("Cluster counts")
    for _, row in counts.iterrows():
        lines.append(f"  cluster {int(row['cluster'])} | {row['cluster_label']} | n={int(row['n'])}")
    lines.append("")
    lines.append("Salient centroids")
    for _, row in salient.sort_values("cluster").iterrows():
        lines.append(f"  cluster {int(row['cluster'])} | {row['cluster_label']} | n={int(row['n'])}")
        for col in FEATURES + SALIENT:
            m = row.get(f"{col}_mean", np.nan)
            if np.isfinite(m):
                lines.append(f"    {DISPLAY.get(col, col)} mean = {m:.3f}")
    (OUTDIR / "nhanes_compact7_clustering_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print((OUTDIR / "nhanes_compact7_clustering_report.txt").resolve())


if __name__ == "__main__":
    main()
