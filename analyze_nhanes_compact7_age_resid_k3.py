from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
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


def winsorize(s: pd.Series, qlo: float = 0.01, qhi: float = 0.99) -> pd.Series:
    lo = s.quantile(qlo)
    hi = s.quantile(qhi)
    return s.clip(lo, hi)


def residualize_on_age(y: pd.Series, age: pd.Series) -> pd.Series:
    ok = y.notna() & age.notna()
    out = pd.Series(np.nan, index=y.index, dtype=float)
    if ok.sum() < 3:
        return out
    x = age.loc[ok].astype(float).to_numpy()
    yy = y.loc[ok].astype(float).to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    fitted = X @ beta
    out.loc[ok] = yy - fitted
    return out


def zscore_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        vals = df[c].astype(float)
        out[c] = (vals - vals.mean()) / vals.std(ddof=0)
    return out


def label_clusters(cent: pd.DataFrame) -> pd.DataFrame:
    z = cent[FEATURES].copy()
    z = (z - z.mean()) / z.std(ddof=0)
    names = []
    for _, r in z.iterrows():
        if r["relative_amplitude"] > 0.6 and r["daytime_mean"] > 0.4 and r["nighttime_mean"] < 0:
            nm = "rest_organized_active"
        elif r["relative_amplitude"] < -0.6 and r["nighttime_mean"] > 0.6 and r["hourly_entropy"] > 0.3:
            nm = "noisy_night_disorganized"
        else:
            nm = "intermediate_mixed"
        names.append(nm)
    out = cent.copy()
    out["cluster_label"] = names
    return out


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INFILE)
    cols = ["SEQN", "age_years"] + FEATURES + SALIENT
    cols = list(dict.fromkeys(cols))
    use = df[cols].copy()
    for c in FEATURES:
        use[c] = winsorize(use[c].astype(float))
        use[f"{c}_age_resid"] = residualize_on_age(use[c], use["age_years"])

    resid = use[[f"{c}_age_resid" for c in FEATURES]].copy()
    resid.columns = FEATURES
    resid_z = zscore_cols(resid)

    pca = PCA(n_components=2, random_state=42)
    scores = pca.fit_transform(resid_z.to_numpy())
    gm = GaussianMixture(n_components=3, covariance_type="diag", n_init=20, random_state=42, reg_covar=1e-6)
    gm.fit(scores)
    labels = gm.predict(scores)
    probs = gm.predict_proba(scores)

    subj = use.copy()
    subj = pd.concat([subj, resid.add_suffix("_age_resid"), resid_z.add_suffix("_age_resid_z")], axis=1)
    subj["PC1"] = scores[:, 0]
    subj["PC2"] = scores[:, 1]
    subj["cluster"] = labels
    subj["cluster_prob_max"] = probs.max(axis=1)
    for i in range(probs.shape[1]):
        subj[f"cluster_prob_{i}"] = probs[:, i]

    rows = []
    for cl, sub in subj.groupby("cluster"):
        row = {"cluster": int(cl), "n": len(sub)}
        for c in FEATURES:
            row[c] = sub[c].mean()
            row[f"{c}_age_resid_mean"] = sub[f"{c}_age_resid"].mean()
        for c in SALIENT:
            row[c] = sub[c].mean()
        rows.append(row)
    cent = pd.DataFrame(rows).sort_values("cluster")
    cent = label_clusters(cent)
    label_map = dict(zip(cent["cluster"], cent["cluster_label"]))
    subj["cluster_label"] = subj["cluster"].map(label_map)

    subj.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_subject_clusters.csv", index=False)
    cent.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_centroids.csv", index=False)
    pd.DataFrame({
        "feature": FEATURES,
        "PC1_loading": pca.components_[0],
        "PC2_loading": pca.components_[1],
    }).to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_pca_loadings.csv", index=False)
    pd.DataFrame({
        "cluster": sorted(subj["cluster"].unique()),
        "count": subj["cluster"].value_counts().sort_index().values,
    }).to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_counts.csv", index=False)

    summary = {
        "input_file": str(INFILE),
        "features": FEATURES,
        "residualized_on": "age_years",
        "model": "GaussianMixture",
        "n_components": 3,
        "covariance_type": "diag",
        "pca_dims": 2,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }
    (OUTDIR / "nhanes_compact7_age_resid_k3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = []
    lines.append("NHANES compact-7 age-residualized clustering (k=3)")
    lines.append(f"n = {len(subj)}")
    lines.append(f"Explained variance: PC1={pca.explained_variance_ratio_[0]:.3f}, PC2={pca.explained_variance_ratio_[1]:.3f}")
    lines.append("")
    for _, r in cent.iterrows():
        lines.append(f"cluster {int(r['cluster'])} | {r['cluster_label']} | n={int(r['n'])}")
        for c in FEATURES:
            mean_val = float(np.asarray(r[c]).reshape(-1)[0])
            resid_val = float(np.asarray(r[f'{c}_age_resid_mean']).reshape(-1)[0])
            lines.append(f"  {c}: mean={mean_val:.3f}, age-resid mean={resid_val:.3f}")
        for c in SALIENT:
            if pd.notna(r[c]):
                val = float(np.asarray(r[c]).reshape(-1)[0])
                lines.append(f"  {c}: mean={val:.3f}")
        lines.append("")
    (OUTDIR / "nhanes_compact7_age_resid_k3_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print((OUTDIR / "nhanes_compact7_age_resid_k3_report.txt").resolve())


if __name__ == "__main__":
    main()
