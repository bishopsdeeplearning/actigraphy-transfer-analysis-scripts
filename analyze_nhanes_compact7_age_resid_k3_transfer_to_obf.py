from __future__ import annotations

from pathlib import Path
import json
import math
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway, kruskal
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


ROOT = Path(r"C:\shared\acc")
NHANES_FILE = ROOT / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
OBF_METRICS_FILE = ROOT / "obf_metric_analysis" / "subject_metrics.csv"
OBF_INFO_DIR = ROOT / "OBF-Psychiatric Dataset" / "OBF-Psychiatric Dataset"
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

OBF_INFO_FILES = {
    "control": OBF_INFO_DIR / "control-info.csv",
    "adhd": OBF_INFO_DIR / "adhd-info.csv",
    "clinical": OBF_INFO_DIR / "clinical-info.csv",
    "depression": OBF_INFO_DIR / "depression-info.csv",
    "schizophrenia": OBF_INFO_DIR / "schizophrenia-info.csv",
}


def winsor_bounds(s: pd.Series, qlo: float = 0.01, qhi: float = 0.99) -> tuple[float, float]:
    return float(s.quantile(qlo)), float(s.quantile(qhi))


def fit_age_model(y: pd.Series, age: pd.Series) -> tuple[float, float]:
    ok = y.notna() & age.notna()
    x = age.loc[ok].astype(float).to_numpy()
    yy = y.loc[ok].astype(float).to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    return float(beta[0]), float(beta[1])


def age_residualize(values: pd.Series, age: pd.Series, intercept: float, slope: float) -> pd.Series:
    out = pd.Series(np.nan, index=values.index, dtype=float)
    ok = values.notna() & age.notna()
    out.loc[ok] = values.loc[ok].astype(float) - (intercept + slope * age.loc[ok].astype(float))
    return out


def parse_age_bin(value: object) -> float:
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return np.nan
    if len(nums) == 1:
        return nums[0]
    return float(sum(nums[:2]) / 2.0)


def clean_cluster_label(row: pd.Series) -> str:
    ra = row["relative_amplitude"]
    night = row["nighttime_mean"]
    daytime = row["daytime_mean"]
    ratio = row["day_night_ratio"]
    entropy = row["hourly_entropy"]
    if ra < 0.68 and night > 260 and ratio < 3.2 and entropy > 0.94:
        return "noisy_night_disorganized"
    if ra > 0.81 and night < 120 and ratio > 6.0 and entropy < 0.89:
        return "structured_high_RA"
    if daytime < 650 and night < 140:
        return "compressed_low_output"
    return "intermediate_mixed"


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = n * max(min(r - 1, c - 1), 1)
    return float(math.sqrt(chi2 / denom))


def load_obf_age_table() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for cohort, path in OBF_INFO_FILES.items():
        df = pd.read_csv(path)
        subj_col = "number" if "number" in df.columns else df.columns[0]
        age_col = "age" if "age" in df.columns else None
        gender_col = "gender" if "gender" in df.columns else None
        keep = pd.DataFrame({
            "cohort": cohort,
            "subject": df[subj_col].astype(str),
            "age_bin": df[age_col] if age_col else np.nan,
            "obf_gender": df[gender_col] if gender_col else np.nan,
        })
        keep["age_years_mid"] = keep["age_bin"].map(parse_age_bin)
        rows.append(keep)
    out = pd.concat(rows, ignore_index=True)
    return out


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    nh = pd.read_csv(NHANES_FILE)
    obf = pd.read_csv(OBF_METRICS_FILE)
    obf_age = load_obf_age_table()
    obf = obf.merge(obf_age, on=["cohort", "subject"], how="left", validate="one_to_one")

    nh_age = nh["age_years"].astype(float)
    nh_fit = nh[["SEQN", "age_years"] + FEATURES].copy()

    bounds: dict[str, tuple[float, float]] = {}
    age_models: dict[str, tuple[float, float]] = {}
    resid_stats: dict[str, tuple[float, float]] = {}

    nh_resid = pd.DataFrame(index=nh_fit.index)
    for feat in FEATURES:
        lo, hi = winsor_bounds(nh_fit[feat].astype(float))
        bounds[feat] = (lo, hi)
        clipped = nh_fit[feat].astype(float).clip(lo, hi)
        intercept, slope = fit_age_model(clipped, nh_age)
        age_models[feat] = (intercept, slope)
        resid = age_residualize(clipped, nh_age, intercept, slope)
        nh_resid[feat] = resid
        resid_mean = float(resid.mean())
        resid_sd = float(resid.std(ddof=0))
        resid_stats[feat] = (resid_mean, resid_sd)

    nh_z = pd.DataFrame(index=nh_resid.index)
    for feat in FEATURES:
        mean_, sd_ = resid_stats[feat]
        nh_z[feat] = (nh_resid[feat] - mean_) / sd_

    pca = PCA(n_components=2, random_state=42)
    nh_scores = pca.fit_transform(nh_z.to_numpy())
    gmm = GaussianMixture(
        n_components=3,
        covariance_type="diag",
        n_init=20,
        random_state=42,
        reg_covar=1e-6,
    )
    gmm.fit(nh_scores)
    nh_labels = gmm.predict(nh_scores)
    nh_probs = gmm.predict_proba(nh_scores)

    nh_out = nh_fit.copy()
    nh_out["PC1"] = nh_scores[:, 0]
    nh_out["PC2"] = nh_scores[:, 1]
    nh_out["cluster"] = nh_labels
    nh_out["cluster_prob_max"] = nh_probs.max(axis=1)
    for i in range(3):
        nh_out[f"cluster_prob_{i}"] = nh_probs[:, i]
    for feat in FEATURES:
        nh_out[f"{feat}_age_resid"] = nh_resid[feat]
        nh_out[f"{feat}_age_resid_z"] = nh_z[feat]

    nh_cent = nh_out.groupby("cluster")[FEATURES + ["age_years"]].mean().reset_index()
    nh_cent["cluster_n"] = nh_out["cluster"].value_counts().sort_index().values
    nh_cent["cluster_label"] = nh_cent.apply(clean_cluster_label, axis=1)
    label_map = dict(zip(nh_cent["cluster"], nh_cent["cluster_label"]))

    for feat in FEATURES:
        lo, hi = bounds[feat]
        obf[f"{feat}_clipped"] = obf[feat].astype(float).clip(lo, hi)
        intercept, slope = age_models[feat]
        obf[f"{feat}_age_resid"] = age_residualize(obf[f"{feat}_clipped"], obf["age_years_mid"], intercept, slope)
        mean_, sd_ = resid_stats[feat]
        obf[f"{feat}_age_resid_z"] = (obf[f"{feat}_age_resid"] - mean_) / sd_

    obf_z = obf[[f"{feat}_age_resid_z" for feat in FEATURES]].copy()
    obf_z.columns = FEATURES
    ok = obf_z.notna().all(axis=1)
    obf_scores = np.full((len(obf), 2), np.nan)
    obf_probs = np.full((len(obf), 3), np.nan)
    obf_labels = np.full(len(obf), -1, dtype=int)
    if ok.any():
        transformed = pca.transform(obf_z.loc[ok].to_numpy())
        obf_scores[ok.to_numpy(), :] = transformed
        obf_probs[ok.to_numpy(), :] = gmm.predict_proba(transformed)
        obf_labels[ok.to_numpy()] = gmm.predict(transformed)

    obf["PC1"] = obf_scores[:, 0]
    obf["PC2"] = obf_scores[:, 1]
    obf["cluster"] = obf_labels
    obf["cluster_label"] = obf["cluster"].map(label_map)
    obf["cluster_prob_max"] = np.nanmax(obf_probs, axis=1)
    for i in range(3):
        obf[f"cluster_prob_{i}"] = obf_probs[:, i]

    usable = obf.loc[ok].copy()
    counts = pd.crosstab(usable["cohort"], usable["cluster"])
    chi2, p, dof, expected = chi2_contingency(counts)
    stdresid = (counts - expected) / np.sqrt(expected)
    stats = pd.DataFrame([{
        "n_subjects": int(len(usable)),
        "chi2": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "cramers_v": cramers_v(chi2, int(counts.to_numpy().sum()), counts.shape[0], counts.shape[1]),
    }])

    rowprops = counts.div(counts.sum(axis=1), axis=0)
    posterior_summary = usable.groupby("cohort")[[f"cluster_prob_{i}" for i in range(3)] + ["cluster_prob_max", "PC1", "PC2"]].mean().reset_index()

    pc_tests = []
    for score in ["PC1", "PC2"]:
        groups = [g[score].dropna().to_numpy() for _, g in usable.groupby("cohort")]
        if all(len(x) > 1 for x in groups):
            f_stat, f_p = f_oneway(*groups)
            h_stat, h_p = kruskal(*groups)
            pc_tests.append({"score": score, "anova_p": float(f_p), "kruskal_p": float(h_p), "anova_F": float(f_stat), "kruskal_H": float(h_stat)})
    pc_tests_df = pd.DataFrame(pc_tests)

    nh_cent.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_centroids_clean.csv", index=False)
    nh_out.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_subject_clusters_clean.csv", index=False)
    usable.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_obf_subject_projection.csv", index=False)
    counts.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_obf_cohort_by_cluster_counts.csv")
    rowprops.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_obf_cohort_by_cluster_rowprops.csv")
    stdresid.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_obf_cohort_by_cluster_stdresid.csv")
    stats.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_obf_cohort_by_cluster_stats.csv", index=False)
    posterior_summary.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_obf_cohort_posterior_summary.csv", index=False)
    pc_tests_df.to_csv(OUTDIR / "nhanes_compact7_age_resid_k3_obf_pc_tests.csv", index=False)

    summary = {
        "features": FEATURES,
        "nhanes_n": int(len(nh_out)),
        "obf_n_usable": int(len(usable)),
        "age_residualization": "linear residualization on age with NHANES-fitted feature-specific coefficients",
        "gmm_k": 3,
        "gmm_covariance_type": "diag",
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "chi2": float(chi2),
        "p_value": float(p),
        "cramers_v": float(stats.loc[0, "cramers_v"]),
    }
    (OUTDIR / "nhanes_compact7_age_resid_k3_obf_transfer_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    lines = []
    lines.append("NHANES compact-7 age-residualized k=3 transfer to OBF")
    lines.append(f"NHANES n = {len(nh_out)}")
    lines.append(f"OBF usable n = {len(usable)} / {len(obf)}")
    lines.append(f"Explained variance: PC1={pca.explained_variance_ratio_[0]:.3f}, PC2={pca.explained_variance_ratio_[1]:.3f}")
    lines.append("")
    lines.append("NHANES cluster centroids")
    for _, r in nh_cent.sort_values("cluster").iterrows():
        lines.append(f"cluster {int(r['cluster'])} | {r['cluster_label']} | n={int(r['cluster_n'])}")
        for feat in FEATURES:
            lines.append(f"  {feat}: {float(r[feat]):.3f}")
        lines.append(f"  age_years: {float(r['age_years']):.3f}")
        lines.append("")
    lines.append("OBF cohort x cluster enrichment")
    lines.append(f"chi2 = {chi2:.6f}")
    lines.append(f"p = {p:.6g}")
    lines.append(f"Cramer's V = {float(stats.loc[0, 'cramers_v']):.6f}")
    lines.append("")
    lines.append("Counts")
    lines.append(counts.to_string())
    lines.append("")
    lines.append("Standardized residuals")
    lines.append(stdresid.round(3).to_string())
    lines.append("")
    if not pc_tests_df.empty:
        lines.append("Transferred continuous score tests")
        lines.append(pc_tests_df.round(6).to_string(index=False))
    (OUTDIR / "nhanes_compact7_age_resid_k3_obf_transfer_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print((OUTDIR / "nhanes_compact7_age_resid_k3_obf_transfer_report.txt").resolve())


if __name__ == "__main__":
    main()
