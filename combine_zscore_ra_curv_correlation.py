from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr


BASE = Path(r"C:\shared\acc")
IN_CSV = BASE / "cross_dataset_results" / "circadian_metrics_vs_global_brain_merged.csv"
OUT_DIR = BASE / "cross_dataset_results"


def zscore_within_dataset(df: pd.DataFrame, col: str) -> pd.Series:
    s = pd.to_numeric(df[col], errors="coerce")
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for dataset, idx in df.groupby("dataset").groups.items():
        vals = s.loc[idx]
        sd = vals.std(ddof=0)
        if np.isfinite(sd) and sd > 0:
            out.loc[idx] = (vals - vals.mean()) / sd
    return out


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(IN_CSV)
    df["ra_z_within_dataset"] = zscore_within_dataset(df, "relative_amplitude")
    df["curv_z_within_dataset"] = zscore_within_dataset(df, "global_MeanCurv")
    df["age_z_within_dataset"] = zscore_within_dataset(df, "age")

    sub = df[["dataset", "subject", "male", "ra_z_within_dataset", "curv_z_within_dataset", "age_z_within_dataset"]].dropna().copy()

    pearson_r, pearson_p = pearsonr(sub["ra_z_within_dataset"], sub["curv_z_within_dataset"])
    spearman_rho, spearman_p = spearmanr(sub["ra_z_within_dataset"], sub["curv_z_within_dataset"])

    X = pd.DataFrame(
        {
            "age_z": sub["age_z_within_dataset"].astype(float),
            "male": pd.to_numeric(sub["male"], errors="coerce").astype(float),
            "dataset_ds006131": (sub["dataset"] == "ds006131").astype(float),
            "ra_z": sub["ra_z_within_dataset"].astype(float),
        }
    )
    X = sm.add_constant(X, has_constant="add")
    y = sub["curv_z_within_dataset"].astype(float)
    fit = sm.OLS(y, X).fit()

    sub.to_csv(OUT_DIR / "combined_zscore_ra_curv_subject_table.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "n": int(len(sub)),
                "pearson_r": float(pearson_r),
                "pearson_p": float(pearson_p),
                "spearman_rho": float(spearman_rho),
                "spearman_p": float(spearman_p),
                "reg_beta_ra_z": float(fit.params["ra_z"]),
                "reg_p_ra": float(fit.pvalues["ra_z"]),
                "reg_t_ra": float(fit.tvalues["ra_z"]),
                "reg_beta_age_z": float(fit.params["age_z"]),
                "reg_p_age": float(fit.pvalues["age_z"]),
                "reg_t_age": float(fit.tvalues["age_z"]),
                "reg_beta_male": float(fit.params["male"]),
                "reg_p_male": float(fit.pvalues["male"]),
                "reg_t_male": float(fit.tvalues["male"]),
                "reg_beta_dataset_ds006131": float(fit.params["dataset_ds006131"]),
                "reg_p_dataset_ds006131": float(fit.pvalues["dataset_ds006131"]),
                "reg_t_dataset_ds006131": float(fit.tvalues["dataset_ds006131"]),
                "reg_r2": float(fit.rsquared),
            }
        ]
    )
    summary.to_csv(OUT_DIR / "combined_zscore_ra_curv_summary.csv", index=False)

    report = [
        "Combined pooled RA vs global mean curvature after within-dataset z-scoring",
        f"n={len(sub)}",
        f"Pearson r={pearson_r:.4f}, p={pearson_p:.4g}",
        f"Spearman rho={spearman_rho:.4f}, p={spearman_p:.4g}",
        "",
        "OLS: curv_z ~ ra_z + age_z + male + dataset",
        f"ra_z: beta={fit.params['ra_z']:.4f}, t={fit.tvalues['ra_z']:.4f}, p={fit.pvalues['ra_z']:.4g}",
        f"age_z: beta={fit.params['age_z']:.4f}, t={fit.tvalues['age_z']:.4f}, p={fit.pvalues['age_z']:.4g}",
        f"male: beta={fit.params['male']:.4f}, t={fit.tvalues['male']:.4f}, p={fit.pvalues['male']:.4g}",
        f"dataset_ds006131: beta={fit.params['dataset_ds006131']:.4f}, t={fit.tvalues['dataset_ds006131']:.4f}, p={fit.pvalues['dataset_ds006131']:.4g}",
        f"R2={fit.rsquared:.4f}",
    ]
    (OUT_DIR / "combined_zscore_ra_curv_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
