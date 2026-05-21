from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

GLOBAL_BRAIN = OUT_DIR / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"
NPJ_FEATURES = OUT_DIR / "nhanes_phenotypes_applied_to_npj.csv"
DS_FEATURES = OUT_DIR / "nhanes_phenotypes_applied_to_ds006131.csv"

FEATURES = ["active_hour_value", "active_quiet_amplitude", "m10_mean", "daytime_mean"]
BRAIN_METRICS = ["global_GrayVol", "gray_fraction", "global_ThickAvg", "global_MeanCurv"]


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return pd.Series(np.nan, index=s.index, dtype=float)
    return (s - s.mean()) / sd


def bh(series: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index, dtype=float)
    mask = series.notna()
    if mask.any():
        out.loc[mask] = multipletests(series.loc[mask], method="fdr_bh")[1]
    return out


def fit_within_dataset(df: pd.DataFrame, feature: str, brain_metric: str) -> dict[str, object]:
    sub = df[[feature, brain_metric, "age", "male"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    if n < 10 or sub[feature].nunique() < 2 or sub[brain_metric].nunique() < 2:
        return {"feature": feature, "brain_metric": brain_metric, "n": n}

    work = pd.DataFrame(
        {
            "y_z": zscore(sub[brain_metric]),
            "feature_z": zscore(sub[feature]),
            "age_z": zscore(sub["age"]),
            "male": pd.to_numeric(sub["male"], errors="coerce"),
        }
    ).dropna()
    n = len(work)
    if n < 10 or work["feature_z"].nunique() < 2 or work["age_z"].nunique() < 2 or work["male"].nunique() < 2:
        return {"feature": feature, "brain_metric": brain_metric, "n": n}

    X = sm.add_constant(work[["feature_z", "age_z", "male"]], has_constant="add")
    fit = sm.OLS(work["y_z"], X).fit()
    return {
        "feature": feature,
        "brain_metric": brain_metric,
        "n": n,
        "beta_feature_z": float(fit.params["feature_z"]),
        "p_feature": float(fit.pvalues["feature_z"]),
        "t_feature": float(fit.tvalues["feature_z"]),
        "beta_age_z": float(fit.params["age_z"]),
        "p_age": float(fit.pvalues["age_z"]),
        "t_age": float(fit.tvalues["age_z"]),
        "beta_male": float(fit.params["male"]),
        "p_male": float(fit.pvalues["male"]),
        "t_male": float(fit.tvalues["male"]),
        "r2": float(fit.rsquared),
        "feature_stronger_than_age": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["age_z"])),
        "feature_stronger_than_sex": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["male"])),
        "feature_stronger_than_both": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["age_z"])) and abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["male"])),
    }


def fit_pooled(df: pd.DataFrame, feature: str, brain_metric: str) -> dict[str, object]:
    sub = df[["dataset", feature, brain_metric, "age", "male"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    if n < 20 or sub[feature].nunique() < 2 or sub[brain_metric].nunique() < 2:
        return {"feature": feature, "brain_metric": brain_metric, "n": n}

    sub["feature_z_within_dataset"] = np.nan
    sub["brain_z_within_dataset"] = np.nan
    sub["age_z_within_dataset"] = np.nan
    for dataset, idx in sub.groupby("dataset").groups.items():
        sub.loc[idx, "feature_z_within_dataset"] = zscore(sub.loc[idx, feature])
        sub.loc[idx, "brain_z_within_dataset"] = zscore(sub.loc[idx, brain_metric])
        sub.loc[idx, "age_z_within_dataset"] = zscore(sub.loc[idx, "age"])

    work = sub.dropna(subset=["feature_z_within_dataset", "brain_z_within_dataset", "age_z_within_dataset", "male"]).copy()
    n = len(work)
    if n < 20 or work["feature_z_within_dataset"].nunique() < 2:
        return {"feature": feature, "brain_metric": brain_metric, "n": n}

    X = pd.DataFrame(
        {
            "feature_z": work["feature_z_within_dataset"].astype(float),
            "age_z": work["age_z_within_dataset"].astype(float),
            "male": pd.to_numeric(work["male"], errors="coerce").astype(float),
            "dataset_ds006131": (work["dataset"] == "ds006131").astype(float),
        }
    )
    X = sm.add_constant(X, has_constant="add")
    fit = sm.OLS(work["brain_z_within_dataset"].astype(float), X).fit()
    return {
        "feature": feature,
        "brain_metric": brain_metric,
        "n": n,
        "beta_feature_z": float(fit.params["feature_z"]),
        "p_feature": float(fit.pvalues["feature_z"]),
        "t_feature": float(fit.tvalues["feature_z"]),
        "beta_age_z": float(fit.params["age_z"]),
        "p_age": float(fit.pvalues["age_z"]),
        "t_age": float(fit.tvalues["age_z"]),
        "beta_male": float(fit.params["male"]),
        "p_male": float(fit.pvalues["male"]),
        "t_male": float(fit.tvalues["male"]),
        "beta_dataset": float(fit.params["dataset_ds006131"]),
        "p_dataset": float(fit.pvalues["dataset_ds006131"]),
        "t_dataset": float(fit.tvalues["dataset_ds006131"]),
        "r2": float(fit.rsquared),
        "feature_stronger_than_age": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["age_z"])),
        "feature_stronger_than_sex": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["male"])),
        "feature_stronger_than_both": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["age_z"])) and abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["male"])),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    brain = pd.read_csv(GLOBAL_BRAIN)
    npj = pd.read_csv(NPJ_FEATURES)
    ds = pd.read_csv(DS_FEATURES)

    feature_df = pd.concat(
        [
            npj[["dataset", "subject", *FEATURES]],
            ds[["dataset", "subject", *FEATURES]],
        ],
        ignore_index=True,
    )
    merged = brain.merge(feature_df, on=["dataset", "subject"], how="inner")
    merged.to_csv(OUT_DIR / "core_shared_features_vs_global_brain_merged.csv", index=False)

    within_rows = []
    for dataset_name in ["npj", "ds006131"]:
        sub = merged[merged["dataset"] == dataset_name].copy()
        for feature in FEATURES:
            for brain_metric in BRAIN_METRICS:
                row = fit_within_dataset(sub, feature, brain_metric)
                row["dataset"] = dataset_name
                within_rows.append(row)
    within = pd.DataFrame(within_rows)
    within["q_value_bh"] = np.nan
    for dataset_name in ["npj", "ds006131"]:
        mask = within["dataset"] == dataset_name
        within.loc[mask, "q_value_bh"] = bh(pd.to_numeric(within.loc[mask, "p_feature"], errors="coerce")).to_numpy()
    within.to_csv(OUT_DIR / "core_shared_features_vs_global_brain_individual.csv", index=False)

    pooled_rows = []
    for feature in FEATURES:
        for brain_metric in BRAIN_METRICS:
            pooled_rows.append(fit_pooled(merged.copy(), feature, brain_metric))
    pooled = pd.DataFrame(pooled_rows)
    pooled["dataset"] = "pooled"
    pooled["q_value_bh"] = bh(pd.to_numeric(pooled["p_feature"], errors="coerce"))
    pooled.to_csv(OUT_DIR / "core_shared_features_vs_global_brain_pooled.csv", index=False)

    summary_rows = []
    for dataset_name in ["npj", "ds006131"]:
        sub = within[within["dataset"] == dataset_name].dropna(subset=["p_feature"]).sort_values(["q_value_bh", "p_feature"])
        summary_rows.extend(sub.head(8).to_dict("records"))
    summary_rows.extend(pooled.dropna(subset=["p_feature"]).sort_values(["q_value_bh", "p_feature"]).head(8).to_dict("records"))
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "core_shared_features_vs_global_brain_top_hits.csv", index=False)

    lines = []
    lines.append("Core shared actigraphy features vs global brain metrics")
    lines.append("")
    for dataset_name in ["npj", "ds006131"]:
        lines.append(dataset_name)
        sub = within[within["dataset"] == dataset_name].dropna(subset=["p_feature"]).sort_values(["q_value_bh", "p_feature"])
        for _, row in sub.head(8).iterrows():
            lines.append(
                f"  {row['feature']} -> {row['brain_metric']}: beta={row['beta_feature_z']:.3f}, p={row['p_feature']:.4g}, "
                f"q={row['q_value_bh']:.4g}, t={row['t_feature']:.3f}, stronger_than_both={row['feature_stronger_than_both']}"
            )
        lines.append("")

    lines.append("pooled")
    sub = pooled.dropna(subset=["p_feature"]).sort_values(["q_value_bh", "p_feature"])
    for _, row in sub.head(8).iterrows():
        lines.append(
            f"  {row['feature']} -> {row['brain_metric']}: beta={row['beta_feature_z']:.3f}, p={row['p_feature']:.4g}, "
            f"q={row['q_value_bh']:.4g}, t={row['t_feature']:.3f}, stronger_than_both={row['feature_stronger_than_both']}"
        )

    report_path = OUT_DIR / "core_shared_features_vs_global_brain_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
