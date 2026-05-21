from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f_oneway
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests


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

NHANES_EXTERNAL_CONT = [
    "BMXWAIST",
    "BMXBMI",
    "sleep_hours",
    "phq9_total",
    "systolic_avg",
    "diastolic_avg",
    "income_pir",
]
NHANES_EXTERNAL_BIN = [
    "obesity",
    "diabetes_yes",
    "hypertension",
    "depression_positive",
    "sleep_disorder",
    "sleep_trouble",
    "female",
]
OBF_COMPONENTS = [
    "relative_amplitude",
    "quietest_hour_value",
    "nighttime_mean",
    "l5_mean",
    "active_quiet_amplitude",
    "day_night_ratio",
    "hourly_entropy",
]


def zscore_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        sd = s.std(ddof=0)
        out[col] = (s - s.mean()) / sd if np.isfinite(sd) and sd > 0 else np.nan
    return out


def bh(series: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index, dtype=float)
    mask = series.notna()
    if mask.any():
        out.loc[mask] = multipletests(series.loc[mask], method="fdr_bh")[1]
    return out


def sem(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) < 2:
        return np.nan
    return float(values.std(ddof=1) / np.sqrt(len(values)))


def eta_squared(groups: list[pd.Series]) -> float:
    arrays = [pd.to_numeric(g, errors="coerce").dropna().to_numpy(dtype=float) for g in groups]
    arrays = [a for a in arrays if len(a) > 0]
    if not arrays:
        return np.nan
    grand = np.concatenate(arrays)
    grand_mean = float(np.mean(grand))
    ss_between = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in arrays)
    ss_total = float(np.sum((grand - grand_mean) ** 2))
    return float(ss_between / ss_total) if ss_total > 0 else np.nan


def learn_nh_pc2(nh: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    nh_sub = nh.dropna(subset=FEATURES).copy()
    X = zscore_frame(nh_sub, FEATURES)
    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(X[FEATURES])
    nh_sub["pc2_raw"] = pcs[:, 1]
    orient_signal = (
        pd.to_numeric(nh_sub["quietest_hour_clock"], errors="coerce").corr(nh_sub["pc2_raw"])
        + pd.to_numeric(nh_sub["nighttime_mean"], errors="coerce").corr(nh_sub["pc2_raw"])
    )
    if orient_signal < 0:
        nh_sub["nh_pc2"] = -nh_sub["pc2_raw"]
        loadings = -pca.components_[1]
    else:
        nh_sub["nh_pc2"] = nh_sub["pc2_raw"]
        loadings = pca.components_[1]
    return nh_sub, loadings


def project_pc2(df: pd.DataFrame, loadings: np.ndarray) -> pd.DataFrame:
    sub = df.dropna(subset=FEATURES).copy()
    Z = zscore_frame(sub, FEATURES)
    sub["nh_pc2"] = Z[FEATURES].to_numpy() @ loadings
    return sub


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    nh = pd.read_csv(NHANES)
    obf = pd.read_csv(OBF)

    nh_sub, pc2_loadings = learn_nh_pc2(nh)
    load_df = pd.DataFrame({"feature": FEATURES, "nh_pc2_loading": pc2_loadings}).sort_values(
        "nh_pc2_loading", key=lambda s: s.abs(), ascending=False
    )
    load_df.to_csv(OUT_DIR / "rest_axis_nhanes_pc2_loadings.csv", index=False)

    # NHANES external validity adjusted for age
    nh_rows = []
    for var in NHANES_EXTERNAL_CONT:
        sub = nh_sub[[var, "nh_pc2", "age_years"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
        if len(sub) < 100:
            continue
        work = pd.DataFrame(
            {
                "y_z": zscore_frame(sub, [var])[var],
                "score_z": zscore_frame(sub, ["nh_pc2"])["nh_pc2"],
                "age_z": zscore_frame(sub, ["age_years"])["age_years"],
            }
        ).dropna()
        X = sm.add_constant(work[["score_z", "age_z"]], has_constant="add")
        fit = sm.OLS(work["y_z"], X).fit()
        nh_rows.append(
            {
                "variable": var,
                "type": "continuous",
                "n": int(len(work)),
                "beta_score_z": float(fit.params["score_z"]),
                "p_score": float(fit.pvalues["score_z"]),
                "t_score": float(fit.tvalues["score_z"]),
            }
        )
    for var in NHANES_EXTERNAL_BIN:
        sub = nh_sub[[var, "nh_pc2", "age_years"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
        sub = sub[sub[var].isin([0, 1])].copy()
        if len(sub) < 100 or sub[var].nunique() < 2:
            continue
        work = pd.DataFrame(
            {
                "y": pd.to_numeric(sub[var], errors="coerce"),
                "score_z": zscore_frame(sub, ["nh_pc2"])["nh_pc2"],
                "age_z": zscore_frame(sub, ["age_years"])["age_years"],
            }
        ).dropna()
        X = sm.add_constant(work[["score_z", "age_z"]], has_constant="add")
        fit = sm.Logit(work["y"], X).fit(disp=0, maxiter=200)
        nh_rows.append(
            {
                "variable": var,
                "type": "binary",
                "n": int(len(work)),
                "beta_score_z": float(fit.params["score_z"]),
                "p_score": float(fit.pvalues["score_z"]),
                "t_score": float(fit.tvalues["score_z"]),
                "or_per_sd": float(np.exp(fit.params["score_z"])),
            }
        )
    nh_assoc = pd.DataFrame(nh_rows).sort_values("p_score").reset_index(drop=True)
    nh_assoc["q_value_bh"] = bh(pd.to_numeric(nh_assoc["p_score"], errors="coerce"))
    nh_assoc.to_csv(OUT_DIR / "rest_axis_nhanes_external_associations.csv", index=False)

    # OBF projection and group separation
    obf_proj = project_pc2(obf, pc2_loadings)
    obf_proj.to_csv(OUT_DIR / "rest_axis_obf_subject_scores.csv", index=False)

    groups = [obf_proj.loc[obf_proj["cohort"] == c, "nh_pc2"].dropna() for c in ["adhd", "clinical", "control", "depression", "schizophrenia"]]
    f_stat, p_value = f_oneway(*groups)
    cohort_summary = (
        obf_proj.groupby("cohort")["nh_pc2"]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )
    cohort_summary["sem"] = obf_proj.groupby("cohort")["nh_pc2"].apply(sem).to_numpy()
    cohort_summary.to_csv(OUT_DIR / "rest_axis_obf_cohort_summary.csv", index=False)

    component_summary = (
        obf_proj.groupby("cohort")[OBF_COMPONENTS + ["nh_pc2"]]
        .mean(numeric_only=True)
        .reset_index()
    )
    component_summary.to_csv(OUT_DIR / "rest_axis_obf_component_summary.csv", index=False)

    # pairwise control contrasts
    contrasts = []
    control = obf_proj.loc[obf_proj["cohort"] == "control", "nh_pc2"].dropna()
    for cohort in ["adhd", "clinical", "depression", "schizophrenia"]:
        vals = obf_proj.loc[obf_proj["cohort"] == cohort, "nh_pc2"].dropna()
        sub = pd.DataFrame(
            {
                "score": pd.concat([control, vals], ignore_index=True),
                "case": [0] * len(control) + [1] * len(vals),
            }
        )
        X = sm.add_constant(sub["case"], has_constant="add")
        fit = sm.OLS(sub["score"], X).fit()
        pooled_sd = sub["score"].std(ddof=1)
        d = (vals.mean() - control.mean()) / pooled_sd if np.isfinite(pooled_sd) and pooled_sd > 0 else np.nan
        contrasts.append(
            {
                "contrast": f"{cohort}_vs_control",
                "beta_case": float(fit.params["case"]),
                "p_value": float(fit.pvalues["case"]),
                "t_value": float(fit.tvalues["case"]),
                "cohens_d": float(d),
                "mean_case": float(vals.mean()),
                "mean_control": float(control.mean()),
            }
        )
    contrasts = pd.DataFrame(contrasts).sort_values("p_value").reset_index(drop=True)
    contrasts["q_value_bh"] = bh(pd.to_numeric(contrasts["p_value"], errors="coerce"))
    contrasts.to_csv(OUT_DIR / "rest_axis_obf_control_contrasts.csv", index=False)

    # write report
    lines = []
    lines.append("Rest-organization / low-RA axis exploration")
    lines.append("")
    lines.append("Axis definition:")
    for _, row in load_df.head(8).iterrows():
        lines.append(f"  {row['feature']}: loading={row['nh_pc2_loading']:+.3f}")
    lines.append("")
    lines.append("Interpretation:")
    lines.append("  Higher nh_pc2 = lower RA, noisier quiet period, higher L5 / nighttime burden, flatter day structure.")
    lines.append("")
    lines.append("NHANES external associations adjusted for age (top 10):")
    for _, row in nh_assoc.head(10).iterrows():
        extra = f", OR/SD={row['or_per_sd']:.3f}" if "or_per_sd" in row and np.isfinite(row.get("or_per_sd", np.nan)) else ""
        lines.append(
            f"  {row['variable']}: beta={row['beta_score_z']:+.3f}, p={row['p_score']:.4g}, q={row['q_value_bh']:.4g}{extra}"
        )
    lines.append("")
    lines.append("OBF cohort separation:")
    lines.append(f"  ANOVA F={f_stat:.3f}, p={p_value:.4g}, eta2={eta_squared(groups):.3f}")
    for _, row in cohort_summary.sort_values('mean').iterrows():
        lines.append(f"  {row['cohort']}: mean={row['mean']:+.3f}, sem={row['sem']:.3f}, n={int(row['n'])}")
    lines.append("")
    lines.append("OBF control contrasts:")
    for _, row in contrasts.iterrows():
        lines.append(
            f"  {row['contrast']}: beta={row['beta_case']:+.3f}, p={row['p_value']:.4g}, q={row['q_value_bh']:.4g}, d={row['cohens_d']:+.3f}"
        )
    lines.append("")
    lines.append("OBF component means by cohort:")
    for _, row in component_summary.iterrows():
        lines.append(
            f"  {row['cohort']}: nh_pc2={row['nh_pc2']:+.3f}, RA={row['relative_amplitude']:.3f}, quietest_hour_value={row['quietest_hour_value']:.2f}, nighttime_mean={row['nighttime_mean']:.2f}, day_night_ratio={row['day_night_ratio']:.2f}"
        )
    report_path = OUT_DIR / "rest_axis_nhanes_obf_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
