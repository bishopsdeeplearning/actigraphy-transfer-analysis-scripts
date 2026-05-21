from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


ROOT = Path(r"C:\shared\acc")
BASE90 = ROOT / "cross_dataset_results" / "combined_zscore_ra_curv_subject_table.csv"
GLOBAL = ROOT / "cross_dataset_results" / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"
CIRCAD = ROOT / "cross_dataset_results" / "circadian_metrics_vs_global_brain_merged.csv"
CORE = ROOT / "cross_dataset_results" / "core_shared_features_vs_global_brain_merged.csv"
CLIN = ROOT / "cross_dataset_results" / "obf_clinical_axis_projected_npj_ds_brain_merged.csv"
NPJ_CURVES = ROOT / "npj_dataset" / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv"
NPJ_RAW_DIR = ROOT / "npj_dataset" / "smartwatch_parquets"
DS_RAW_DIR = ROOT / "ds006131_parquet"
OUTDIR = ROOT / "cross_dataset_results"

FEATURES = [
    "relative_amplitude",
    "interdaily_stability",
    "lag24_autocorr",
    "l5_mean",
    "nighttime_mean",
    "daytime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
    "quietest_hour_value",
]
OUTCOMES = ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"]


def compute_is_iv_like(hourly_series: pd.Series) -> tuple[float, float]:
    series = hourly_series.dropna().to_numpy(dtype=float)
    if len(series) < 48:
        return np.nan, np.nan
    grand_mean = float(np.mean(series))
    denom = float(np.sum((series - grand_mean) ** 2))
    if denom == 0:
        return np.nan, np.nan
    hour_labels = hourly_series.dropna().index.hour
    by_hour = pd.Series(series).groupby(hour_labels).mean().reindex(range(24))
    if by_hour.isna().any():
        return np.nan, np.nan
    p = len(series)
    is_value = float((p * np.sum((by_hour.to_numpy() - grand_mean) ** 2)) / (24 * denom))
    lag24 = float(pd.Series(series).autocorr(lag=24)) if len(series) >= 48 else np.nan
    return is_value, lag24


def hourly_entropy_from_profile(hourly_profile: pd.Series) -> float:
    dist = hourly_profile / float(hourly_profile.sum())
    dist = dist.replace([np.inf, -np.inf], np.nan).dropna()
    if len(dist) == 0:
        return np.nan
    return float(-np.sum(dist * np.log(dist + 1e-12)) / np.log(24))


def compute_npj_raw_features(subjects: list[str]) -> pd.DataFrame:
    rows = []
    curve_df = pd.read_csv(NPJ_CURVES)
    curve_df = curve_df[curve_df["subject"].isin(subjects)].copy()
    curve_df["hour_bin"] = np.floor(curve_df["hour"]).astype(int)
    for subject in subjects:
        path = NPJ_RAW_DIR / f"{subject}_raw_watch.parquet"
        if not path.exists():
            rows.append({"subject": subject, "interdaily_stability": np.nan, "lag24_autocorr": np.nan, "quietest_hour_value": np.nan, "hourly_entropy": np.nan})
            continue
        df = pd.read_parquet(path, columns=["file_epoch_s", "acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z"])
        dyn = np.sqrt((df["acc_x"] - df["grav_x"]) ** 2 + (df["acc_y"] - df["grav_y"]) ** 2 + (df["acc_z"] - df["grav_z"]) ** 2)
        ts = pd.to_datetime(df["file_epoch_s"], unit="s", utc=False, errors="coerce")
        s = pd.Series(dyn.to_numpy(dtype=float), index=ts).dropna()
        hourly_series = s.resample("1h").mean()
        is_value, lag24 = compute_is_iv_like(hourly_series)

        sub_curve = curve_df[curve_df["subject"] == subject]
        if sub_curve.empty:
            quiet = np.nan
            ent = np.nan
        else:
            hourly_profile = sub_curve.groupby("hour_bin")["mean_acc_xyz_std"].mean().reindex(range(24))
            quiet = float(hourly_profile.min())
            ent = hourly_entropy_from_profile(hourly_profile)
        rows.append({
            "subject": subject,
            "interdaily_stability": is_value,
            "lag24_autocorr": lag24,
            "quietest_hour_value": quiet,
            "hourly_entropy": ent,
        })
    out = pd.DataFrame(rows)
    out["dataset"] = "npj"
    return out


def compute_ds_raw_features(subjects: list[str]) -> pd.DataFrame:
    rows = []
    for subject in subjects:
        path = DS_RAW_DIR / f"{subject}_page_summary.parquet"
        if not path.exists():
            rows.append({"subject": subject, "interdaily_stability": np.nan, "lag24_autocorr": np.nan, "quietest_hour_value": np.nan, "hourly_entropy": np.nan})
            continue
        df = pd.read_parquet(path, columns=["timestamp_local", "clock_hour", "mean_enmo_mg", "mean_acc_xyz_std"])
        if "mean_enmo_mg" in df.columns and df["mean_enmo_mg"].notna().any():
            activity = pd.to_numeric(df["mean_enmo_mg"], errors="coerce")
        else:
            activity = pd.to_numeric(df["mean_acc_xyz_std"], errors="coerce")
        ts = pd.to_datetime(df["timestamp_local"], errors="coerce")
        s = pd.Series(activity.to_numpy(dtype=float), index=ts).dropna()
        hourly_series = s.resample("1h").mean()
        is_value, lag24 = compute_is_iv_like(hourly_series)
        hour = ts.dt.hour
        prof = pd.DataFrame({"activity": activity, "hour": hour}).dropna().groupby("hour")["activity"].mean().reindex(range(24))
        quiet = float(prof.min()) if prof.notna().any() else np.nan
        ent = hourly_entropy_from_profile(prof) if prof.notna().any() else np.nan
        rows.append({
            "subject": subject,
            "interdaily_stability": is_value,
            "lag24_autocorr": lag24,
            "quietest_hour_value": quiet,
            "hourly_entropy": ent,
        })
    out = pd.DataFrame(rows)
    out["dataset"] = "ds006131"
    return out


def zscore(s: pd.Series) -> pd.Series:
    sd = float(s.std(ddof=0))
    return (s - float(s.mean())) / sd if np.isfinite(sd) and sd > 0 else pd.Series(np.nan, index=s.index)


def fit_model(df: pd.DataFrame, feature: str, outcome: str, pooled: bool) -> dict:
    sub = df[[feature, outcome, "age", "male", "dataset", "subject"]].dropna().copy()
    if len(sub) < 20:
        return {"n": len(sub), "beta": np.nan, "p_value": np.nan, "t_value": np.nan, "r2": np.nan}
    if pooled:
        sub["x_z"] = sub.groupby("dataset")[feature].transform(zscore)
        sub["y_z"] = sub.groupby("dataset")[outcome].transform(zscore)
        sub["age_z"] = sub.groupby("dataset")["age"].transform(zscore)
        sub = pd.get_dummies(sub, columns=["dataset"], drop_first=True, dtype=float)
        Xcols = ["x_z", "age_z", "male"] + [c for c in sub.columns if c.startswith("dataset_")]
        X = sm.add_constant(sub[Xcols], has_constant="add")
        y = sub["y_z"]
        fit = sm.OLS(y, X).fit()
        return {"n": len(sub), "beta": float(fit.params["x_z"]), "p_value": float(fit.pvalues["x_z"]), "t_value": float(fit.tvalues["x_z"]), "r2": float(fit.rsquared)}
    else:
        sub["x_z"] = zscore(sub[feature].astype(float))
        sub["y_z"] = zscore(sub[outcome].astype(float))
        sub["age_z"] = zscore(sub["age"].astype(float))
        X = sm.add_constant(sub[["x_z", "age_z", "male"]], has_constant="add")
        y = sub["y_z"]
        fit = sm.OLS(y, X).fit()
        return {"n": len(sub), "beta": float(fit.params["x_z"]), "p_value": float(fit.pvalues["x_z"]), "t_value": float(fit.tvalues["x_z"]), "r2": float(fit.rsquared)}


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(BASE90)[["dataset", "subject"]].drop_duplicates()
    global_df = pd.read_csv(GLOBAL)
    merged = base.merge(global_df, on=["dataset", "subject"], how="left", validate="one_to_one")

    circ = pd.read_csv(CIRCAD)[["dataset", "subject", "relative_amplitude", "l5_mean"]]
    core = pd.read_csv(CORE)[["dataset", "subject", "daytime_mean", "active_hour_value"]]
    clin = pd.read_csv(CLIN)[["dataset", "subject", "nighttime_mean", "day_night_ratio"]].drop_duplicates()
    merged = merged.merge(circ, on=["dataset", "subject"], how="left")
    merged = merged.merge(core, on=["dataset", "subject"], how="left")
    merged = merged.merge(clin, on=["dataset", "subject"], how="left")

    npj_subjects = base.loc[base["dataset"] == "npj", "subject"].tolist()
    ds_subjects = base.loc[base["dataset"] == "ds006131", "subject"].tolist()
    raw_extra = pd.concat([compute_npj_raw_features(npj_subjects), compute_ds_raw_features(ds_subjects)], ignore_index=True)
    merged = merged.merge(raw_extra, on=["dataset", "subject"], how="left")

    merged.to_csv(OUTDIR / "shared_mri_acc_metrics_subject_table.csv", index=False)

    rows = []
    for ds in ["npj", "ds006131"]:
        sub = merged[merged["dataset"] == ds].copy()
        for feat in FEATURES:
            if feat not in sub.columns:
                continue
            for outcome in OUTCOMES:
                res = fit_model(sub, feat, outcome, pooled=False)
                rows.append({"dataset_mode": ds, "feature": feat, "outcome": outcome, **res})
    for feat in FEATURES:
        if feat not in merged.columns:
            continue
        for outcome in OUTCOMES:
            res = fit_model(merged, feat, outcome, pooled=True)
            rows.append({"dataset_mode": "pooled", "feature": feat, "outcome": outcome, **res})
    results = pd.DataFrame(rows)
    pooled_mask = results["dataset_mode"] == "pooled"
    results["q_value_bh"] = np.nan
    if pooled_mask.any():
        results.loc[pooled_mask, "q_value_bh"] = multipletests(results.loc[pooled_mask, "p_value"], method="fdr_bh")[1]
    results.to_csv(OUTDIR / "shared_mri_acc_metrics_global_brain_results.csv", index=False)

    top = (
        results[results["dataset_mode"] == "pooled"]
        .sort_values(["q_value_bh", "p_value"])
        .reset_index(drop=True)
    )
    top.to_csv(OUTDIR / "shared_mri_acc_metrics_global_brain_pooled_top.csv", index=False)

    lines = []
    lines.append("Shared ACC metrics vs global anatomy in MRI cohorts")
    lines.append("Matched sample from combined_zscore_ra_curv_subject_table.csv")
    lines.append(f"n pooled = {len(merged)}")
    lines.append("")
    lines.append("Dataset counts")
    lines.append(merged["dataset"].value_counts().to_string())
    lines.append("")
    lines.append("Pooled top hits")
    lines.append(top.head(20).round(6).to_string(index=False))
    lines.append("")
    for ds in ["npj", "ds006131"]:
        lines.append(ds)
        lines.append(
            results[results["dataset_mode"] == ds]
            .sort_values("p_value")
            .head(12)
            .round(6)
            .to_string(index=False)
        )
        lines.append("")
    report_path = OUTDIR / "shared_mri_acc_metrics_global_brain_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "features": FEATURES,
        "outcomes": OUTCOMES,
        "n_pooled": int(len(merged)),
        "dataset_counts": merged["dataset"].value_counts().to_dict(),
    }
    (OUTDIR / "shared_mri_acc_metrics_global_brain_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(report_path.resolve())


if __name__ == "__main__":
    main()
