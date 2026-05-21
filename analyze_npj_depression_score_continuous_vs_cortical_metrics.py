from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_depression_score_continuous_analysis"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / sd


def build_actigraphy_features() -> pd.DataFrame:
    ra = pd.read_csv(NPJ / "derived_metrics" / "ra_is_by_subject.csv")
    active = pd.read_csv(NPJ / "derived_metrics" / "most_active_hour_acc_defensible_metrics_by_subject.csv")
    quiet = pd.read_csv(NPJ / "derived_metrics" / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    curves = pd.read_csv(NPJ / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv")
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]

    curve_rows = []
    for subject, sub in curves.groupby("subject"):
        day = sub[(sub["hour"] >= 8) & (sub["hour"] < 20)]["mean_acc_xyz_std"]
        night = sub[(sub["hour"] >= 22) | (sub["hour"] < 6)]["mean_acc_xyz_std"]
        day_mean = float(day.mean())
        night_mean = float(night.mean())
        curve_rows.append(
            {
                "subject": subject,
                "daytime_mean": day_mean,
                "nighttime_mean": night_mean,
                "day_night_ratio": (day_mean / night_mean) if night_mean > 0 else np.nan,
            }
        )
    curve_df = pd.DataFrame(curve_rows)

    out = (
        ra.merge(curve_df, on="subject", how="outer")
        .merge(
            active[["subject", "most_active_hour", "dyn_mag_mean"]].rename(
                columns={"most_active_hour": "active_hour_clock", "dyn_mag_mean": "active_hour_value"}
            ),
            on="subject",
            how="outer",
        )
        .merge(
            quiet[["subject", "quietest_hour", "dyn_mag_mean"]].rename(
                columns={"quietest_hour": "quietest_hour_clock", "dyn_mag_mean": "quietest_hour_value"}
            ),
            on="subject",
            how="outer",
        )
        .merge(meta[["subject", "age", "male", "iran"]], on="subject", how="left")
    )
    out["active_quiet_amplitude"] = out["active_hour_value"] - out["quietest_hour_value"]

    score_parts = {
        "relative_amplitude": -1,
        "m10_mean": -1,
        "day_night_ratio": -1,
        "daytime_mean": -1,
        "nighttime_mean": +1,
        "active_hour_value": -1,
        "quietest_hour_value": +1,
        "active_quiet_amplitude": -1,
        "quietest_hour_clock": +1,
    }
    for col, sign in score_parts.items():
        out[f"{col}_depz"] = zscore(out[col]) * sign

    dep_cols = [f"{col}_depz" for col in score_parts]
    out["depression_like_score"] = out[dep_cols].mean(axis=1, skipna=True)
    return out


def select_cortical_features(df: pd.DataFrame) -> list[str]:
    cortical = []
    for col in df.columns:
        if col == "subject":
            continue
        if col.startswith(("lh_", "rh_")) and ("aparc" in col or "DKTatlas" in col or "pial" in col):
            cortical.append(col)
    return cortical


def main() -> None:
    act = build_actigraphy_features()
    fs_all = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv")
    fs_global = pd.read_csv(NPJ / "freesurfer" / "global_aparc_pial_cortical_metrics_by_subject.csv")

    merged = act.merge(fs_all, on="subject", how="inner").merge(fs_global, on="subject", how="left")
    merged = merged.dropna(subset=["depression_like_score", "age", "male"]).copy()
    merged["score_z"] = zscore(merged["depression_like_score"])
    merged["age_z"] = zscore(merged["age"])
    merged["male"] = pd.to_numeric(merged["male"], errors="coerce")

    cortical_cols = sorted(set(select_cortical_features(fs_all) + [c for c in fs_global.columns if c != "subject"]))

    results = []
    for col in cortical_cols:
        model_df = merged[[col, "score_z", "age_z", "male"]].copy()
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")
        model_df = model_df.dropna()
        if len(model_df) < 15:
            continue
        X = sm.add_constant(model_df[["score_z", "age_z", "male"]], has_constant="add")
        y = model_df[col]
        fit = sm.OLS(y, X).fit()
        beta = float(fit.params["score_z"])
        p = float(fit.pvalues["score_z"])
        se = float(fit.bse["score_z"])
        results.append(
            {
                "feature": col,
                "n": int(len(model_df)),
                "beta_score_adj_sex_age": beta,
                "se_score_adj_sex_age": se,
                "t_score_adj_sex_age": float(fit.tvalues["score_z"]),
                "p_value_score_adj_sex_age": p,
                "direction": "positive_with_depression_score" if beta > 0 else "negative_with_depression_score",
                "beta_age": float(fit.params["age_z"]),
                "p_value_age": float(fit.pvalues["age_z"]),
                "beta_male": float(fit.params["male"]),
                "p_value_male": float(fit.pvalues["male"]),
            }
        )

    res = pd.DataFrame(results)
    res["q_value_bh_score_adj_sex_age"] = multipletests(res["p_value_score_adj_sex_age"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh_score_adj_sex_age"] < 0.05
    res = res.sort_values(["q_value_bh_score_adj_sex_age", "p_value_score_adj_sex_age", "feature"]).reset_index(drop=True)

    top = res.head(50)
    summary = {
        "n_total_with_mri_and_acc": int(len(merged)),
        "n_cortical_features_tested": int(len(res)),
        "n_significant_fdr_0_05": int(res["significant_fdr_0_05"].sum()),
        "n_positive_nominal_p_lt_0_01": int(((res["p_value_score_adj_sex_age"] < 0.01) & (res["beta_score_adj_sex_age"] > 0)).sum()),
        "n_negative_nominal_p_lt_0_01": int(((res["p_value_score_adj_sex_age"] < 0.01) & (res["beta_score_adj_sex_age"] < 0)).sum()),
    }

    merged[
        [
            "subject",
            "depression_like_score",
            "score_z",
            "age",
            "male",
            "iran",
            "relative_amplitude",
            "m10_mean",
            "day_night_ratio",
            "daytime_mean",
            "nighttime_mean",
            "active_hour_value",
            "quietest_hour_value",
            "active_quiet_amplitude",
            "quietest_hour_clock",
        ]
    ].to_csv(OUT_DIR / "subject_depression_like_scores.csv", index=False)
    res.to_csv(OUT_DIR / "cortical_metric_score_associations.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ continuous depression-like score vs cortical metrics\n\n")
        for k, v in summary.items():
            f.write(f"- {k}: {v}\n")
        f.write("\nModel: `cortical_metric ~ depression_like_score_z + age_z + male`\n\n")
        f.write("Direction column indicates whether higher depression-like score is associated with higher or lower cortical metric values.\n\n")
        f.write("## Top associations\n\n")
        f.write(top.to_csv(index=False))

    print("Saved:", OUT_DIR / "subject_depression_like_scores.csv")
    print("Saved:", OUT_DIR / "cortical_metric_score_associations.csv")
    print("Saved:", OUT_DIR / "report.md")
    print(pd.Series(summary).to_string())
    print(top.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
