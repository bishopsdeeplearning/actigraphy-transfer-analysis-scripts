from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_adiposity_global_analysis"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(float("nan"), index=series.index)
    return (series - series.mean()) / sd


def build_subject_table() -> pd.DataFrame:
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
                "day_night_ratio": (day_mean / night_mean) if night_mean > 0 else None,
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
        .merge(meta[["subject", "age", "male"]], on="subject", how="left")
    )
    out["active_quiet_amplitude"] = out["active_hour_value"] - out["quietest_hour_value"]

    # NHANES adiposity-like direction: lower peak/day activity and lower amplitude.
    score_parts = {
        "relative_amplitude": -1,
        "m10_mean": -1,
        "day_night_ratio": -1,
        "daytime_mean": -1,
        "active_hour_value": -1,
        "active_quiet_amplitude": -1,
    }
    for col, sign in score_parts.items():
        out[f"{col}_adipz"] = zscore(out[col]) * sign
    out["adiposity_like_score"] = out[[f"{c}_adipz" for c in score_parts]].mean(axis=1, skipna=True)
    out["age_z"] = zscore(out["age"])
    return out


def main() -> None:
    subj = build_subject_table()
    global_df = pd.read_csv(NPJ / "freesurfer" / "global_aparc_pial_cortical_metrics_by_subject.csv")
    merged = subj.merge(global_df, on="subject", how="inner").dropna(subset=["adiposity_like_score", "age_z", "male"]).copy()
    merged["score_z"] = zscore(merged["adiposity_like_score"])

    metrics = [
        "lh_GrayVol",
        "rh_GrayVol",
        "global_GrayVol",
        "lh_ThickAvg",
        "rh_ThickAvg",
        "global_ThickAvg",
        "lh_MeanCurv",
        "rh_MeanCurv",
        "global_MeanCurv",
    ]

    rows = []
    for metric in metrics:
        df = merged[[metric, "score_z", "age_z", "male"]].copy()
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        df["male"] = pd.to_numeric(df["male"], errors="coerce")
        df = df.dropna()
        X = sm.add_constant(df[["score_z", "age_z", "male"]], has_constant="add")
        fit = sm.OLS(df[metric], X).fit()
        beta = float(fit.params["score_z"])
        rows.append(
            {
                "metric": metric,
                "n": int(len(df)),
                "beta_adiposity_like_adj_age_sex": beta,
                "se": float(fit.bse["score_z"]),
                "t": float(fit.tvalues["score_z"]),
                "p_value": float(fit.pvalues["score_z"]),
                "direction": "positive_with_more_adiposity_like" if beta > 0 else "negative_with_more_adiposity_like",
                "beta_age": float(fit.params["age_z"]),
                "p_age": float(fit.pvalues["age_z"]),
                "beta_male": float(fit.params["male"]),
                "p_male": float(fit.pvalues["male"]),
            }
        )

    res = pd.DataFrame(rows)
    res["q_value_bh_global_only"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh_global_only"] < 0.05
    res = res.sort_values("p_value").reset_index(drop=True)

    res.to_csv(OUT_DIR / "adiposity_global_results.csv", index=False)
    merged[
        [
            "subject",
            "adiposity_like_score",
            "age",
            "male",
            "relative_amplitude",
            "m10_mean",
            "day_night_ratio",
            "daytime_mean",
            "active_hour_value",
            "active_quiet_amplitude",
        ]
    ].to_csv(OUT_DIR / "subject_adiposity_like_scores.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ adiposity-like actigraphy global brain analysis\n\n")
        f.write(f"- n_total_with_mri_and_acc: {len(merged)}\n\n")
        f.write("Model: `metric ~ adiposity_like_score_z + age_z + male`\n\n")
        f.write("Higher adiposity-like score means lower amplitude / lower daytime and peak activity, matching the NHANES adiposity direction.\n\n")
        f.write(res.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'adiposity_global_results.csv'}")
    print(f"Saved: {OUT_DIR / 'subject_adiposity_like_scores.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
