from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_precuneus_clinical_transfer"
OUT_DIR.mkdir(exist_ok=True)

TARGET = "rh_aparc_pial__precuneus__MeanCurv"


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(float("nan"), index=series.index)
    return (series - series.mean()) / sd


def main() -> None:
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]
    ra = pd.read_csv(NPJ / "derived_metrics" / "ra_is_by_subject.csv")
    active = pd.read_csv(NPJ / "derived_metrics" / "most_active_hour_acc_defensible_metrics_by_subject.csv")
    quiet = pd.read_csv(NPJ / "derived_metrics" / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    curves = pd.read_csv(NPJ / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv")
    fs = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv", usecols=["subject", TARGET])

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

    subj = (
        fs.merge(meta[["subject", "age", "male"]], on="subject", how="inner")
        .merge(ra, on="subject", how="left")
        .merge(
            active[["subject", "most_active_hour", "dyn_mag_mean"]].rename(
                columns={"most_active_hour": "active_hour_clock", "dyn_mag_mean": "active_hour_value"}
            ),
            on="subject",
            how="left",
        )
        .merge(
            quiet[["subject", "quietest_hour", "dyn_mag_mean"]].rename(
                columns={"quietest_hour": "quietest_hour_clock", "dyn_mag_mean": "quietest_hour_value"}
            ),
            on="subject",
            how="left",
        )
        .merge(curve_df, on="subject", how="left")
    )
    subj["active_quiet_amplitude"] = subj["active_hour_value"] - subj["quietest_hour_value"]
    subj["age_z"] = zscore(subj["age"])
    subj["male"] = pd.to_numeric(subj["male"], errors="coerce")

    # Overlapping/transferable features also present in OBF.
    features = [
        "relative_amplitude",
        "l5_mean",
        "m10_mean",
        "interdaily_stability",
        "daytime_mean",
        "nighttime_mean",
        "day_night_ratio",
        "quietest_hour_value",
        "quietest_hour_clock",
        "active_hour_value",
        "active_hour_clock",
        "active_quiet_amplitude",
    ]

    rows = []
    for feature in features:
        df = subj[[TARGET, "age_z", "male", feature]].copy()
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        df["feature_z"] = zscore(df[feature])
        df = df.dropna()
        X = sm.add_constant(df[["feature_z", "age_z", "male"]], has_constant="add")
        fit = sm.OLS(df[TARGET], X).fit()
        beta = float(fit.params["feature_z"])
        rows.append(
            {
                "feature": feature,
                "n": int(len(df)),
                "beta_adj_age_sex": beta,
                "se": float(fit.bse["feature_z"]),
                "t": float(fit.tvalues["feature_z"]),
                "p_value": float(fit.pvalues["feature_z"]),
                "direction": "higher_feature_higher_precuneus_curvature" if beta > 0 else "higher_feature_lower_precuneus_curvature",
                "beta_age": float(fit.params["age_z"]),
                "p_age": float(fit.pvalues["age_z"]),
                "beta_male": float(fit.params["male"]),
                "p_male": float(fit.pvalues["male"]),
            }
        )

    res = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    res["q_value_bh_transfer_features"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh_transfer_features"] < 0.05
    res.to_csv(OUT_DIR / "precuneus_vs_transferable_acc_features.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ right precuneus curvature vs clinically transferable ACC features\n\n")
        f.write(f"- target: `{TARGET}`\n")
        f.write(f"- n_features_tested: {len(res)}\n")
        f.write(f"- n_significant_fdr_0_05: {int(res['significant_fdr_0_05'].sum())}\n\n")
        f.write("Model: `precuneus_meancurv ~ feature_z + age_z + male`\n\n")
        f.write(res.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'precuneus_vs_transferable_acc_features.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
