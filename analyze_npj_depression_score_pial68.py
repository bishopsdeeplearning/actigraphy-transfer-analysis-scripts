from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_depression_score_pial68_analysis"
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
    out["depression_like_score"] = out[[f"{col}_depz" for col in score_parts]].mean(axis=1, skipna=True)
    return out


def pial_roi_cols(columns: list[str], suffix: str) -> list[str]:
    cols = []
    for c in columns:
        if not c.startswith(("lh_aparc_pial__", "rh_aparc_pial__")):
            continue
        if "__measure__" in c:
            continue
        if c.endswith(f"__{suffix}"):
            cols.append(c)
    return sorted(cols)


def run_family(merged: pd.DataFrame, family_cols: list[str], family_name: str) -> pd.DataFrame:
    rows = []
    for col in family_cols:
        model_df = merged[[col, "score_z", "age_z", "male"]].copy()
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")
        model_df = model_df.dropna()
        X = sm.add_constant(model_df[["score_z", "age_z", "male"]], has_constant="add")
        y = model_df[col]
        fit = sm.OLS(y, X).fit()
        beta = float(fit.params["score_z"])
        rows.append(
            {
                "family": family_name,
                "feature": col,
                "n": int(len(model_df)),
                "beta_score_adj_sex_age": beta,
                "se_score_adj_sex_age": float(fit.bse["score_z"]),
                "t_score_adj_sex_age": float(fit.tvalues["score_z"]),
                "p_value_score_adj_sex_age": float(fit.pvalues["score_z"]),
                "direction": "positive_with_depression_score" if beta > 0 else "negative_with_depression_score",
                "beta_age": float(fit.params["age_z"]),
                "p_value_age": float(fit.pvalues["age_z"]),
                "beta_male": float(fit.params["male"]),
                "p_value_male": float(fit.pvalues["male"]),
            }
        )
    out = pd.DataFrame(rows)
    out["q_value_bh_within_family_68rois"] = multipletests(out["p_value_score_adj_sex_age"], method="fdr_bh")[1]
    out["significant_fdr_0_05"] = out["q_value_bh_within_family_68rois"] < 0.05
    return out.sort_values(["q_value_bh_within_family_68rois", "p_value_score_adj_sex_age", "feature"]).reset_index(drop=True)


def main() -> None:
    act = build_actigraphy_features()
    fs = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv")

    merged = act.merge(fs, on="subject", how="inner").dropna(subset=["depression_like_score", "age", "male"]).copy()
    merged["score_z"] = zscore(merged["depression_like_score"])
    merged["age_z"] = zscore(merged["age"])
    merged["male"] = pd.to_numeric(merged["male"], errors="coerce")

    cols = fs.columns.tolist()
    families = {
        "pial_grayvol": pial_roi_cols(cols, "GrayVol"),
        "pial_thickavg": pial_roi_cols(cols, "ThickAvg"),
        "pial_meancurv": pial_roi_cols(cols, "MeanCurv"),
    }

    results = []
    for family_name, family_cols in families.items():
        if len(family_cols) != 68:
            raise RuntimeError(f"{family_name} has {len(family_cols)} cols, expected 68")
        results.append(run_family(merged, family_cols, family_name))
    res = pd.concat(results, ignore_index=True)
    res.to_csv(OUT_DIR / "pial68_family_results.csv", index=False)

    summary_rows = []
    for family_name in families:
        sub = res[res["family"] == family_name]
        summary_rows.append(
            {
                "family": family_name,
                "n_rois": int(len(sub)),
                "n_significant_fdr_0_05": int(sub["significant_fdr_0_05"].sum()),
                "top_feature": sub.iloc[0]["feature"],
                "top_beta": float(sub.iloc[0]["beta_score_adj_sex_age"]),
                "top_direction": sub.iloc[0]["direction"],
                "top_p": float(sub.iloc[0]["p_value_score_adj_sex_age"]),
                "top_q": float(sub.iloc[0]["q_value_bh_within_family_68rois"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "family_summary.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ targeted pial ROI analysis\n\n")
        f.write("Model: `ROI_metric ~ depression_like_score_z + age_z + male`\n\n")
        f.write("Families tested separately with BH-FDR across 68 ROIs within each family.\n\n")
        f.write(summary.to_csv(index=False))
        f.write("\n## Top results by family\n\n")
        for family_name in families:
            f.write(f"### {family_name}\n\n")
            f.write(res[res["family"] == family_name].head(15).to_csv(index=False))
            f.write("\n")

    print("Saved:", OUT_DIR / "pial68_family_results.csv")
    print("Saved:", OUT_DIR / "family_summary.csv")
    print("Saved:", OUT_DIR / "report.md")
    print(summary.to_string(index=False))
    for family_name in families:
        print("\nFAMILY", family_name)
        print(res[res["family"] == family_name].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
