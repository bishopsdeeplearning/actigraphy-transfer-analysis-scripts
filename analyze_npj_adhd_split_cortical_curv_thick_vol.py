from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_adhd_split_cortical_analysis"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index)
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

    # ADHD-like direction from OBF: higher activity and amplitude, lower inactivity burden.
    score_parts = {
        "relative_amplitude": +1,
        "m10_mean": +1,
        "day_night_ratio": +1,
        "daytime_mean": +1,
        "active_hour_value": +1,
        "active_quiet_amplitude": +1,
        "quietest_hour_value": -1,
    }
    for col, sign in score_parts.items():
        out[f"{col}_adhdz"] = zscore(out[col]) * sign
    out["adhd_like_score"] = out[[f"{c}_adhdz" for c in score_parts]].mean(axis=1, skipna=True)
    return out


def select_cortical_cols(columns: list[str]) -> list[str]:
    keep = []
    for c in columns:
        if not c.startswith(("lh_", "rh_")):
            continue
        if "__measure__" in c:
            continue
        if c.endswith(("__GrayVol", "__ThickAvg", "__MeanCurv", "__GausCurv", "__CurvInd", "__FoldInd")):
            keep.append(c)
    return sorted(keep)


def main() -> None:
    subj = build_subject_table()
    fs = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv")
    merged = subj.merge(fs, on="subject", how="inner").dropna(subset=["adhd_like_score", "age", "male"]).copy()

    merged = merged.sort_values("adhd_like_score", ascending=False).reset_index(drop=True)
    n_total = len(merged)
    n_adhd_like = int(np.ceil(n_total * 0.30))
    merged["adhd_like_group"] = "non_adhd_like"
    merged.loc[: n_adhd_like - 1, "adhd_like_group"] = "adhd_like"
    merged["adhd_like_binary"] = (merged["adhd_like_group"] == "adhd_like").astype(int)

    cortical_cols = select_cortical_cols(fs.columns.tolist())
    results = []
    for col in cortical_cols:
        df = merged[[col, "adhd_like_binary", "age", "male"]].copy()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        if len(df) < 15:
            continue
        X = sm.add_constant(df[["adhd_like_binary", "age", "male"]], has_constant="add")
        fit = sm.OLS(df[col], X).fit()
        beta = float(fit.params["adhd_like_binary"])
        results.append(
            {
                "feature": col,
                "n": int(len(df)),
                "beta_adhd_like_adj_age_sex": beta,
                "se": float(fit.bse["adhd_like_binary"]),
                "t": float(fit.tvalues["adhd_like_binary"]),
                "p_value": float(fit.pvalues["adhd_like_binary"]),
                "direction": "higher_in_adhd_like" if beta > 0 else "lower_in_adhd_like",
                "beta_age": float(fit.params["age"]),
                "p_age": float(fit.pvalues["age"]),
                "beta_male": float(fit.params["male"]),
                "p_male": float(fit.pvalues["male"]),
            }
        )

    res = pd.DataFrame(results)
    res["q_value_bh_all_cortical"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh_all_cortical"] < 0.05
    res = res.sort_values(["q_value_bh_all_cortical", "p_value", "feature"]).reset_index(drop=True)

    split_cols = [
        "subject",
        "adhd_like_score",
        "adhd_like_group",
        "age",
        "male",
        "relative_amplitude",
        "m10_mean",
        "day_night_ratio",
        "daytime_mean",
        "active_hour_value",
        "quietest_hour_value",
        "active_quiet_amplitude",
    ]
    merged[split_cols].to_csv(OUT_DIR / "subject_adhd_like_split.csv", index=False)
    res.to_csv(OUT_DIR / "cortical_curv_thick_vol_results.csv", index=False)

    fam = res["feature"].str.extract(r"__(GrayVol|ThickAvg|MeanCurv|GausCurv|CurvInd|FoldInd)$", expand=False)
    fam_summary = (
        pd.DataFrame({"family": fam, "sig": res["significant_fdr_0_05"]})
        .groupby("family", as_index=False)
        .agg(n_tests=("sig", "size"), n_sig_fdr=("sig", "sum"))
    )
    fam_summary.to_csv(OUT_DIR / "family_summary.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ ADHD-like split vs cortical curvature/thickness/volume\n\n")
        f.write(f"- n_total_with_mri_and_acc: {n_total}\n")
        f.write(f"- n_adhd_like: {n_adhd_like}\n")
        f.write(f"- n_non_adhd_like: {n_total - n_adhd_like}\n")
        f.write(f"- n_cortical_tests: {len(res)}\n")
        f.write(f"- n_significant_fdr_0_05: {int(res['significant_fdr_0_05'].sum())}\n\n")
        f.write("Model: `metric ~ adhd_like_group + age + male`\n\n")
        f.write("## Family summary\n\n")
        f.write(fam_summary.to_csv(index=False))
        f.write("\n## Top results\n\n")
        f.write(res.head(40).to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'subject_adhd_like_split.csv'}")
    print(f"Saved: {OUT_DIR / 'cortical_curv_thick_vol_results.csv'}")
    print(f"Saved: {OUT_DIR / 'family_summary.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(fam_summary.to_string(index=False))
    print(res.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
