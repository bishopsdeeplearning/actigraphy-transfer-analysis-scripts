from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_transferable_features_brainwide"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(float("nan"), index=series.index)
    return (series - series.mean()) / sd


def is_cortical_feature(col: str) -> bool:
    if not col.startswith(("lh_", "rh_")):
        return False
    if "__measure__" in col:
        return False
    return any(tag in col for tag in ["aparc", "DKTatlas", "pial", "a2009s"])


def main() -> None:
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]
    ra = pd.read_csv(NPJ / "derived_metrics" / "ra_is_by_subject.csv")
    active = pd.read_csv(NPJ / "derived_metrics" / "most_active_hour_acc_defensible_metrics_by_subject.csv")
    quiet = pd.read_csv(NPJ / "derived_metrics" / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    curves = pd.read_csv(NPJ / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv")
    fs = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv")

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
        meta[["subject", "age", "male"]]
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

    transferable_features = [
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
    cortical_cols = [c for c in fs.columns if c != "subject" and is_cortical_feature(c)]

    merged = subj.merge(fs[["subject"] + cortical_cols], on="subject", how="inner")

    rows = []
    for feature in transferable_features:
        feature_z = zscore(merged[feature])
        for cortical in cortical_cols:
            df = merged[[cortical, "age_z", "male"]].copy()
            df["feature_z"] = feature_z
            df[cortical] = pd.to_numeric(df[cortical], errors="coerce")
            df = df.dropna()
            if len(df) < 15:
                continue
            X = sm.add_constant(df[["feature_z", "age_z", "male"]], has_constant="add")
            fit = sm.OLS(df[cortical], X).fit()
            beta = float(fit.params["feature_z"])
            rows.append(
                {
                    "feature": feature,
                    "cortical_metric": cortical,
                    "n": int(len(df)),
                    "beta_adj_age_sex": beta,
                    "se": float(fit.bse["feature_z"]),
                    "t": float(fit.tvalues["feature_z"]),
                    "p_value": float(fit.pvalues["feature_z"]),
                    "direction": "higher_feature_higher_metric" if beta > 0 else "higher_feature_lower_metric",
                }
            )

    res = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    res["q_value_bh_all_tests"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh_all_tests"] < 0.05
    res.to_csv(OUT_DIR / "transferable_features_brainwide_results.csv", index=False)

    per_feature = []
    for feature in transferable_features:
        sub = res[res["feature"] == feature].sort_values("p_value")
        if sub.empty:
            continue
        top = sub.iloc[0]
        per_feature.append(
            {
                "feature": feature,
                "n_tests": int(len(sub)),
                "n_sig_fdr_0_05": int(sub["significant_fdr_0_05"].sum()),
                "top_metric": top["cortical_metric"],
                "top_beta": float(top["beta_adj_age_sex"]),
                "top_direction": top["direction"],
                "top_p": float(top["p_value"]),
                "top_q": float(top["q_value_bh_all_tests"]),
            }
        )
    per_feature_df = pd.DataFrame(per_feature)
    per_feature_df.to_csv(OUT_DIR / "per_feature_summary.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ brain-wide associations for clinically transferable ACC features\n\n")
        f.write(f"- n_transferable_features: {len(transferable_features)}\n")
        f.write(f"- n_cortical_metrics: {len(cortical_cols)}\n")
        f.write(f"- n_total_tests: {len(res)}\n")
        f.write(f"- n_fdr_significant: {int(res['significant_fdr_0_05'].sum())}\n\n")
        f.write("Model: `cortical_metric ~ transferable_acc_feature_z + age_z + male`\n\n")
        f.write("## Per-feature summary\n\n")
        f.write(per_feature_df.to_csv(index=False))
        f.write("\n## Top results overall\n\n")
        f.write(res.head(100).to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'transferable_features_brainwide_results.csv'}")
    print(f"Saved: {OUT_DIR / 'per_feature_summary.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(f"Total tests: {len(res)}")
    print(f"FDR significant: {int(res['significant_fdr_0_05'].sum())}")
    print("\nPer-feature summary")
    print(per_feature_df.to_string(index=False))
    print("\nTop overall")
    print(res.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
