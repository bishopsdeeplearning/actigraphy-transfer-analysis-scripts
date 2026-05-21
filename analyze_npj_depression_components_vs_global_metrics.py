from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_depression_components_global_analysis"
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
    out["age_z"] = zscore(out["age"])
    return out


def main() -> None:
    components = [
        ("relative_amplitude", -1),
        ("m10_mean", -1),
        ("day_night_ratio", -1),
        ("daytime_mean", -1),
        ("nighttime_mean", +1),
        ("active_hour_value", -1),
        ("quietest_hour_value", +1),
        ("active_quiet_amplitude", -1),
        ("quietest_hour_clock", +1),
    ]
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

    subj = build_subject_table()
    global_df = pd.read_csv(NPJ / "freesurfer" / "global_aparc_pial_cortical_metrics_by_subject.csv")
    merged = subj.merge(global_df, on="subject", how="inner")

    rows = []
    for component, dep_sign in components:
        merged[f"{component}_z"] = zscore(merged[component])
        for metric in metrics:
            df = merged[[metric, f"{component}_z", "age_z", "male"]].copy()
            df[metric] = pd.to_numeric(df[metric], errors="coerce")
            df["male"] = pd.to_numeric(df["male"], errors="coerce")
            df = df.dropna()
            if len(df) < 15:
                continue
            X = sm.add_constant(df[[f"{component}_z", "age_z", "male"]], has_constant="add")
            fit = sm.OLS(df[metric], X).fit()
            beta_raw = float(fit.params[f"{component}_z"])
            beta_dep = beta_raw * dep_sign
            rows.append(
                {
                    "component": component,
                    "metric": metric,
                    "n": int(len(df)),
                    "beta_raw": beta_raw,
                    "beta_depression_oriented": beta_dep,
                    "se": float(fit.bse[f"{component}_z"]),
                    "t": float(fit.tvalues[f"{component}_z"]),
                    "p_value": float(fit.pvalues[f"{component}_z"]),
                    "direction_raw": "positive" if beta_raw > 0 else "negative",
                    "direction_depression_oriented": "positive_with_more_depression_like" if beta_dep > 0 else "negative_with_more_depression_like",
                }
            )

    res = pd.DataFrame(rows)
    res["q_value_bh_all_tests"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh_all_tests"] < 0.05
    res = res.sort_values(["p_value", "component", "metric"]).reset_index(drop=True)
    res.to_csv(OUT_DIR / "component_vs_global_metrics_results.csv", index=False)

    summary_rows = []
    for component, _ in components:
        sub = res[res["component"] == component].sort_values("p_value")
        top = sub.iloc[0]
        summary_rows.append(
            {
                "component": component,
                "best_metric": top["metric"],
                "beta_depression_oriented": float(top["beta_depression_oriented"]),
                "direction_depression_oriented": top["direction_depression_oriented"],
                "p_value": float(top["p_value"]),
                "q_value_bh_all_tests": float(top["q_value_bh_all_tests"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "component_summary.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ depression components vs global cortical metrics\n\n")
        f.write("Model: `metric ~ component_z + age_z + male`\n\n")
        f.write("`beta_depression_oriented` reorients each component so positive means the metric increases with a more depression-like value.\n\n")
        f.write("## Best hit per component\n\n")
        f.write(summary.to_csv(index=False))
        f.write("\n## All results\n\n")
        f.write(res.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'component_vs_global_metrics_results.csv'}")
    print(f"Saved: {OUT_DIR / 'component_summary.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(summary.to_string(index=False))
    print("\nTop overall")
    print(res.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
