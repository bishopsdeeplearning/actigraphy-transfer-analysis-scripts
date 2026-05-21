from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_depression_phenotype_analysis"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / sd


def cohen_d(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    y = pd.to_numeric(y, errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < 2 or len(y) < 2:
        return np.nan
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    pooled = np.sqrt(((len(x) - 1) * vx + (len(y) - 1) * vy) / (len(x) + len(y) - 2))
    if pooled == 0 or not np.isfinite(pooled):
        return np.nan
    return (x.mean() - y.mean()) / pooled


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
        curve_rows.append(
            {
                "subject": subject,
                "daytime_mean": float(day.mean()),
                "nighttime_mean": float(night.mean()),
                "day_night_ratio": float(day.mean() / night.mean()) if float(night.mean()) > 0 else np.nan,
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

    # Depression-like direction based on aligned OBF/NHANES features where available here.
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
        if col.startswith(("lh_", "rh_")) and (
            "aparc" in col or "DKTatlas" in col or "pial" in col
        ):
            cortical.append(col)
    return cortical


def main() -> None:
    act = build_actigraphy_features()
    fs_all = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv")
    fs_global = pd.read_csv(NPJ / "freesurfer" / "global_aparc_pial_cortical_metrics_by_subject.csv")

    merged = act.merge(fs_all, on="subject", how="inner").merge(fs_global, on="subject", how="left")
    merged = merged.dropna(subset=["depression_like_score"]).copy()
    merged["depression_like_rank"] = merged["depression_like_score"].rank(method="first", ascending=False)
    n_total = len(merged)
    n_dep = int(np.ceil(n_total * 0.30))
    merged = merged.sort_values("depression_like_score", ascending=False).reset_index(drop=True)
    merged["depression_like_group"] = "non_depressed_like"
    merged.loc[: n_dep - 1, "depression_like_group"] = "depressed_like"
    merged["depressed_like_binary"] = (merged["depression_like_group"] == "depressed_like").astype(int)

    cortical_cols = sorted(set(select_cortical_features(fs_all) + [c for c in fs_global.columns if c != "subject"]))

    results = []
    dep_mask = merged["depression_like_group"] == "depressed_like"
    for col in cortical_cols:
        series = pd.to_numeric(merged[col], errors="coerce")
        x = series[dep_mask].dropna()
        y = series[~dep_mask].dropna()
        if len(x) < 5 or len(y) < 5:
            continue
        t, p = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
        d = cohen_d(x, y)
        model_df = merged[[col, "depressed_like_binary", "male"]].copy()
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")
        model_df["male"] = pd.to_numeric(model_df["male"], errors="coerce")
        model_df = model_df.dropna()
        X = sm.add_constant(model_df[["depressed_like_binary", "male"]], has_constant="add")
        y_model = model_df[col]
        fit = sm.OLS(y_model, X).fit()
        results.append(
            {
                "feature": col,
                "n_depressed_like": int(len(x)),
                "n_non_depressed_like": int(len(y)),
                "mean_depressed_like": float(x.mean()),
                "mean_non_depressed_like": float(y.mean()),
                "depressed_minus_non": float(x.mean() - y.mean()),
                "cohens_d": float(d),
                "t_stat": float(t),
                "p_value": float(p),
                "beta_dep_adj_sex": float(fit.params["depressed_like_binary"]),
                "se_dep_adj_sex": float(fit.bse["depressed_like_binary"]),
                "p_value_adj_sex": float(fit.pvalues["depressed_like_binary"]),
                "beta_male": float(fit.params["male"]),
                "p_value_male": float(fit.pvalues["male"]),
            }
        )

    res = pd.DataFrame(results)
    res["q_value_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh"] < 0.05
    res["q_value_bh_adj_sex"] = multipletests(res["p_value_adj_sex"], method="fdr_bh")[1]
    res["significant_fdr_0_05_adj_sex"] = res["q_value_bh_adj_sex"] < 0.05
    res = res.sort_values(["q_value_bh_adj_sex", "p_value_adj_sex", "feature"]).reset_index(drop=True)

    split_cols = [
        "subject",
        "depression_like_score",
        "depression_like_group",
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
    split_table = merged[split_cols].copy()

    top = res.head(50)
    summary = {
        "n_total_with_mri_and_acc": int(n_total),
        "n_depressed_like": int(n_dep),
        "n_non_depressed_like": int(n_total - n_dep),
        "n_cortical_features_tested": int(len(res)),
        "n_significant_fdr_0_05_unadjusted": int(res["significant_fdr_0_05"].sum()),
        "n_significant_fdr_0_05_adj_sex": int(res["significant_fdr_0_05_adj_sex"].sum()),
        "age_mean_depressed_like": float(merged.loc[dep_mask, "age"].mean()),
        "age_mean_non_depressed_like": float(merged.loc[~dep_mask, "age"].mean()),
        "male_frac_depressed_like": float(merged.loc[dep_mask, "male"].mean()),
        "male_frac_non_depressed_like": float(merged.loc[~dep_mask, "male"].mean()),
    }

    split_table.to_csv(OUT_DIR / "subject_depression_like_split.csv", index=False)
    res.to_csv(OUT_DIR / "cortical_metric_group_differences.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ depression-like actigraphy phenotype vs cortical metrics\n\n")
        for k, v in summary.items():
            f.write(f"- {k}: {v}\n")
        f.write("\n## Depression-like score definition\n\n")
        f.write("Top 30% by composite actigraphy score were labeled `depressed_like`.\n")
        f.write("Composite used z-scored features oriented in a depression-like direction: lower RA, lower M10, lower day/night ratio, lower daytime mean, higher nighttime mean, lower active-hour value, higher quiet-hour value, lower active-quiet amplitude, later quietest-hour clock.\n\n")
        f.write("Cortical screen used linear models: `metric ~ depressed_like_group + male`.\n\n")
        f.write("## Top cortical differences\n\n")
        f.write(top.to_csv(index=False))

    print("Saved:", OUT_DIR / "subject_depression_like_split.csv")
    print("Saved:", OUT_DIR / "cortical_metric_group_differences.csv")
    print("Saved:", OUT_DIR / "report.md")
    print(pd.Series(summary).to_string())
    print(top.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
