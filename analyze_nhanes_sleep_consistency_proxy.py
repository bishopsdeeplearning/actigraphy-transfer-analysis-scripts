from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
NHANES = BASE / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
QVC = BASE / "npj_quiet_value_consistency_brain" / "subject_quiet_value_consistency_scores.csv"
OUT_DIR = BASE / "nhanes_sleep_consistency_proxy"
OUT_DIR.mkdir(exist_ok=True)


TRANSFERABLE = [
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

NHANES_SHARED = [
    "relative_amplitude",
    "l5_mean",
    "m10_mean",
    "daytime_mean",
    "nighttime_mean",
    "day_night_ratio",
    "quietest_hour_value",
    "quietest_hour_clock",
    "active_hour_value",
    "active_hour_clock",
    "active_quiet_amplitude",
]

NHANES_METADATA = [
    "age_years",
    "female",
    "race_ethnicity",
    "income_pir",
    "phq9_total",
    "depression_positive",
    "sleep_hours",
    "sleep_trouble",
    "sleep_disorder",
    "BMXBMI",
    "BMXWAIST",
    "obesity",
    "systolic_avg",
    "diastolic_avg",
    "hypertension",
    "DIQ010",
    "diabetes_yes",
]


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def build_npj_transferable_table() -> pd.DataFrame:
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]
    ra = pd.read_csv(NPJ / "derived_metrics" / "ra_is_by_subject.csv")
    active = pd.read_csv(NPJ / "derived_metrics" / "most_active_hour_acc_defensible_metrics_by_subject.csv")
    quiet = pd.read_csv(NPJ / "derived_metrics" / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    curves = pd.read_csv(NPJ / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv")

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
        meta[["subject"]]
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
    out["active_quiet_amplitude"] = out["active_hour_value"] - out["quietest_hour_value"]
    return out[["subject"] + TRANSFERABLE]


def fit_proxy_model() -> tuple[pd.DataFrame, pd.Series]:
    qvc = pd.read_csv(QVC)
    npj = build_npj_transferable_table().merge(
        qvc[["subject", "quiet_value_consistency_composite"]], on="subject", how="inner"
    )
    df = npj.copy()
    for col in TRANSFERABLE:
        df[f"{col}_z"] = zscore(df[col])
    df["target_z"] = zscore(df["quiet_value_consistency_composite"])
    model_df = df[[f"{c}_z" for c in TRANSFERABLE] + ["target_z"]].dropna()
    X = sm.add_constant(model_df[[f"{c}_z" for c in TRANSFERABLE]], has_constant="add")
    fit = sm.OLS(model_df["target_z"], X).fit()
    coef = fit.params.rename(lambda c: c.replace("_z", ""))
    summary = pd.DataFrame(
        {
            "feature": [c for c in coef.index if c != "const"],
            "beta": [coef[c] for c in coef.index if c != "const"],
        }
    ).sort_values("beta", key=lambda s: s.abs(), ascending=False)
    summary.to_csv(OUT_DIR / "npj_proxy_feature_weights.csv", index=False)
    return summary, coef


def apply_proxy_to_nhanes(coef: pd.Series) -> pd.DataFrame:
    nh = pd.read_csv(NHANES)
    for col in NHANES_SHARED:
        nh[f"{col}_z"] = zscore(nh[col])
    score = pd.Series(coef.get("const", 0.0), index=nh.index, dtype=float)
    for col in NHANES_SHARED:
        score = score + nh[f"{col}_z"] * float(coef.get(col, 0.0))
    nh["sleep_consistency_proxy_score"] = score
    nh.to_csv(OUT_DIR / "nhanes_with_sleep_consistency_proxy.csv", index=False)
    return nh


def association_rows(nh: pd.DataFrame) -> pd.DataFrame:
    rows = []
    x = nh["sleep_consistency_proxy_score"]
    for var in NHANES_METADATA:
        s = nh[var]
        df = pd.DataFrame({"x": x, "y": s}).dropna()
        if len(df) < 50:
            continue
        uniq = sorted(pd.unique(df["y"]))
        if pd.api.types.is_numeric_dtype(df["y"]) and len(uniq) > 8:
            rho, p = stats.spearmanr(df["x"], df["y"])
            effect = rho
            label = "rho"
            means = ""
        elif len(uniq) == 2:
            g0 = df.loc[df["y"] == uniq[0], "x"]
            g1 = df.loc[df["y"] == uniq[1], "x"]
            t, p = stats.ttest_ind(g0, g1, equal_var=False, nan_policy="omit")
            effect = g1.mean() - g0.mean()
            label = "mean_diff_high_minus_low"
            means = f"{uniq[0]}:{g0.mean():.4f}; {uniq[1]}:{g1.mean():.4f}"
        else:
            groups = [df.loc[df["y"] == u, "x"].to_numpy() for u in uniq]
            f, p = stats.f_oneway(*groups)
            effect = f
            label = "anova_F"
            means = "; ".join([f"{u}:{df.loc[df['y']==u,'x'].mean():.4f}" for u in uniq[:8]])
        rows.append(
            {
                "variable": var,
                "n": int(len(df)),
                "effect_label": label,
                "effect_value": float(effect),
                "p_value": float(p),
                "group_means_or_note": means,
            }
        )
    res = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    res["q_value_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh"] < 0.05
    return res


def main() -> None:
    weights, coef = fit_proxy_model()
    nh = apply_proxy_to_nhanes(coef)
    assoc = association_rows(nh)
    assoc.to_csv(OUT_DIR / "metadata_associations.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NHANES sleep-consistency proxy associations\n\n")
        f.write("Proxy was fit in NPJ using clinically transferable actigraphy features to predict the quiet-night consistency composite, then applied to NHANES.\n\n")
        f.write("## NPJ feature weights\n\n")
        f.write(weights.to_csv(index=False))
        f.write("\n## NHANES metadata associations\n\n")
        f.write(assoc.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'npj_proxy_feature_weights.csv'}")
    print(f"Saved: {OUT_DIR / 'nhanes_with_sleep_consistency_proxy.csv'}")
    print(f"Saved: {OUT_DIR / 'metadata_associations.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print("\nNPJ weights")
    print(weights.to_string(index=False))
    print("\nTop NHANES matches")
    print(assoc.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
