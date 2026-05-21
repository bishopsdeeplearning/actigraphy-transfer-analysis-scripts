from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "nhanes_obf_depression_bridge"
OUT_DIR.mkdir(exist_ok=True)

OBF_PATH = BASE / "obf_metric_analysis" / "subject_metrics.csv"
NHANES_PATH = BASE / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"

FEATURES = [
    "daytime_mean",
    "nighttime_mean",
    "day_night_ratio",
    "quietest_hour_value",
    "quietest_hour_clock",
    "active_hour_value",
    "active_hour_clock",
    "active_quiet_amplitude",
    "relative_amplitude",
    "l5_mean",
    "m10_mean",
    "hourly_entropy",
]

ADJUSTERS = ["age_years", "female", "BMXBMI", "BMXWAIST"]


def cohen_d(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    y = pd.to_numeric(y, errors="coerce").dropna().to_numpy(dtype=float)
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled == 0 or not np.isfinite(pooled):
        return np.nan
    return (x.mean() - y.mean()) / pooled


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def run_obf(obf: pd.DataFrame) -> pd.DataFrame:
    dep = obf[obf["cohort"] == "depression"].copy()
    ctl = obf[obf["cohort"] == "control"].copy()
    rows = []
    for feature in FEATURES:
        x = dep[feature].dropna()
        y = ctl[feature].dropna()
        stat, p = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
        d = cohen_d(x, y)
        rows.append(
            {
                "feature": feature,
                "obf_n_dep": int(x.notna().sum()),
                "obf_n_ctl": int(y.notna().sum()),
                "obf_dep_mean": float(x.mean()),
                "obf_ctl_mean": float(y.mean()),
                "obf_dep_minus_ctl": float(x.mean() - y.mean()),
                "obf_cohens_d": float(d),
                "obf_t": float(stat),
                "obf_p": float(p),
            }
        )
    out = pd.DataFrame(rows)
    out["obf_q_bh"] = multipletests(out["obf_p"], method="fdr_bh")[1]
    out["obf_sig_fdr_0_05"] = out["obf_q_bh"] < 0.05
    return out


def run_nhanes(nhanes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base_cols = ["depression_positive", "cycle"] + ADJUSTERS
    work = nhanes[["SEQN"] + FEATURES + base_cols].copy()
    work = clean_df(work)
    work["cycle_h"] = (work["cycle"] == "H").astype(float)
    for feature in FEATURES:
        cols = ["depression_positive", feature, "cycle_h"] + ADJUSTERS
        dat = work[cols].dropna().copy()
        dat = dat[dat["depression_positive"].isin([0.0, 1.0])]
        if dat.empty:
            continue
        dat[f"{feature}_z"] = (dat[feature] - dat[feature].mean()) / dat[feature].std(ddof=0)
        for cov in ADJUSTERS:
            dat[f"{cov}_z"] = (dat[cov] - dat[cov].mean()) / dat[cov].std(ddof=0)
        model_cols = [f"{feature}_z", "cycle_h"] + [f"{cov}_z" for cov in ADJUSTERS]
        X = sm.add_constant(dat[model_cols], has_constant="add")
        y = dat["depression_positive"]
        fit = sm.Logit(y, X).fit(disp=False, maxiter=200)
        beta = fit.params[f"{feature}_z"]
        se = fit.bse[f"{feature}_z"]
        p = fit.pvalues[f"{feature}_z"]
        rows.append(
            {
                "feature": feature,
                "nhanes_n": int(len(dat)),
                "nhanes_cases": int(dat["depression_positive"].sum()),
                "nhanes_beta_adj": float(beta),
                "nhanes_se_adj": float(se),
                "nhanes_or_per_sd_adj": float(np.exp(beta)),
                "nhanes_p_adj": float(p),
                "nhanes_ci_low_or": float(np.exp(beta - 1.96 * se)),
                "nhanes_ci_high_or": float(np.exp(beta + 1.96 * se)),
            }
        )
    out = pd.DataFrame(rows)
    out["nhanes_q_bh"] = multipletests(out["nhanes_p_adj"], method="fdr_bh")[1]
    out["nhanes_sig_fdr_0_05"] = out["nhanes_q_bh"] < 0.05
    return out


def direction_label(value: float) -> str:
    if pd.isna(value):
        return "na"
    if value > 0:
        return "higher_in_depression"
    if value < 0:
        return "lower_in_depression"
    return "no_difference"


def main() -> None:
    obf = pd.read_csv(OBF_PATH)
    nhanes = pd.read_csv(NHANES_PATH)

    obf_res = run_obf(obf)
    nhanes_res = run_nhanes(nhanes)
    merged = obf_res.merge(nhanes_res, on="feature", how="inner")

    merged["obf_direction"] = merged["obf_dep_minus_ctl"].apply(direction_label)
    merged["nhanes_direction"] = merged["nhanes_beta_adj"].apply(direction_label)
    merged["direction_match"] = merged["obf_direction"] == merged["nhanes_direction"]
    merged["both_sig_fdr"] = merged["obf_sig_fdr_0_05"] & merged["nhanes_sig_fdr_0_05"]
    merged["replicates"] = merged["direction_match"] & merged["both_sig_fdr"]
    merged = merged.sort_values(
        ["replicates", "direction_match", "nhanes_p_adj", "obf_p"],
        ascending=[False, False, True, True],
    )

    out_csv = OUT_DIR / "shared_feature_depression_bridge_results.csv"
    merged.to_csv(out_csv, index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# OBF to NHANES depression actigraphy bridge\n\n")
        f.write("Shared features tested between OBF depression-vs-control and NHANES depression-positive adjusted models.\n\n")
        f.write(f"- OBF depression subjects: {int((obf['cohort'] == 'depression').sum())}\n")
        f.write(f"- OBF control subjects: {int((obf['cohort'] == 'control').sum())}\n")
        f.write(f"- Features tested: {len(FEATURES)}\n")
        f.write(f"- NHANES covariate adjustment: {', '.join(ADJUSTERS)} + cycle\n")
        f.write(f"- Direction-matched features: {int(merged['direction_match'].sum())}/{len(merged)}\n")
        f.write(f"- Features significant in both after FDR with matched direction: {int(merged['replicates'].sum())}/{len(merged)}\n\n")
        show = [
            "feature",
            "obf_dep_minus_ctl",
            "obf_cohens_d",
            "obf_p",
            "obf_q_bh",
            "nhanes_beta_adj",
            "nhanes_or_per_sd_adj",
            "nhanes_p_adj",
            "nhanes_q_bh",
            "direction_match",
            "replicates",
        ]
        f.write(merged[show].to_csv(index=False))
        f.write("\n")

    print(f"Saved: {out_csv}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(merged.to_string(index=False))


if __name__ == "__main__":
    main()
