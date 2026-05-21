from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "obf_precuneus_like_phenotype"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / sd


def cohens_d(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    y = pd.to_numeric(y, errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < 2 or len(y) < 2:
        return np.nan
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    pooled = np.sqrt(((len(x) - 1) * vx + (len(y) - 1) * vy) / (len(x) + len(y) - 2))
    if pooled == 0 or not np.isfinite(pooled):
        return np.nan
    return (x.mean() - y.mean()) / pooled


def main() -> None:
    obf = pd.read_csv(BASE / "obf_metric_analysis" / "subject_metrics.csv")

    # Transferable/analog score from the NPJ right-precuneus pattern using only features available in OBF.
    score_parts = {
        "relative_amplitude": +1,
        "quietest_hour_clock": +1,
        "quiet_hour_consistency": +1,
        "quiet_value_consistency": +1,
        "quietest_hour_value": -1,
        "l5_mean": -1,
    }
    for feature, sign in score_parts.items():
        obf[f"{feature}_precz"] = zscore(obf[feature]) * sign
    score_cols = [f"{feature}_precz" for feature in score_parts]
    obf["precuneus_like_acc_score"] = obf[score_cols].mean(axis=1, skipna=True)

    means = obf.groupby("cohort")["precuneus_like_acc_score"].agg(["mean", "std", "count"]).reset_index()
    means["sem"] = means["std"] / np.sqrt(means["count"])

    groups = [sub["precuneus_like_acc_score"].dropna().to_numpy() for _, sub in obf.groupby("cohort")]
    cohort_names = list(obf.groupby("cohort").groups.keys())
    f_stat, p_anova = stats.f_oneway(*groups)

    # Cohort vs control comparisons.
    control = obf.loc[obf["cohort"] == "control", "precuneus_like_acc_score"].dropna()
    pair_rows = []
    for cohort in ["adhd", "clinical", "depression", "schizophrenia"]:
        vals = obf.loc[obf["cohort"] == cohort, "precuneus_like_acc_score"].dropna()
        t, p = stats.ttest_ind(vals, control, equal_var=False, nan_policy="omit")
        pair_rows.append(
            {
                "comparison": f"{cohort}_vs_control",
                "mean_diff": float(vals.mean() - control.mean()),
                "cohens_d": float(cohens_d(vals, control)),
                "p_value": float(p),
            }
        )
    pair_df = pd.DataFrame(pair_rows)
    pair_df["q_value_bh"] = multipletests(pair_df["p_value"], method="fdr_bh")[1]
    pair_df["significant_fdr_0_05"] = pair_df["q_value_bh"] < 0.05

    obf[
        ["cohort", "subject", "precuneus_like_acc_score"] + list(score_parts.keys())
    ].to_csv(OUT_DIR / "subject_precuneus_like_scores.csv", index=False)
    means.to_csv(OUT_DIR / "cohort_summary.csv", index=False)
    pair_df.to_csv(OUT_DIR / "cohort_vs_control_tests.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# OBF transferable right-precuneus-like ACC phenotype\n\n")
        f.write("This is a transferred/approximate ACC phenotype derived from the NPJ right precuneus pial mean-curvature signature using overlapping OBF features only.\n\n")
        f.write("Score components:\n")
        for feature, sign in score_parts.items():
            arrow = "+" if sign > 0 else "-"
            f.write(f"- {arrow} {feature}\n")
        f.write(f"\nOverall ANOVA across cohorts: F = {f_stat:.4f}, p = {p_anova:.6g}\n\n")
        f.write("## Cohort means\n\n")
        f.write(means.to_csv(index=False))
        f.write("\n## Cohort vs control\n\n")
        f.write(pair_df.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'subject_precuneus_like_scores.csv'}")
    print(f"Saved: {OUT_DIR / 'cohort_summary.csv'}")
    print(f"Saved: {OUT_DIR / 'cohort_vs_control_tests.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(f"ANOVA F={f_stat:.4f} p={p_anova:.6g}")
    print(means.to_string(index=False))
    print(pair_df.to_string(index=False))


if __name__ == "__main__":
    main()
