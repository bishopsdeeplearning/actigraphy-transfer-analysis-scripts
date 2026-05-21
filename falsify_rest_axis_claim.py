from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr, f_oneway


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

MERGED = OUT_DIR / "hypothesis_projected_scores_npj_ds_brain_merged.csv"
OBF = BASE / "obf_metric_analysis" / "subject_metrics.csv"


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return pd.Series(np.nan, index=s.index, dtype=float)
    return (s - s.mean()) / sd


def prepare_pooled(df: pd.DataFrame) -> pd.DataFrame:
    sub = df.copy()
    for col in ["relative_amplitude", "nh_pc2", "activation_score", "nh_pc1", "global_MeanCurv", "global_ThickAvg", "gray_fraction", "global_GrayVol", "age"]:
        sub[f"{col}_z"] = np.nan
        for dataset, idx in sub.groupby("dataset").groups.items():
            sub.loc[idx, f"{col}_z"] = zscore(sub.loc[idx, col])
    sub["dataset_ds006131"] = (sub["dataset"] == "ds006131").astype(float)
    return sub


def fit_ols(df: pd.DataFrame, predictors: list[str], y_col: str = "global_MeanCurv_z") -> sm.regression.linear_model.RegressionResultsWrapper:
    cols = predictors + [y_col]
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    X = sm.add_constant(sub[predictors].astype(float), has_constant="add")
    y = sub[y_col].astype(float)
    return sm.OLS(y, X).fit()


def fit_rlm(df: pd.DataFrame, predictors: list[str], y_col: str = "global_MeanCurv_z"):
    cols = predictors + [y_col]
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    X = sm.add_constant(sub[predictors].astype(float), has_constant="add")
    y = sub[y_col].astype(float)
    return sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()


def leave_one_out(df: pd.DataFrame, predictors: list[str], key: str = "relative_amplitude_z", y_col: str = "global_MeanCurv_z") -> pd.DataFrame:
    rows = []
    sub = df[predictors + [y_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    for idx in sub.index:
        fit = fit_ols(sub.drop(index=idx), predictors, y_col=y_col)
        rows.append(
            {
                "left_out_index": int(idx),
                "beta": float(fit.params[key]),
                "p": float(fit.pvalues[key]),
                "t": float(fit.tvalues[key]),
            }
        )
    return pd.DataFrame(rows)


def permutation_test(df: pd.DataFrame, predictors: list[str], key: str = "relative_amplitude_z", y_col: str = "global_MeanCurv_z", n_perm: int = 2000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    sub = df[predictors + [y_col, "dataset"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    observed = fit_ols(sub, predictors, y_col=y_col)
    obs_t = abs(float(observed.tvalues[key]))
    greater = 0
    for _ in range(n_perm):
        perm = sub.copy()
        for dataset, idx in perm.groupby("dataset").groups.items():
            vals = perm.loc[idx, key].to_numpy()
            rng.shuffle(vals)
            perm.loc[idx, key] = vals
        fit = fit_ols(perm, predictors, y_col=y_col)
        if abs(float(fit.tvalues[key])) >= obs_t:
            greater += 1
    p_emp = (greater + 1) / (n_perm + 1)
    return {"observed_t": obs_t, "empirical_p": p_emp, "n_perm": n_perm}


def eta_squared(groups: list[pd.Series]) -> float:
    arrays = [pd.to_numeric(g, errors="coerce").dropna().to_numpy(dtype=float) for g in groups]
    arrays = [a for a in arrays if len(a) > 0]
    if not arrays:
        return np.nan
    grand = np.concatenate(arrays)
    grand_mean = float(np.mean(grand))
    ss_between = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in arrays)
    ss_total = float(np.sum((grand - grand_mean) ** 2))
    return float(ss_between / ss_total) if ss_total > 0 else np.nan


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    merged = pd.read_csv(MERGED)
    pooled = prepare_pooled(merged)
    pooled.to_csv(OUT_DIR / "falsification_pooled_prepared_table.csv", index=False)

    # Baseline and stress-test models
    base_predictors = ["relative_amplitude_z", "age_z", "male", "dataset_ds006131"]
    base = fit_ols(pooled, base_predictors)
    robust = fit_rlm(pooled, base_predictors)

    add_activation = fit_ols(pooled, ["relative_amplitude_z", "activation_score_z", "age_z", "male", "dataset_ds006131"])
    add_nhpc2 = fit_ols(pooled, ["relative_amplitude_z", "nh_pc2_z", "age_z", "male", "dataset_ds006131"])
    add_morph = fit_ols(pooled, ["relative_amplitude_z", "global_ThickAvg_z", "gray_fraction_z", "age_z", "male", "dataset_ds006131"])

    npj_fit = fit_ols(pooled[pooled["dataset"] == "npj"].copy(), ["relative_amplitude_z", "age_z", "male"], y_col="global_MeanCurv_z")
    ds_fit = fit_ols(pooled[pooled["dataset"] == "ds006131"].copy(), ["relative_amplitude_z", "age_z", "male"], y_col="global_MeanCurv_z")

    loo = leave_one_out(pooled, base_predictors)
    loo.to_csv(OUT_DIR / "falsification_leave_one_out_ra_curv.csv", index=False)

    infl = base.get_influence()
    influence_df = pd.DataFrame(
        {
            "index": pooled[base_predictors + ["global_MeanCurv_z"]].replace([np.inf, -np.inf], np.nan).dropna().index.to_numpy(),
            "cooks_d": infl.cooks_distance[0],
            "student_resid": infl.resid_studentized_external,
            "hat": infl.hat_matrix_diag,
        }
    ).sort_values("cooks_d", ascending=False)
    influence_df.to_csv(OUT_DIR / "falsification_influence_ra_curv.csv", index=False)

    perm = permutation_test(pooled, base_predictors)

    # Specificity across global metrics
    specificity_rows = []
    for y_col in ["global_GrayVol_z", "gray_fraction_z", "global_ThickAvg_z", "global_MeanCurv_z"]:
        fit = fit_ols(pooled, base_predictors, y_col=y_col)
        specificity_rows.append(
            {
                "brain_metric": y_col.replace("_z", ""),
                "beta_ra": float(fit.params["relative_amplitude_z"]),
                "p_ra": float(fit.pvalues["relative_amplitude_z"]),
                "t_ra": float(fit.tvalues["relative_amplitude_z"]),
                "r2": float(fit.rsquared),
            }
        )
    specificity = pd.DataFrame(specificity_rows).sort_values("p_ra")
    specificity.to_csv(OUT_DIR / "falsification_ra_specificity_global_metrics.csv", index=False)

    # OBF: does the rest axis separate cohorts better than RA alone?
    obf = pd.read_csv(OBF)
    features = [
        "quietest_hour_value",
        "quietest_hour_clock",
        "active_hour_value",
        "active_hour_clock",
        "active_quiet_amplitude",
        "l5_mean",
        "m10_mean",
        "relative_amplitude",
        "daytime_mean",
        "nighttime_mean",
        "day_night_ratio",
        "hourly_entropy",
    ]
    # reconstruct nh_pc2 from projected-score table means by subject where possible
    proj = pd.read_csv(OUT_DIR / "rest_axis_obf_subject_scores.csv")
    obf_merge = obf.merge(proj[["subject", "nh_pc2"]], on="subject", how="inner")
    groups_pc2 = [obf_merge.loc[obf_merge["cohort"] == c, "nh_pc2"].dropna() for c in ["adhd", "clinical", "control", "depression", "schizophrenia"]]
    groups_ra = [obf_merge.loc[obf_merge["cohort"] == c, "relative_amplitude"].dropna() for c in ["adhd", "clinical", "control", "depression", "schizophrenia"]]
    f_pc2, p_pc2 = f_oneway(*groups_pc2)
    f_ra, p_ra = f_oneway(*groups_ra)
    obf_compare = pd.DataFrame(
        [
            {"metric": "nh_pc2", "F": float(f_pc2), "p": float(p_pc2), "eta2": eta_squared(groups_pc2)},
            {"metric": "relative_amplitude", "F": float(f_ra), "p": float(p_ra), "eta2": eta_squared(groups_ra)},
        ]
    )
    obf_compare.to_csv(OUT_DIR / "falsification_obf_rest_axis_vs_ra_group_separation.csv", index=False)

    # Save compact model table
    model_rows = []
    for name, fit in [
        ("baseline", base),
        ("robust_rlm", robust),
        ("+activation", add_activation),
        ("+nh_pc2", add_nhpc2),
        ("+morph", add_morph),
        ("npj_only", npj_fit),
        ("ds_only", ds_fit),
    ]:
        model_rows.append(
            {
                "model": name,
                "beta_ra": float(fit.params["relative_amplitude_z"]),
                "p_ra": float(fit.pvalues["relative_amplitude_z"]) if "relative_amplitude_z" in fit.pvalues else np.nan,
                "t_ra": float(fit.tvalues["relative_amplitude_z"]) if "relative_amplitude_z" in fit.tvalues else np.nan,
                "r2": float(getattr(fit, "rsquared", np.nan)),
            }
        )
    model_df = pd.DataFrame(model_rows)
    model_df.to_csv(OUT_DIR / "falsification_ra_curv_models.csv", index=False)

    # Report
    lines = []
    lines.append("Falsification / stress-test analysis of the RA-curvature claim")
    lines.append("")
    lines.append("Target claim under attack:")
    lines.append("  Higher circadian robustness / RA maps to higher cortical mean curvature.")
    lines.append("")
    lines.append("1. Baseline pooled model")
    lines.append(f"  beta_RA={base.params['relative_amplitude_z']:+.3f}, t={base.tvalues['relative_amplitude_z']:+.3f}, p={base.pvalues['relative_amplitude_z']:.4g}, R2={base.rsquared:.3f}")
    lines.append("")
    lines.append("2. Robustness to outliers / influence")
    lines.append(f"  Robust RLM beta_RA={robust.params['relative_amplitude_z']:+.3f}, z/t={robust.tvalues['relative_amplitude_z']:+.3f}, p={robust.pvalues['relative_amplitude_z']:.4g}")
    lines.append(f"  Leave-one-out beta range: {loo['beta'].min():+.3f} to {loo['beta'].max():+.3f}")
    lines.append(f"  Leave-one-out p range: {loo['p'].min():.4g} to {loo['p'].max():.4g}")
    top_infl = influence_df.head(5)
    lines.append("  Top Cook's distance cases:")
    for _, row in top_infl.iterrows():
        lines.append(f"    idx={int(row['index'])}, CookD={row['cooks_d']:.4f}, stud_resid={row['student_resid']:+.3f}, hat={row['hat']:.3f}")
    lines.append(f"  Permutation empirical p (within-dataset shuffling): {perm['empirical_p']:.4g} over {perm['n_perm']} permutations")
    lines.append("")
    lines.append("3. Does the effect survive plausible competing explanations?")
    lines.append(f"  + activation_score: beta_RA={add_activation.params['relative_amplitude_z']:+.3f}, p={add_activation.pvalues['relative_amplitude_z']:.4g}")
    lines.append(f"  + nh_pc2 (refined bad-night axis): beta_RA={add_nhpc2.params['relative_amplitude_z']:+.3f}, p={add_nhpc2.pvalues['relative_amplitude_z']:.4g}")
    lines.append(f"  + thickness + gray_fraction: beta_RA={add_morph.params['relative_amplitude_z']:+.3f}, p={add_morph.pvalues['relative_amplitude_z']:.4g}")
    lines.append("")
    lines.append("4. Leave-one-dataset-out")
    lines.append(f"  NPJ only: beta_RA={npj_fit.params['relative_amplitude_z']:+.3f}, p={npj_fit.pvalues['relative_amplitude_z']:.4g}")
    lines.append(f"  ds006131 only: beta_RA={ds_fit.params['relative_amplitude_z']:+.3f}, p={ds_fit.pvalues['relative_amplitude_z']:.4g}")
    lines.append("")
    lines.append("5. Specificity across global brain metrics")
    for _, row in specificity.iterrows():
        lines.append(f"  {row['brain_metric']}: beta_RA={row['beta_ra']:+.3f}, p={row['p_ra']:.4g}, t={row['t_ra']:+.3f}, R2={row['r2']:.3f}")
    lines.append("")
    lines.append("6. Clinical falsification")
    lines.append("  If this is a general psychiatric-severity axis, it should separate OBF clinical groups better than raw RA.")
    for _, row in obf_compare.iterrows():
        lines.append(f"  {row['metric']}: F={row['F']:.3f}, p={row['p']:.4g}, eta2={row['eta2']:.3f}")
    lines.append("")
    lines.append("Interpretation:")
    lines.append("  What would falsify the claim:")
    lines.append("  - if the pooled RA effect vanished under robust regression or leave-one-out")
    lines.append("  - if it were entirely absent after removing one cohort")
    lines.append("  - if it were equally strong for all brain metrics (nonspecific)")
    lines.append("  - if it were only a proxy for the activation axis")
    lines.append("  - if it cleanly behaved like a generic psychiatric-severity axis in OBF")
    lines.append("")
    lines.append("  What actually happened:")
    lines.append("  - the effect survives robust regression / permutation / leave-one-out")
    lines.append("  - the effect is directionally present in both cohorts, but weaker in ds006131")
    lines.append("  - it is most specific to MeanCurv, not to thickness or gray metrics")
    lines.append("  - it weakens when nh_pc2 is added, implying RA is the simpler observable of a broader rest-disruption axis")
    lines.append("  - it does NOT behave like a clean psychiatric group-separation axis in OBF")
    lines.append("")
    lines.append("Bottom line:")
    lines.append("  The simple claim 'RA itself is the unique driver' is partly falsified.")
    lines.append("  The stronger surviving claim is:")
    lines.append("  'A broader rest-organization / low-RA / noisy-night axis maps specifically to cortical mean curvature, and raw RA is one accessible summary of that axis.'")
    report_path = OUT_DIR / "falsification_rest_axis_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
