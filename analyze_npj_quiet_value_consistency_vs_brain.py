from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_quiet_value_consistency_brain"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / sd


def main() -> None:
    nightly = pd.read_csv(NPJ / "derived_metrics" / "canonical_quiet_hour_nightly_metrics_long.csv")
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]
    fs_global = pd.read_csv(NPJ / "freesurfer" / "global_aparc_pial_cortical_metrics_by_subject.csv")
    fs_all = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv")

    # Proxy for "quiet value consistency": lower night-to-night SD/CV of quiet-hour activity means higher consistency.
    qvc = (
        nightly.groupby("subject")
        .agg(
            n_nights=("acc_std", "size"),
            quiet_hour_acc_std_mean=("acc_std", "mean"),
            quiet_hour_acc_std_sd=("acc_std", "std"),
            quiet_hour_acc_inactivity_mean=("acc_inactivity_fraction", "mean"),
            quiet_hour_acc_inactivity_sd=("acc_inactivity_fraction", "std"),
            quiet_hour_jerk_mean=("acc_jerk_rms", "mean"),
            quiet_hour_jerk_sd=("acc_jerk_rms", "std"),
        )
        .reset_index()
    )
    qvc["quiet_value_consistency_accstd"] = -zscore(qvc["quiet_hour_acc_std_sd"])
    qvc["quiet_value_consistency_inactivity"] = -zscore(qvc["quiet_hour_acc_inactivity_sd"])
    qvc["quiet_value_consistency_jerk"] = -zscore(qvc["quiet_hour_jerk_sd"])
    qvc["quiet_value_consistency_composite"] = qvc[
        [
            "quiet_value_consistency_accstd",
            "quiet_value_consistency_inactivity",
            "quiet_value_consistency_jerk",
        ]
    ].mean(axis=1, skipna=True)

    merged_global = qvc.merge(meta[["subject", "age", "male"]], on="subject", how="left").merge(fs_global, on="subject", how="inner")
    merged_global["age_z"] = zscore(merged_global["age"])
    merged_global["male"] = pd.to_numeric(merged_global["male"], errors="coerce")

    predictors = [
        "quiet_value_consistency_accstd",
        "quiet_value_consistency_inactivity",
        "quiet_value_consistency_jerk",
        "quiet_value_consistency_composite",
    ]
    global_metrics = [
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

    global_rows = []
    for pred in predictors:
        for metric in global_metrics:
            df = merged_global[[pred, metric, "age_z", "male"]].copy()
            df[pred] = pd.to_numeric(df[pred], errors="coerce")
            df[metric] = pd.to_numeric(df[metric], errors="coerce")
            df["pred_z"] = zscore(df[pred])
            df = df.dropna()
            X = sm.add_constant(df[["pred_z", "age_z", "male"]], has_constant="add")
            fit = sm.OLS(df[metric], X).fit()
            beta = float(fit.params["pred_z"])
            global_rows.append(
                {
                    "predictor": pred,
                    "metric": metric,
                    "n": int(len(df)),
                    "beta_adj_age_sex": beta,
                    "se": float(fit.bse["pred_z"]),
                    "t": float(fit.tvalues["pred_z"]),
                    "p_value": float(fit.pvalues["pred_z"]),
                    "direction": "higher_consistency_higher_metric" if beta > 0 else "higher_consistency_lower_metric",
                }
            )
    global_res = pd.DataFrame(global_rows).sort_values("p_value").reset_index(drop=True)
    global_res["q_value_bh_global"] = multipletests(global_res["p_value"], method="fdr_bh")[1]
    global_res["significant_fdr_0_05"] = global_res["q_value_bh_global"] < 0.05
    global_res.to_csv(OUT_DIR / "quiet_value_consistency_global_results.csv", index=False)

    # Brain-wide screen for the composite predictor.
    cortical_cols = [
        c
        for c in fs_all.columns
        if c != "subject" and c.startswith(("lh_", "rh_")) and "__measure__" not in c and any(tag in c for tag in ["aparc", "DKTatlas", "pial", "a2009s"])
    ]
    merged_brain = qvc.merge(meta[["subject", "age", "male"]], on="subject", how="left").merge(fs_all[["subject"] + cortical_cols], on="subject", how="inner")
    merged_brain["age_z"] = zscore(merged_brain["age"])
    merged_brain["male"] = pd.to_numeric(merged_brain["male"], errors="coerce")
    merged_brain["pred_z"] = zscore(merged_brain["quiet_value_consistency_composite"])

    brain_rows = []
    for metric in cortical_cols:
        df = merged_brain[[metric, "pred_z", "age_z", "male"]].copy()
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        df = df.dropna()
        if len(df) < 15:
            continue
        X = sm.add_constant(df[["pred_z", "age_z", "male"]], has_constant="add")
        fit = sm.OLS(df[metric], X).fit()
        beta = float(fit.params["pred_z"])
        brain_rows.append(
            {
                "metric": metric,
                "n": int(len(df)),
                "beta_adj_age_sex": beta,
                "se": float(fit.bse["pred_z"]),
                "t": float(fit.tvalues["pred_z"]),
                "p_value": float(fit.pvalues["pred_z"]),
                "direction": "higher_consistency_higher_metric" if beta > 0 else "higher_consistency_lower_metric",
            }
        )
    brain_res = pd.DataFrame(brain_rows).sort_values("p_value").reset_index(drop=True)
    brain_res["q_value_bh_brainwide"] = multipletests(brain_res["p_value"], method="fdr_bh")[1]
    brain_res["significant_fdr_0_05"] = brain_res["q_value_bh_brainwide"] < 0.05
    brain_res.to_csv(OUT_DIR / "quiet_value_consistency_brainwide_results.csv", index=False)

    qvc.to_csv(OUT_DIR / "subject_quiet_value_consistency_scores.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ quiet-value-consistency proxy vs brain metrics\n\n")
        f.write("This uses a derived proxy from night-to-night quiet-hour variability, since an exact precomputed `quiet_value_consistency` column is not present in the NPJ dataset.\n\n")
        f.write("Higher values mean more night-to-night consistency in quiet-hour activity.\n\n")
        f.write("## Global results\n\n")
        f.write(global_res.to_csv(index=False))
        f.write("\n## Brain-wide composite results\n\n")
        f.write(brain_res.head(100).to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'subject_quiet_value_consistency_scores.csv'}")
    print(f"Saved: {OUT_DIR / 'quiet_value_consistency_global_results.csv'}")
    print(f"Saved: {OUT_DIR / 'quiet_value_consistency_brainwide_results.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print("\nGlobal results")
    print(global_res.to_string(index=False))
    print("\nBrain-wide composite summary")
    print(f"Tests: {len(brain_res)}")
    print(f"FDR significant: {int(brain_res['significant_fdr_0_05'].sum())}")
    print(brain_res.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
