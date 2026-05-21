from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

NHANES = BASE / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
OBF = BASE / "obf_metric_analysis" / "subject_metrics.csv"
NPJ = OUT_DIR / "nhanes_phenotypes_applied_to_npj.csv"
DS = OUT_DIR / "nhanes_phenotypes_applied_to_ds006131.csv"
GLOBAL_BRAIN = OUT_DIR / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"

FEATURES = [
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
BRAIN_METRICS = ["global_GrayVol", "gray_fraction", "global_ThickAvg", "global_MeanCurv"]
NHANES_HEALTH_VARS = [
    "BMXBMI",
    "BMXWAIST",
    "sleep_hours",
    "phq9_total",
    "systolic_avg",
    "diastolic_avg",
    "obesity",
    "diabetes_yes",
    "hypertension",
    "depression_positive",
]


def zscore_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce")
        sd = s.std(ddof=0)
        out[col] = (s - s.mean()) / sd if np.isfinite(sd) and sd > 0 else np.nan
    return out


def bh(series: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index, dtype=float)
    mask = series.notna()
    if mask.any():
        out.loc[mask] = multipletests(series.loc[mask], method="fdr_bh")[1]
    return out


def fit_single_score(df: pd.DataFrame, score_col: str, brain_metric: str, pooled: bool) -> dict[str, object]:
    cols = ["age", "male", score_col, brain_metric] + (["dataset"] if pooled else [])
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    if n < 20 or sub[score_col].nunique() < 2 or sub[brain_metric].nunique() < 2:
        return {"score": score_col, "brain_metric": brain_metric, "n": n}

    if pooled:
        sub["score_z"] = np.nan
        sub["brain_z"] = np.nan
        sub["age_z"] = np.nan
        for dataset, idx in sub.groupby("dataset").groups.items():
            sub.loc[idx, "score_z"] = zscore_frame(sub.loc[idx], [score_col])[score_col]
            sub.loc[idx, "brain_z"] = zscore_frame(sub.loc[idx], [brain_metric])[brain_metric]
            sub.loc[idx, "age_z"] = zscore_frame(sub.loc[idx], ["age"])["age"]
        sub = sub.dropna(subset=["score_z", "brain_z", "age_z"]).copy()
        X = pd.DataFrame(
            {
                "score_z": pd.to_numeric(sub["score_z"], errors="coerce").astype(float),
                "age_z": pd.to_numeric(sub["age_z"], errors="coerce").astype(float),
                "male": pd.to_numeric(sub["male"], errors="coerce").astype(float),
                "dataset_ds006131": (sub["dataset"] == "ds006131").astype(float),
            }
        )
        y = sub["brain_z"].astype(float)
    else:
        work = pd.DataFrame(
            {
                "score_z": zscore_frame(sub, [score_col])[score_col],
                "brain_z": zscore_frame(sub, [brain_metric])[brain_metric],
                "age_z": zscore_frame(sub, ["age"])["age"],
                "male": pd.to_numeric(sub["male"], errors="coerce"),
            }
        ).dropna()
        X = work[["score_z", "age_z", "male"]].astype(float)
        y = work["brain_z"].astype(float)
        sub = work

    if len(y) < 20 or X["score_z"].nunique() < 2:
        return {"score": score_col, "brain_metric": brain_metric, "n": len(y)}
    X = sm.add_constant(X, has_constant="add")
    fit = sm.OLS(y, X).fit()
    return {
        "score": score_col,
        "brain_metric": brain_metric,
        "n": int(len(y)),
        "beta_score_z": float(fit.params["score_z"]),
        "p_score": float(fit.pvalues["score_z"]),
        "t_score": float(fit.tvalues["score_z"]),
        "beta_age_z": float(fit.params["age_z"]),
        "p_age": float(fit.pvalues["age_z"]),
        "t_age": float(fit.tvalues["age_z"]),
        "beta_male": float(fit.params["male"]),
        "p_male": float(fit.pvalues["male"]),
        "t_male": float(fit.tvalues["male"]),
        "r2": float(fit.rsquared),
        "score_stronger_than_both": abs(float(fit.tvalues["score_z"])) > abs(float(fit.tvalues["age_z"])) and abs(float(fit.tvalues["score_z"])) > abs(float(fit.tvalues["male"])),
    }


def fit_joint_model(df: pd.DataFrame, score_cols: list[str], brain_metric: str) -> dict[str, object]:
    cols = ["dataset", "age", "male", brain_metric, *score_cols]
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 30:
        return {"brain_metric": brain_metric, "n": len(sub)}

    for col in score_cols + [brain_metric, "age"]:
        zname = f"{col}_z"
        sub[zname] = np.nan
        for dataset, idx in sub.groupby("dataset").groups.items():
            sub.loc[idx, zname] = zscore_frame(sub.loc[idx], [col])[col]
    sub = sub.dropna().copy()
    if len(sub) < 30:
        return {"brain_metric": brain_metric, "n": len(sub)}

    X = pd.DataFrame(
        {
            "age_z": sub["age_z"].astype(float),
            "male": pd.to_numeric(sub["male"], errors="coerce").astype(float),
            "dataset_ds006131": (sub["dataset"] == "ds006131").astype(float),
        }
    )
    for col in score_cols:
        X[f"{col}_z"] = sub[f"{col}_z"].astype(float)
    y = sub[f"{brain_metric}_z"].astype(float)
    X = sm.add_constant(X, has_constant="add")
    fit = sm.OLS(y, X).fit()
    row = {"brain_metric": brain_metric, "n": int(len(sub)), "r2": float(fit.rsquared)}
    for col in score_cols:
        row[f"beta_{col}"] = float(fit.params[f"{col}_z"])
        row[f"p_{col}"] = float(fit.pvalues[f"{col}_z"])
        row[f"t_{col}"] = float(fit.tvalues[f"{col}_z"])
    row["beta_age"] = float(fit.params["age_z"])
    row["p_age"] = float(fit.pvalues["age_z"])
    row["t_age"] = float(fit.tvalues["age_z"])
    row["beta_male"] = float(fit.params["male"])
    row["p_male"] = float(fit.pvalues["male"])
    row["t_male"] = float(fit.tvalues["male"])
    return row


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    # Load shared-feature datasets
    nh = pd.read_csv(NHANES)
    obf = pd.read_csv(OBF)
    npj = pd.read_csv(NPJ)
    ds = pd.read_csv(DS)
    brain = pd.read_csv(GLOBAL_BRAIN)

    # Harmonize sex variable
    nh["male"] = 1 - pd.to_numeric(nh["female"], errors="coerce")
    obf["male"] = np.nan
    npj["male"] = np.nan
    ds["male"] = np.nan

    # 1) NHANES latent axes
    nh_sub = nh.dropna(subset=FEATURES).copy()
    X_nh = zscore_frame(nh_sub, FEATURES)
    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(X_nh[FEATURES])
    nh_sub["nh_pc1_raw"] = pcs[:, 0]
    nh_sub["nh_pc2_raw"] = pcs[:, 1]

    # Orient PC1 so higher = healthier: lower BMI/waist/PHQ9, higher sleep_hours
    orient_signal = (
        -pd.to_numeric(nh_sub["BMXBMI"], errors="coerce").corr(nh_sub["nh_pc1_raw"])
        -pd.to_numeric(nh_sub["BMXWAIST"], errors="coerce").corr(nh_sub["nh_pc1_raw"])
        -pd.to_numeric(nh_sub["phq9_total"], errors="coerce").corr(nh_sub["nh_pc1_raw"])
        +pd.to_numeric(nh_sub["sleep_hours"], errors="coerce").corr(nh_sub["nh_pc1_raw"])
    )
    if orient_signal < 0:
        nh_sub["nh_pc1"] = -nh_sub["nh_pc1_raw"]
        pc1_loadings = -pca.components_[0]
    else:
        nh_sub["nh_pc1"] = nh_sub["nh_pc1_raw"]
        pc1_loadings = pca.components_[0]

    # Orient PC2 so higher = later/noisier phase: later quietest hour and higher nighttime_mean
    orient_signal2 = (
        pd.to_numeric(nh_sub["quietest_hour_clock"], errors="coerce").corr(nh_sub["nh_pc2_raw"])
        +pd.to_numeric(nh_sub["nighttime_mean"], errors="coerce").corr(nh_sub["nh_pc2_raw"])
    )
    if orient_signal2 < 0:
        nh_sub["nh_pc2"] = -nh_sub["nh_pc2_raw"]
        pc2_loadings = -pca.components_[1]
    else:
        nh_sub["nh_pc2"] = nh_sub["nh_pc2_raw"]
        pc2_loadings = pca.components_[1]

    nh_loadings = pd.DataFrame(
        {
            "feature": FEATURES,
            "pc1_loading": pc1_loadings,
            "pc2_loading": pc2_loadings,
        }
    )
    nh_loadings.to_csv(OUT_DIR / "hypothesis_nhanes_pca_loadings.csv", index=False)

    nh_health_assoc = []
    for pc in ["nh_pc1", "nh_pc2"]:
        for var in NHANES_HEALTH_VARS:
            sub = nh_sub[[pc, var, "age_years"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
            if len(sub) < 100:
                continue
            work = pd.DataFrame(
                {
                    "pc_z": zscore_frame(sub, [pc])[pc],
                    "y": pd.to_numeric(sub[var], errors="coerce"),
                    "age_z": zscore_frame(sub, ["age_years"])["age_years"],
                }
            ).dropna()
            if work["y"].isin([0, 1]).all() and work["y"].nunique() == 2:
                X = sm.add_constant(work[["pc_z", "age_z"]], has_constant="add")
                fit = sm.Logit(work["y"], X).fit(disp=0, maxiter=200)
                nh_health_assoc.append(
                    {
                        "score": pc,
                        "variable": var,
                        "type": "binary",
                        "n": int(len(work)),
                        "beta_score_z": float(fit.params["pc_z"]),
                        "p_score": float(fit.pvalues["pc_z"]),
                        "effect": float(np.exp(fit.params["pc_z"])),
                    }
                )
            else:
                work["y_z"] = zscore_frame(work, ["y"])["y"]
                X = sm.add_constant(work[["pc_z", "age_z"]], has_constant="add")
                fit = sm.OLS(work["y_z"], X).fit()
                nh_health_assoc.append(
                    {
                        "score": pc,
                        "variable": var,
                        "type": "continuous",
                        "n": int(len(work)),
                        "beta_score_z": float(fit.params["pc_z"]),
                        "p_score": float(fit.pvalues["pc_z"]),
                        "effect": float(fit.params["pc_z"]),
                    }
                )
    nh_health_assoc = pd.DataFrame(nh_health_assoc)
    nh_health_assoc["q_value_bh"] = bh(pd.to_numeric(nh_health_assoc["p_score"], errors="coerce"))
    nh_health_assoc.to_csv(OUT_DIR / "hypothesis_nhanes_pc_health_associations.csv", index=False)

    # Project NHANES PCs to NPJ and ds using within-dataset z-scored shared features
    def project_pcs(df: pd.DataFrame) -> pd.DataFrame:
        sub = df.dropna(subset=FEATURES).copy()
        Z = zscore_frame(sub, FEATURES)
        sub["nh_pc1"] = Z[FEATURES].to_numpy() @ pc1_loadings
        sub["nh_pc2"] = Z[FEATURES].to_numpy() @ pc2_loadings
        return sub

    npj_pc = project_pcs(npj)
    ds_pc = project_pcs(ds)
    brain_features = pd.concat(
        [
            npj_pc[["dataset", "subject", *FEATURES, "nh_pc1", "nh_pc2"]],
            ds_pc[["dataset", "subject", *FEATURES, "nh_pc1", "nh_pc2"]],
        ],
        ignore_index=True,
    )
    merged = brain.merge(brain_features, on=["dataset", "subject"], how="inner")

    # 2) OBF supervised psychiatric axis
    obf_sub = obf.dropna(subset=FEATURES + ["cohort"]).copy()
    obf_train = obf_sub[obf_sub["cohort"].isin(["adhd", "control", "depression", "schizophrenia"])].copy()
    obf_train["severe_low"] = obf_train["cohort"].isin(["depression", "schizophrenia"]).astype(int)
    Z_obf = zscore_frame(obf_train, FEATURES)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    clf.fit(Z_obf[FEATURES], obf_train["severe_low"])
    coef = clf.coef_[0]
    obf_weights = pd.DataFrame({"feature": FEATURES, "psychiatric_axis_weight": coef})
    obf_weights.to_csv(OUT_DIR / "hypothesis_obf_supervised_axis_weights.csv", index=False)

    def project_obf_axis(df: pd.DataFrame) -> pd.DataFrame:
        sub = df.dropna(subset=FEATURES).copy()
        Z = zscore_frame(sub, FEATURES)
        logits = Z[FEATURES].to_numpy() @ coef
        sub["obf_psy_axis"] = logits
        return sub

    npj_psy = project_obf_axis(npj_pc)
    ds_psy = project_obf_axis(ds_pc)

    # 3) Construct interpretable activation composite
    def add_activation_score(df: pd.DataFrame) -> pd.DataFrame:
        sub = df.copy()
        Z = zscore_frame(sub, ["daytime_mean", "m10_mean", "active_hour_value", "active_quiet_amplitude"])
        sub["activation_score"] = Z.mean(axis=1)
        return sub

    npj_all = add_activation_score(npj_psy)
    ds_all = add_activation_score(ds_psy)

    feature_projection = pd.concat(
        [
            npj_all[["dataset", "subject", "nh_pc1", "nh_pc2", "obf_psy_axis", "activation_score", "relative_amplitude"]],
            ds_all[["dataset", "subject", "nh_pc1", "nh_pc2", "obf_psy_axis", "activation_score", "relative_amplitude"]],
        ],
        ignore_index=True,
    )
    feature_projection.to_csv(OUT_DIR / "hypothesis_projected_scores_npj_ds.csv", index=False)

    merged = brain.merge(feature_projection, on=["dataset", "subject"], how="inner")
    merged.to_csv(OUT_DIR / "hypothesis_projected_scores_npj_ds_brain_merged.csv", index=False)

    # 4) Single-score brain models
    score_cols = ["nh_pc1", "nh_pc2", "obf_psy_axis", "activation_score", "relative_amplitude"]
    score_rows = []
    for dataset_name in ["npj", "ds006131"]:
        df = merged[merged["dataset"] == dataset_name].copy()
        for score in score_cols:
            for brain_metric in BRAIN_METRICS:
                row = fit_single_score(df, score, brain_metric, pooled=False)
                row["dataset"] = dataset_name
                score_rows.append(row)
    for score in score_cols:
        for brain_metric in BRAIN_METRICS:
            row = fit_single_score(merged.copy(), score, brain_metric, pooled=True)
            row["dataset"] = "pooled"
            score_rows.append(row)
    score_df = pd.DataFrame(score_rows)
    score_df["q_value_bh"] = np.nan
    for dataset_name in ["npj", "ds006131", "pooled"]:
        mask = score_df["dataset"] == dataset_name
        score_df.loc[mask, "q_value_bh"] = bh(pd.to_numeric(score_df.loc[mask, "p_score"], errors="coerce")).to_numpy()
    score_df.to_csv(OUT_DIR / "hypothesis_scores_vs_global_brain.csv", index=False)

    # 5) Joint pooled dissociation model
    joint_scores = ["relative_amplitude", "activation_score", "obf_psy_axis", "nh_pc1"]
    joint_rows = [fit_joint_model(merged.copy(), joint_scores, metric) for metric in BRAIN_METRICS]
    joint_df = pd.DataFrame(joint_rows)
    joint_df.to_csv(OUT_DIR / "hypothesis_joint_pooled_models.csv", index=False)

    # 6) Synthesis report
    lines = []
    lines.append("Integrated multi-hypothesis exploration")
    lines.append("")
    lines.append("Hypothesis A: a NHANES-derived continuous circadian-health axis maps to brain more strongly than raw RA alone.")
    lines.append("Hypothesis B: a supervised psychiatric low-activation axis learned in OBF transfers into the MRI cohorts.")
    lines.append("Hypothesis C: distinct wearable dimensions map to distinct brain dimensions: RA->curvature, activation->thickness, psychiatric low-activation/health axes->gray fraction or volume.")
    lines.append("")

    lines.append("NHANES PCA loadings (top absolute features):")
    for pc_name, col in [("PC1", "pc1_loading"), ("PC2", "pc2_loading")]:
        top = nh_loadings.reindex(nh_loadings[col].abs().sort_values(ascending=False).index).head(6)
        lines.append(f"  {pc_name}")
        for _, row in top.iterrows():
            lines.append(f"    {row['feature']}: {row[col]:+.3f}")
    lines.append("")

    lines.append("NHANES health-axis associations (top hits):")
    for score in ["nh_pc1", "nh_pc2"]:
        sub = nh_health_assoc[nh_health_assoc["score"] == score].sort_values(["q_value_bh", "p_score"]).head(6)
        lines.append(f"  {score}")
        for _, row in sub.iterrows():
            eff = f"OR/SD={row['effect']:.3f}" if row["type"] == "binary" else f"beta_z={row['effect']:+.3f}"
            lines.append(f"    {row['variable']}: p={row['p_score']:.4g}, q={row['q_value_bh']:.4g}, {eff}")
    lines.append("")

    lines.append("Projected score vs brain results: best hits")
    for dataset_name in ["npj", "ds006131", "pooled"]:
        sub = score_df[score_df["dataset"] == dataset_name].dropna(subset=["p_score"]).sort_values(["q_value_bh", "p_score"]).head(8)
        lines.append(f"  {dataset_name}")
        for _, row in sub.iterrows():
            lines.append(
                f"    {row['score']} -> {row['brain_metric']}: beta={row['beta_score_z']:+.3f}, p={row['p_score']:.4g}, q={row['q_value_bh']:.4g}, stronger_than_both={row['score_stronger_than_both']}"
            )
    lines.append("")

    lines.append("Joint pooled models (all major axes together):")
    for _, row in joint_df.iterrows():
        lines.append(f"  {row['brain_metric']} (n={int(row['n'])}, R2={row['r2']:.3f})")
        for score in joint_scores:
            lines.append(
                f"    {score}: beta={row[f'beta_{score}']:+.3f}, p={row[f'p_{score}']:.4g}, t={row[f't_{score}']:+.3f}"
            )
        lines.append(f"    age: beta={row['beta_age']:+.3f}, p={row['p_age']:.4g}, t={row['t_age']:+.3f}")
        lines.append(f"    male: beta={row['beta_male']:+.3f}, p={row['p_male']:.4g}, t={row['t_male']:+.3f}")
    lines.append("")

    # Some explicit synthesis
    pooled_top = score_df[score_df["dataset"] == "pooled"].dropna(subset=["p_score"]).sort_values(["q_value_bh", "p_score"])
    lines.append("Synthesis:")
    top = pooled_top.iloc[0]
    lines.append(
        f"- Strongest pooled single-score hit in this search: {top['score']} -> {top['brain_metric']} "
        f"(beta={top['beta_score_z']:+.3f}, p={top['p_score']:.4g}, q={top['q_value_bh']:.4g})."
    )
    ra_curv = pooled_top[(pooled_top["score"] == "relative_amplitude") & (pooled_top["brain_metric"] == "global_MeanCurv")]
    if not ra_curv.empty:
        r = ra_curv.iloc[0]
        lines.append(
            f"- The prior RA -> global_MeanCurv result remains in the integrated table: beta={r['beta_score_z']:+.3f}, p={r['p_score']:.4g}, q={r['q_value_bh']:.4g}."
        )
    act_thick = pooled_top[(pooled_top["score"] == "activation_score") & (pooled_top["brain_metric"] == "global_ThickAvg")]
    if not act_thick.empty:
        a = act_thick.iloc[0]
        lines.append(
            f"- Activation_score -> global_ThickAvg: beta={a['beta_score_z']:+.3f}, p={a['p_score']:.4g}, q={a['q_value_bh']:.4g}."
        )
    lines.append("- If RA and activation remain separable in the joint models, that supports a dual-axis story rather than a single generic health axis.")
    lines.append("- If NHANES PC1 or the OBF psychiatric axis outperform RA/activation, that would argue for a broader latent phenotype driving the brain effects.")

    report_path = OUT_DIR / "integrated_hypothesis_exploration_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
