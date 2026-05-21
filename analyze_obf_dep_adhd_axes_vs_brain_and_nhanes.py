from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import ttest_ind

import analyze_obf_clinical_axis_transfer_to_brain as core


BASE = Path(r"C:\shared\acc")
OUT = BASE / "cross_dataset_results"

OBF_METRICS = BASE / "obf_metric_analysis" / "subject_metrics.csv"
NHANES_ASSOC = BASE / "nhanes_actigraphy_associations" / "association_results.csv"
NHANES_SUBJECTS = BASE / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
MRI_FEATURES = OUT / "obf_clinical_axis_projected_features_npj_ds.csv"
GLOBAL_BRAIN = OUT / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"
ROI_BRAIN = OUT / "pooled_core_features_vs_roi_pial68_merged.csv"
HYPOTHESIS_SCORES = OUT / "hypothesis_projected_scores_npj_ds_brain_merged.csv"
NHANES_LOADINGS = OUT / "hypothesis_nhanes_pca_loadings.csv"

FEATURES = core.TRANSFER_FEATURES
GLOBAL_METRICS = core.GLOBAL_METRICS


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    var = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    if not np.isfinite(var) or var <= 0:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt(var))


def fit_nhanes_linear(df: pd.DataFrame, feature: str, outcome: str) -> dict[str, float]:
    sub = df[[feature, outcome, "age_years", "female"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    sub[f"{feature}_z"] = core.zscore_series(sub[feature])
    X = sm.add_constant(sub[[f"{feature}_z", "age_years", "female"]], has_constant="add")
    model = sm.OLS(sub[outcome], X).fit()
    return {
        "n": int(len(sub)),
        "beta_feature_z": float(model.params[f"{feature}_z"]),
        "p_value": float(model.pvalues[f"{feature}_z"]),
        "t_value": float(model.tvalues[f"{feature}_z"]),
    }


def fit_nhanes_logit(df: pd.DataFrame, feature: str, outcome: str) -> dict[str, float]:
    sub = df[[feature, outcome, "age_years", "female"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    sub = sub[sub[outcome].isin([0, 1])].copy()
    sub[f"{feature}_z"] = core.zscore_series(sub[feature])
    X = sm.add_constant(sub[[f"{feature}_z", "age_years", "female"]], has_constant="add")
    model = sm.Logit(sub[outcome], X).fit(disp=False)
    return {
        "n": int(len(sub)),
        "beta_feature_z": float(model.params[f"{feature}_z"]),
        "p_value": float(model.pvalues[f"{feature}_z"]),
        "z_value": float(model.tvalues[f"{feature}_z"]),
        "or_per_sd": float(np.exp(model.params[f"{feature}_z"])),
    }


def main() -> None:
    obf = pd.read_csv(OBF_METRICS)
    nhanes = pd.read_csv(NHANES_SUBJECTS)
    nhanes_assoc = pd.read_csv(NHANES_ASSOC)
    nhanes_loadings = pd.read_csv(NHANES_LOADINGS)

    axes = []
    weight_frames = []
    for pos_group, axis_name in [
        ("depression", "obf_depression_vs_control_axis"),
        ("adhd", "obf_adhd_vs_control_axis"),
    ]:
        scores, weights = core.fit_supervised_axis(obf, FEATURES, pos_group, "control", axis_name)
        axes.append(scores)
        weight_frames.append(weights)
    axis_scores = obf[["cohort", "subject"]].copy()
    for scores in axes:
        axis_scores = axis_scores.merge(scores, on=["cohort", "subject"], how="left")
    weights_df = pd.concat(weight_frames, ignore_index=True)

    axis_scores.to_csv(OUT / "obf_dep_adhd_axis_subject_scores.csv", index=False)
    weights_df.to_csv(OUT / "obf_dep_adhd_axis_weights.csv", index=False)

    # OBF contrast statistics by feature.
    contrast_rows = []
    for group, axis_name in [("depression", "obf_depression_vs_control_axis"), ("adhd", "obf_adhd_vs_control_axis")]:
        case = obf[obf["cohort"] == group]
        ctrl = obf[obf["cohort"] == "control"]
        for feature in FEATURES + ["transition_rate", "relative_amplitude", "daytime_mean"]:
            a = case[feature]
            b = ctrl[feature]
            t_stat, p_value = ttest_ind(a.dropna(), b.dropna(), equal_var=False)
            contrast_rows.append(
                {
                    "contrast": f"{group}_vs_control",
                    "feature": feature,
                    "case_mean": float(a.mean()),
                    "control_mean": float(b.mean()),
                    "mean_diff_case_minus_control": float(a.mean() - b.mean()),
                    "cohens_d": cohens_d(a, b),
                    "t_stat": float(t_stat),
                    "p_value": float(p_value),
                }
            )
        # Axis-level group summary.
        a = axis_scores.loc[axis_scores["cohort"] == group, axis_name]
        b = axis_scores.loc[axis_scores["cohort"] == "control", axis_name]
        t_stat, p_value = ttest_ind(a.dropna(), b.dropna(), equal_var=False)
        contrast_rows.append(
            {
                "contrast": f"{group}_vs_control",
                "feature": axis_name,
                "case_mean": float(a.mean()),
                "control_mean": float(b.mean()),
                "mean_diff_case_minus_control": float(a.mean() - b.mean()),
                "cohens_d": cohens_d(a, b),
                "t_stat": float(t_stat),
                "p_value": float(p_value),
            }
        )
    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df["q_value_bh"] = np.nan
    for contrast, idx in contrast_df.groupby("contrast").groups.items():
        contrast_df.loc[idx, "q_value_bh"] = core.bh_fdr(contrast_df.loc[idx, "p_value"].tolist())
    contrast_df.to_csv(OUT / "obf_dep_adhd_feature_contrasts.csv", index=False)

    # Project axes into MRI cohorts using previously computed feature table.
    mri_feat = pd.read_csv(MRI_FEATURES)
    for axis_name in ["obf_depression_vs_control_axis", "obf_adhd_vs_control_axis"]:
        w = weights_df[weights_df["axis"] == axis_name].set_index("feature")["weight"]
        intercept = float(weights_df.loc[weights_df["axis"] == axis_name, "intercept"].iloc[0])
        mri_feat[axis_name] = core.project_linear_axis(mri_feat, FEATURES, w, intercept, axis_name)
    mri_feat.to_csv(OUT / "obf_dep_adhd_axes_projected_features_npj_ds.csv", index=False)

    global_brain = pd.read_csv(GLOBAL_BRAIN)
    hyp = pd.read_csv(HYPOTHESIS_SCORES)
    brain_merge = global_brain.merge(
        mri_feat[["dataset", "subject"] + FEATURES + ["obf_depression_vs_control_axis", "obf_adhd_vs_control_axis"]],
        on=["dataset", "subject"],
        how="left",
    ).merge(
        hyp[["dataset", "subject", "activation_score", "relative_amplitude", "nh_pc1", "nh_pc2"]],
        on=["dataset", "subject"],
        how="left",
    )
    brain_merge.to_csv(OUT / "obf_dep_adhd_axes_projected_npj_ds_brain_merged.csv", index=False)

    global_rows = []
    joint_rows = []
    score_list = ["obf_depression_vs_control_axis", "obf_adhd_vs_control_axis"]
    for score in score_list:
        for mode in ["npj", "ds006131", "pooled"]:
            sub = brain_merge if mode == "pooled" else brain_merge[brain_merge["dataset"] == mode]
            for metric in GLOBAL_METRICS:
                row = {"score": score, "dataset_mode": mode, "brain_metric": metric}
                row.update(core.fit_global_model(sub, metric, score, pooled=(mode == "pooled")))
                global_rows.append(row)
        for metric in GLOBAL_METRICS:
            row = {"score": score, "brain_metric": metric}
            row.update(core.fit_joint_global_model(brain_merge, metric, score))
            joint_rows.append(row)
    global_res = pd.DataFrame(global_rows)
    global_res["q_value_bh"] = np.nan
    for (score, mode), idx in global_res.groupby(["score", "dataset_mode"]).groups.items():
        global_res.loc[idx, "q_value_bh"] = core.bh_fdr(global_res.loc[idx, "p_score"].tolist())
    global_res.to_csv(OUT / "obf_dep_adhd_axes_global_brain_results.csv", index=False)

    joint_res = pd.DataFrame(joint_rows)
    joint_res["q_value_bh"] = np.nan
    for score, idx in joint_res.groupby("score").groups.items():
        joint_res.loc[idx, "q_value_bh"] = core.bh_fdr(joint_res.loc[idx, "p_score"].tolist())
    joint_res.to_csv(OUT / "obf_dep_adhd_axes_joint_global_models.csv", index=False)

    roi_brain = pd.read_csv(ROI_BRAIN)
    roi_merge = roi_brain.drop(columns=[c for c in FEATURES if c in roi_brain.columns], errors="ignore").merge(
        mri_feat[["dataset", "subject"] + FEATURES + score_list],
        on=["dataset", "subject"],
        how="left",
    ).merge(
        hyp[["dataset", "subject", "activation_score", "relative_amplitude", "nh_pc1", "nh_pc2"]],
        on=["dataset", "subject"],
        how="left",
    )
    roi_merge.to_csv(OUT / "obf_dep_adhd_axes_roi_grayvol_merged.csv", index=False)

    roi_blocks = []
    roi_joint_blocks = []
    for score in score_list:
        for mode in ["npj", "ds006131", "pooled"]:
            roi_blocks.append(core.fit_roi_grayvol_models(roi_merge, score, mode))
        roi_joint_blocks.append(core.fit_roi_grayvol_joint_models(roi_merge, score))
    roi_res = pd.concat(roi_blocks, ignore_index=True)
    roi_res.to_csv(OUT / "obf_dep_adhd_axes_roi_grayvol_results.csv", index=False)
    roi_res[roi_res["q_value_bh"] < 0.05].to_csv(OUT / "obf_dep_adhd_axes_roi_grayvol_fdr_sig.csv", index=False)

    roi_joint = pd.concat(roi_joint_blocks, ignore_index=True)
    roi_joint.to_csv(OUT / "obf_dep_adhd_axes_roi_grayvol_joint_pooled_results.csv", index=False)
    roi_joint[roi_joint["q_value_bh"] < 0.05].to_csv(OUT / "obf_dep_adhd_axes_roi_grayvol_joint_pooled_fdr_sig.csv", index=False)

    # NHANES directionality.
    nhanes_rows = []
    nhanes_exact_features = {
        "nighttime_mean": "nighttime_mean",
        "day_night_ratio": "day_night_ratio",
        "active_hour_value": "active_hour_value",
        "relative_amplitude": "relative_amplitude",
        "daytime_mean": "daytime_mean",
    }
    # Proxy: NHANES cv_daily_activity as closest available daily-total variability metric.
    if "cv_daily_activity" in nhanes.columns:
        nhanes_exact_features["daily_total_cv"] = "cv_daily_activity"

    for obf_feature, nh_feature in nhanes_exact_features.items():
        dep = contrast_df[(contrast_df["contrast"] == "depression_vs_control") & (contrast_df["feature"] == obf_feature)].iloc[0]
        adhd = contrast_df[(contrast_df["contrast"] == "adhd_vs_control") & (contrast_df["feature"] == obf_feature)].iloc[0]
        dep_lin = fit_nhanes_linear(nhanes, nh_feature, "phq9_total")
        dep_bin = fit_nhanes_logit(nhanes, nh_feature, "depression_positive")
        loading_row = nhanes_loadings.loc[nhanes_loadings["feature"] == obf_feature]
        pc1_loading = float(loading_row["pc1_loading"].iloc[0]) if not loading_row.empty else np.nan
        pc2_loading = float(loading_row["pc2_loading"].iloc[0]) if not loading_row.empty else np.nan
        nhanes_rows.append(
            {
                "feature": obf_feature,
                "nhanes_feature": nh_feature,
                "depression_vs_control_diff": float(dep["mean_diff_case_minus_control"]),
                "adhd_vs_control_diff": float(adhd["mean_diff_case_minus_control"]),
                "same_direction_both_obf": np.sign(dep["mean_diff_case_minus_control"]) == np.sign(adhd["mean_diff_case_minus_control"]),
                "nhanes_phq9_beta_z": dep_lin["beta_feature_z"],
                "nhanes_phq9_p": dep_lin["p_value"],
                "nhanes_dep_or_per_sd": dep_bin["or_per_sd"],
                "nhanes_dep_beta_z": dep_bin["beta_feature_z"],
                "nhanes_dep_p": dep_bin["p_value"],
                "matches_depression_nhanes_direction_for_dep": np.sign(dep["mean_diff_case_minus_control"]) == np.sign(dep_bin["beta_feature_z"]),
                "matches_depression_nhanes_direction_for_adhd": np.sign(adhd["mean_diff_case_minus_control"]) == np.sign(dep_bin["beta_feature_z"]),
                "pc1_loading": pc1_loading,
                "pc2_loading": pc2_loading,
            }
        )
    nhanes_dir = pd.DataFrame(nhanes_rows)
    nhanes_dir.to_csv(OUT / "obf_dep_adhd_nhanes_directionality.csv", index=False)

    # Pull exact existing NHANES association rows for quick reference.
    assoc_rows = nhanes_assoc[
        nhanes_assoc["metric"].isin(list(nhanes_exact_features.values()))
        & nhanes_assoc["variable"].isin(["phq9_total", "depression_positive"])
    ].copy()
    assoc_rows.to_csv(OUT / "obf_dep_adhd_nhanes_association_subset.csv", index=False)

    lines = []
    lines.append("OBF depression-vs-control and ADHD-vs-control axis transfer")
    lines.append("")
    lines.append("Supervised transferable features:")
    lines.append("  " + ", ".join(FEATURES))
    lines.append("")
    lines.append("OBF contrast-level feature directions:")
    for contrast in ["depression_vs_control", "adhd_vs_control"]:
        lines.append(f"  {contrast}:")
        top = contrast_df[contrast_df["contrast"] == contrast].sort_values("p_value").head(12)
        for _, r in top.iterrows():
            lines.append(
                f"    {r['feature']}: diff={r['mean_diff_case_minus_control']:+.3f}, d={r['cohens_d']:+.3f}, p={r['p_value']:.4g}, q={r['q_value_bh']:.4g}"
            )
    lines.append("")
    lines.append("Top pooled global brain results:")
    top_global = global_res[global_res["dataset_mode"] == "pooled"].sort_values("p_score").head(16)
    for _, r in top_global.iterrows():
        lines.append(
            f"  {r['score']} -> {r['brain_metric']}: beta={r['beta_score']:+.3f}, p={r['p_score']:.4g}, q={r['q_value_bh']:.4g}, n={int(r['n'])}"
        )
    lines.append("")
    lines.append("Top pooled joint global models (+RA + activation_score):")
    for _, r in joint_res.sort_values("p_score").head(16).iterrows():
        lines.append(
            f"  {r['score']} -> {r['brain_metric']}: beta_score={r['beta_score']:+.3f}, p_score={r['p_score']:.4g}, beta_ra={r['beta_ra']:+.3f}, p_ra={r['p_ra']:.4g}, beta_activation={r['beta_activation']:+.3f}, p_activation={r['p_activation']:.4g}, q={r['q_value_bh']:.4g}"
        )
    lines.append("")
    lines.append("Top pooled ROI GrayVol results:")
    for _, r in roi_res[roi_res["dataset_mode"] == "pooled"].sort_values("p_score").head(20).iterrows():
        lines.append(
            f"  {r['score']} -> {r['roi']}: beta={r['beta_score']:+.3f}, p={r['p_score']:.4g}, q={r['q_value_bh']:.4g}"
        )
    lines.append("")
    lines.append("Top pooled ROI GrayVol joint models (+RA + activation_score):")
    for _, r in roi_joint.sort_values("p_score").head(20).iterrows():
        lines.append(
            f"  {r['score']} -> {r['roi']}: beta_score={r['beta_score']:+.3f}, p_score={r['p_score']:.4g}, beta_ra={r['beta_ra']:+.3f}, p_ra={r['p_ra']:.4g}, beta_activation={r['beta_activation']:+.3f}, p_activation={r['p_activation']:.4g}, q={r['q_value_bh']:.4g}"
        )
    lines.append("")
    lines.append("NHANES directionality check:")
    for _, r in nhanes_dir.iterrows():
        lines.append(
            f"  {r['feature']} (NHANES {r['nhanes_feature']}): dep_diff={r['depression_vs_control_diff']:+.3f}, adhd_diff={r['adhd_vs_control_diff']:+.3f}, same_direction={bool(r['same_direction_both_obf'])}, phq9_beta={r['nhanes_phq9_beta_z']:+.3f} (p={r['nhanes_phq9_p']:.4g}), dep_OR/SD={r['nhanes_dep_or_per_sd']:.3f} (beta={r['nhanes_dep_beta_z']:+.3f}, p={r['nhanes_dep_p']:.4g}), match_dep={bool(r['matches_depression_nhanes_direction_for_dep'])}, match_adhd={bool(r['matches_depression_nhanes_direction_for_adhd'])}, pc1_loading={r['pc1_loading']:+.3f}, pc2_loading={r['pc2_loading']:+.3f}"
        )
    (OUT / "obf_dep_adhd_axes_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
