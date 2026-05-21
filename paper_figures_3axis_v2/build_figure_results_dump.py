from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(r"C:\shared\acc")
OUTDIR = ROOT / "paper_figures_3axis_v2"
SCRIPT_PATH = OUTDIR / "generate_three_axis_figures_v2.py"
OUTFILE = OUTDIR / "FIGURE_RESULTS_FULL_DUMP_2026-05-05.txt"


def load_fig_module():
    spec = importlib.util.spec_from_file_location("figmod_v2", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fmt_num(x, digits=6):
    if pd.isna(x):
        return "NA"
    x = float(x)
    if abs(x) >= 1000:
        return f"{x:.3f}"
    if abs(x) >= 1:
        return f"{x:.{digits}f}"
    return f"{x:.{digits}g}"


def fmt_df(df: pd.DataFrame, digits: int = 6) -> str:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(lambda x: fmt_num(x, digits))
    return out.to_string(index=False)


def section(lines: list[str], title: str) -> None:
    lines.append("")
    lines.append("=" * 88)
    lines.append(title)
    lines.append("=" * 88)


def subsection(lines: list[str], title: str) -> None:
    lines.append("")
    lines.append("-" * 72)
    lines.append(title)
    lines.append("-" * 72)


def summarize_curve(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return (
        df.groupby("time_bin_hours")[value_col]
        .agg(
            mean="mean",
            median="median",
            q25=lambda s: np.nanpercentile(s, 25),
            q75=lambda s: np.nanpercentile(s, 75),
        )
        .reset_index()
    )


def bin_cols_to_long(profile_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in profile_df.iterrows():
        group = row["cohort"]
        n = row["n"]
        for i in range(96):
            rows.append(
                {
                    "cohort": group,
                    "n": n,
                    "time_bin_hours": i / 4.0,
                    "mean_raw_activity": row[f"bin_{i:02d}"],
                    "sem_raw_activity": row[f"bin_{i:02d}_sem"],
                }
            )
    return pd.DataFrame(rows)


def make_roi_scatter_block(df: pd.DataFrame, roi_results: pd.DataFrame, x_col: str, q_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    top = roi_results.sort_values(q_col).head(4).copy()
    keep = ["dataset", "subject", x_col]
    work = df.copy()
    if "subject" not in work.columns:
        work = work.reset_index(drop=True)
    for roi in top["roi"]:
        keep.append(roi)
    block = work[keep].copy()
    for roi in top["roi"]:
        block[f"{roi}__z_within_dataset"] = block.groupby("dataset")[roi].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    return top, block


def main():
    mod = load_fig_module()
    curves = mod.compute_subject_24h_profiles()
    tables = mod.collect_tables()

    lines: list[str] = []
    lines.append("FULL RESULTS DUMP FOR CURRENT 3-FIGURE PACKAGE")
    lines.append(f"Build date: 2026-05-05")
    lines.append(f"Figure folder: {OUTDIR}")
    lines.append(f"Figure script source: {SCRIPT_PATH}")
    lines.append("This dump is tied to the current figure layout in paper_figures_3axis_v2.")
    lines.append("Heavy data such as all single-subject raw curves are omitted, but all grand-average profile values and all displayed statistical tests are included.")

    section(lines, "DATA SOURCES USED BY CURRENT FIGURES")
    lines.extend([
        str(ROOT / "cross_dataset_results" / "combined_zscore_ra_curv_subject_table.csv"),
        str(ROOT / "cross_dataset_results" / "combined_zscore_ra_curv_summary.csv"),
        str(ROOT / "cross_dataset_results" / "pooled_ra_vs_roi_meancurv_68_results.csv"),
        str(ROOT / "cross_dataset_results" / "pooled_ra_vs_roi_meancurv_68_fdr_sig.csv"),
        str(ROOT / "cross_dataset_results" / "pooled_ra_vs_roi_meancurv_68_merged.csv"),
        str(ROOT / "cross_dataset_results" / "hypothesis_scores_vs_global_brain.csv"),
        str(ROOT / "cross_dataset_results" / "refined_hypothesis_roi_followup_results.csv"),
        str(ROOT / "cross_dataset_results" / "hypothesis_projected_scores_npj_ds.csv"),
        str(ROOT / "cross_dataset_results" / "hypothesis_projected_scores_npj_ds_brain_merged.csv"),
        str(ROOT / "cross_dataset_results" / "obf_clinical_axis_projected_npj_ds_brain_merged.csv"),
        str(ROOT / "cross_dataset_results" / "obf_clinical_axis_joint_global_models.csv"),
        str(ROOT / "cross_dataset_results" / "obf_clinical_axis_roi_grayvol_joint_pooled_results.csv"),
        str(ROOT / "cross_dataset_results" / "obf_clinical_axis_roi_grayvol_joint_pooled_fdr_sig.csv"),
        str(ROOT / "cross_dataset_results" / "hypothesis_nhanes_pca_loadings.csv"),
        str(ROOT / "cross_dataset_results" / "rest_axis_nhanes_external_associations.csv"),
        str(ROOT / "cross_dataset_results" / "hypothesis_nhanes_pc_health_associations.csv"),
        str(ROOT / "cross_dataset_results" / "shared10_obf_group_means.csv"),
        str(ROOT / "cross_dataset_results" / "shared10_nhanes_cluster_centroids.csv"),
        str(ROOT / "cross_dataset_results" / "shared10_obf_nhanes_feature_crosswalk.csv"),
        str(ROOT / "obf_metric_analysis" / "metric_test_results.csv"),
        str(ROOT / "cross_dataset_results" / "obf_clinical_axis_subject_scores.csv"),
        str(ROOT / "cross_dataset_results" / "obf_clinical_axis_obf_group_separation.csv"),
        str(ROOT / "cross_dataset_results" / "nhanes_obf_obf_cohort_by_phenotype_counts.csv"),
        str(ROOT / "cross_dataset_results" / "nhanes_obf_obf_cohort_by_phenotype_stats.csv"),
        str(ROOT / "cross_dataset_results" / "falsification_ra_curv_models.csv"),
        str(ROOT / "cross_dataset_results" / "falsification_leave_one_out_ra_curv.csv"),
        str(ROOT / "cross_dataset_results" / "falsification_ra_specificity_global_metrics.csv"),
        str(ROOT / "cross_dataset_results" / "falsification_obf_rest_axis_vs_ra_group_separation.csv"),
        str(ROOT / "cross_dataset_results" / "obf_dep_adhd_axes_joint_global_models.csv"),
        str(ROOT / "cross_dataset_results" / "obf_group_15min_profiles.csv"),
        str(ROOT / "npj_dataset" / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv"),
        str(ROOT / "cross_dataset_results" / "obf_subject_15min_profiles.csv"),
    ])

    section(lines, "FIGURE 1")

    subsection(lines, "Figure 1A | MRI raw 24-h profiles | summary values actually plotted")
    lines.append("Panel shows within-subject z activity curves, not raw units.")
    npj_sum = summarize_curve(curves["npj"], "activity_value_z_within_subject")
    ds_sum = summarize_curve(curves["ds006131"], "activity_value_z_within_subject")
    lines.append("NPJ summary curve (time_bin_hours, mean, median, q25, q75):")
    lines.append(fmt_df(npj_sum, digits=5))
    lines.append("")
    lines.append("ds006131 summary curve (time_bin_hours, mean, median, q25, q75):")
    lines.append(fmt_df(ds_sum, digits=5))

    subsection(lines, "Figure 1B | OBF cohort grand-average raw 24-h curves")
    obf_profiles = pd.read_csv(ROOT / "cross_dataset_results" / "obf_group_15min_profiles.csv")
    obf_profiles_long = bin_cols_to_long(obf_profiles)
    lines.append("All grand-average raw values and SEM values used as the source table for the cohort profile panel:")
    lines.append(fmt_df(obf_profiles_long, digits=5))

    subsection(lines, "Figure 1C | NHANES loading bars")
    loadings = tables["nhanes_loadings"].copy()
    pc1_feats = ["m10_mean", "active_hour_value", "daytime_mean", "active_quiet_amplitude"]
    pc2_feats = ["relative_amplitude", "quietest_hour_value", "l5_mean", "hourly_entropy", "nighttime_mean"]
    lines.append("PC1 features shown:")
    lines.append(fmt_df(loadings[loadings["feature"].isin(pc1_feats)][["feature", "pc1_loading"]], digits=6))
    lines.append("")
    lines.append("PC2 features shown:")
    lines.append(fmt_df(loadings[loadings["feature"].isin(pc2_feats)][["feature", "pc2_loading"]], digits=6))

    subsection(lines, "Figure 1D | NHANES correlates heatmap")
    rest_assoc = tables["nhanes_rest_assoc"].copy()
    pc_assoc = tables["nhanes_pc_health"].copy()
    row_order = ["BMXWAIST", "BMXBMI", "obesity", "sleep_hours", "diabetes_yes", "phq9_total", "depression_positive"]
    lines.append("Rest-disorganization / PC2 associations:")
    lines.append(fmt_df(rest_assoc[rest_assoc["variable"].isin(row_order)][["variable", "type", "n", "beta_score_z", "or_per_sd", "p_score", "q_value_bh"]], digits=6))
    lines.append("")
    lines.append("Daytime activation / PC1 associations:")
    lines.append(fmt_df(pc_assoc[(pc_assoc["score"] == "nh_pc1") & (pc_assoc["variable"].isin(row_order))][["score", "variable", "type", "n", "beta_score_z", "effect", "p_score", "q_value_bh"]], digits=6))

    subsection(lines, "Figure 1E | OBF feature ranking barplot")
    effect_df = mod.get_obf_effect_table(tables["metric_test_results"])
    lines.append(fmt_df(effect_df[["metric", "eta_squared", "p_value", "q_value_bh", "family", "lowest_group", "highest_group", "lowest_mean", "highest_mean"]], digits=6))

    subsection(lines, "Figure 1F-left | OBF clinical temporal-structure axis by cohort")
    axis_sep = tables["obf_axis_sep"].query("axis == 'obf_clinical_vs_control_axis'").copy()
    lines.append("Displayed omnibus test:")
    lines.append(fmt_df(axis_sep[["axis", "f_stat", "p_value", "eta_squared", "control_mean", "adhd_mean", "clinical_mean", "depression_mean", "schizophrenia_mean", "q_value_bh"]], digits=6))
    axis_scores = tables["obf_axis_scores"].copy()
    cohort_axis_summary = axis_scores.groupby("cohort")["obf_clinical_vs_control_axis"].agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
    lines.append("")
    lines.append("Underlying subject-score summary by cohort:")
    lines.append(fmt_df(cohort_axis_summary, digits=6))

    subsection(lines, "Figure 1F-right | NHANES phenotype transfer to OBF")
    counts = tables["phenotype_counts"].copy()
    stats_row = tables["phenotype_stats"].copy()
    props = counts.set_index("cohort")
    props = props.div(props.sum(axis=1), axis=0).reset_index()
    lines.append("Counts:")
    lines.append(fmt_df(counts, digits=6))
    lines.append("")
    lines.append("Row proportions:")
    lines.append(fmt_df(props, digits=6))
    lines.append("")
    lines.append("Displayed contingency statistics:")
    lines.append(fmt_df(stats_row, digits=6))

    section(lines, "FIGURE 2")

    subsection(lines, "Figure 2A | RA to global MeanCurv scatter")
    ra_sub = tables["ra_subjects"].copy()
    ra_summary = tables["ra_summary"].iloc[0]
    act_row = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    clin_row = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis' and brain_metric == 'global_GrayVol'").iloc[0]
    diag_q = mod.bh_adjust([float(ra_summary["reg_p_ra"]), float(act_row["p_score"]), float(clin_row["p_score"])])
    lines.append("Subject-level points used in the plot:")
    lines.append(fmt_df(ra_sub[["dataset", "subject", "ra_z_within_dataset", "curv_z_within_dataset", "age_z_within_dataset", "male"]], digits=6))
    lines.append("")
    lines.append("Displayed statistics:")
    lines.append(fmt_df(pd.DataFrame([{
        "n": ra_summary["n"],
        "r": ra_summary["pearson_r"],
        "beta": ra_summary["reg_beta_ra_z"],
        "p": ra_summary["reg_p_ra"],
        "q_bh_across_2A_2B_2C": diag_q[0],
        "r2": ra_summary["reg_r2"],
        "beta_age": ra_summary["reg_beta_age_z"],
        "p_age": ra_summary["reg_p_age"],
        "beta_male": ra_summary["reg_beta_male"],
        "p_male": ra_summary["reg_p_male"],
        "beta_dataset_ds006131": ra_summary["reg_beta_dataset_ds006131"],
        "p_dataset_ds006131": ra_summary["reg_p_dataset_ds006131"],
    }]), digits=6))

    subsection(lines, "Figure 2B | Activation to global ThickAvg scatter")
    hyp = tables["hypothesis_projected"].copy()
    brain = tables["clinical_brain_merged"][["dataset", "subject", "global_ThickAvg"]].copy()
    act_df = hyp.merge(brain, on=["dataset", "subject"], how="inner")
    act_df["global_ThickAvg_z"] = act_df.groupby("dataset")["global_ThickAvg"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    r_act = float(act_df["activation_score"].corr(act_df["global_ThickAvg_z"]))
    lines.append("Subject-level points used in the plot:")
    lines.append(fmt_df(act_df[["dataset", "subject", "activation_score", "global_ThickAvg", "global_ThickAvg_z"]], digits=6))
    lines.append("")
    lines.append("Displayed pooled statistics:")
    lines.append(fmt_df(pd.DataFrame([{
        "dataset": act_row["dataset"],
        "score": act_row["score"],
        "brain_metric": act_row["brain_metric"],
        "n": act_row["n"],
        "r": r_act,
        "beta": act_row["beta_score_z"],
        "p": act_row["p_score"],
        "q_bh_across_2A_2B_2C": diag_q[1],
        "r2": act_row["r2"],
        "beta_age": act_row["beta_age_z"],
        "p_age": act_row["p_age"],
        "beta_male": act_row["beta_male"],
        "p_male": act_row["p_male"],
    }]), digits=6))

    subsection(lines, "Figure 2C | Clinical axis to global GrayVol scatter")
    clin = tables["clinical_brain_merged"].dropna(subset=["obf_clinical_vs_control_axis", "global_GrayVol"]).copy()
    clin["clinical_axis_z"] = clin.groupby("dataset")["obf_clinical_vs_control_axis"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    clin["global_GrayVol_z"] = clin.groupby("dataset")["global_GrayVol"].transform(lambda s: stats.zscore(s, nan_policy="omit"))
    r_clin = float(clin["clinical_axis_z"].corr(clin["global_GrayVol_z"]))
    lines.append("Subject-level points used in the plot:")
    lines.append(fmt_df(clin[["dataset", "subject", "obf_clinical_vs_control_axis", "clinical_axis_z", "global_GrayVol", "global_GrayVol_z"]], digits=6))
    lines.append("")
    lines.append("Displayed pooled statistics:")
    lines.append(fmt_df(pd.DataFrame([{
        "score": clin_row["score"],
        "brain_metric": clin_row["brain_metric"],
        "n": clin_row["n"],
        "r": r_clin,
        "beta": clin_row["beta_score"],
        "p": clin_row["p_score"],
        "q_bh_across_2A_2B_2C": diag_q[2],
        "r2": clin_row["r2"],
        "beta_ra_adjusted": clin_row["beta_ra"],
        "p_ra_adjusted": clin_row["p_ra"],
        "beta_activation_adjusted": clin_row["beta_activation"],
        "p_activation_adjusted": clin_row["p_activation"],
    }]), digits=6))

    subsection(lines, "Figure 2D | Rest organization surface | all ROI results")
    lines.append("Full ROI result table mapped onto the surface:")
    lines.append(fmt_df(tables["ra_roi_full"][["roi", "n", "beta_ra_z", "p_ra", "q_ra", "r2", "beta_age_z", "p_age", "beta_male", "p_male", "beta_dataset_ds006131", "p_dataset_ds006131"]], digits=6))
    lines.append("")
    lines.append("FDR-significant subset used for parcel boundary highlighting:")
    lines.append(fmt_df(tables["ra_roi_sig"][["roi", "beta_ra_z", "p_ra", "q_ra"]], digits=6))

    subsection(lines, "Figure 2E | Daytime activation surface | all ROI results")
    act_roi_full = tables["activation_roi_full"].copy()
    act_roi_sig = tables["activation_roi_sig"].copy()
    lines.append(fmt_df(act_roi_full[["score", "roi", "metric_family", "n", "beta_score_z", "p_score", "q_value_bh", "r2", "beta_age_z", "p_age", "beta_male", "p_male"]], digits=6))
    lines.append("")
    lines.append("FDR-significant subset used for parcel boundary highlighting:")
    lines.append(fmt_df(act_roi_sig[["score", "roi", "metric_family", "beta_score_z", "p_score", "q_value_bh"]], digits=6))

    subsection(lines, "Figure 2F | Clinical structure surface | all ROI results")
    clin_roi_full = tables["clinical_roi_full"].copy()
    clin_roi_sig = tables["clinical_roi_sig"].copy()
    lines.append(fmt_df(clin_roi_full[["score", "roi", "n", "beta_score", "p_score", "q_value_bh", "beta_ra", "p_ra", "beta_activation", "p_activation", "r2"]], digits=6))
    lines.append("")
    lines.append("FDR-significant subset used for parcel boundary highlighting:")
    lines.append(fmt_df(clin_roi_sig[["score", "roi", "beta_score", "p_score", "q_value_bh"]], digits=6))

    subsection(lines, "Figure 2G | Top 4 ROI scatters for RA to MeanCurv")
    top_ra, block_ra = make_roi_scatter_block(tables["ra_roi_merged"], tables["ra_roi_full"], "ra_z_within_dataset", "q_ra")
    lines.append("Displayed top-4 ROI result rows:")
    lines.append(fmt_df(top_ra[["roi", "beta_ra_z", "p_ra", "q_ra"]], digits=6))
    lines.append("")
    lines.append("Underlying subject-level scatter data block:")
    lines.append(fmt_df(block_ra, digits=6))

    subsection(lines, "Figure 2H | Top 4 ROI scatters for activation to ThickAvg")
    top_act, block_act = make_roi_scatter_block(tables["activation_roi_merged"], tables["activation_roi_full"], "activation_score_z", "q_value_bh")
    lines.append("Displayed top-4 ROI result rows:")
    lines.append(fmt_df(top_act[["roi", "beta_score_z", "p_score", "q_value_bh"]], digits=6))
    lines.append("")
    lines.append("Underlying subject-level scatter data block:")
    lines.append(fmt_df(block_act, digits=6))

    subsection(lines, "Figure 2I | Top 4 ROI scatters for clinical axis to GrayVol")
    top_clin, block_clin = make_roi_scatter_block(tables["clinical_roi_merged"], tables["clinical_roi_full"], "clinical_axis_z", "q_value_bh")
    lines.append("Displayed top-4 ROI result rows:")
    lines.append(fmt_df(top_clin[["roi", "beta_score", "p_score", "q_value_bh"]], digits=6))
    lines.append("")
    lines.append("Underlying subject-level scatter data block:")
    lines.append(fmt_df(block_clin, digits=6))

    section(lines, "FIGURE 3")

    subsection(lines, "Figure 3A | OBF group directions relative to control")
    obf_means = tables["shared10_obf_group_means"].set_index("cohort")
    feat_order = ["relative_amplitude", "lag24_autocorr", "nighttime_mean", "daytime_mean", "active_hour_value", "day_night_ratio"]
    row_order = ["adhd", "clinical", "depression", "schizophrenia"]
    diff = obf_means.loc[row_order, feat_order].subtract(obf_means.loc["control", feat_order], axis=1)
    diff_z = diff / diff.abs().max(axis=0).replace(0, 1.0)
    lines.append("Raw cohort means for the shared features:")
    lines.append(fmt_df(tables["shared10_obf_group_means"], digits=6))
    lines.append("")
    lines.append("Control-relative differences used for the heatmap:")
    lines.append(fmt_df(diff.reset_index().rename(columns={"index": "cohort"}), digits=6))
    lines.append("")
    lines.append("Column-scaled heatmap values actually plotted:")
    lines.append(fmt_df(diff_z.reset_index().rename(columns={"index": "cohort"}), digits=6))

    subsection(lines, "Figure 3B | NHANES phenotype directions")
    nh = tables["shared10_nhanes_centroids"].set_index("cluster_label")
    nh_rows = ["healthy_organized", "adverse_noisy_night", "compressed_low_output"]
    nh_mat = nh.loc[nh_rows, feat_order].copy()
    nh_z = (nh_mat - nh_mat.mean(axis=0)) / nh_mat.std(axis=0).replace(0, 1.0)
    lines.append("NHANES centroid rows used:")
    lines.append(fmt_df(nh.loc[nh_rows, feat_order + ["age_years", "BMXBMI", "BMXWAIST", "obesity", "diabetes_yes", "sleep_hours", "phq9_total", "depression_positive", "n"]].reset_index(), digits=6))
    lines.append("")
    lines.append("Feature-only centroid matrix:")
    lines.append(fmt_df(nh_mat.reset_index(), digits=6))
    lines.append("")
    lines.append("Column-standardized values used in the heatmap:")
    lines.append(fmt_df(nh_z.reset_index(), digits=6))

    subsection(lines, "Figure 3C | Clinical-to-NHANES crosswalk summary text")
    lines.append("Rows displayed in the summary panel:")
    lines.append("Clinical | Adverse noisy-night | Night up; RA/AC24 down")
    lines.append("ADHD | Noisy-night + activated | Night up; Day/ActiveHr up")
    lines.append("Depression | Lower activation | Day/ActiveHr down")
    lines.append("Schizophrenia | Compressed low-output | Day down; D/N up")
    lines.append("")
    lines.append("Crosswalk source table:")
    lines.append(fmt_df(tables["shared10_crosswalk"], digits=6))

    subsection(lines, "Figure 3D | RA robustness")
    fals = tables["ra_falsification"].copy()
    loo = tables["ra_loo"].copy()
    lines.append("Model table used in the robustness panel:")
    lines.append(fmt_df(fals, digits=6))
    lines.append("")
    lines.append("Leave-one-out table:")
    lines.append(fmt_df(loo, digits=6))
    lines.append("")
    lines.append("Leave-one-out summary:")
    lines.append(fmt_df(pd.DataFrame([{
        "beta_min": loo["beta"].min(),
        "beta_max": loo["beta"].max(),
        "beta_mean": loo["beta"].mean(),
        "p_min": loo["p"].min(),
        "p_max": loo["p"].max(),
    }]), digits=6))

    subsection(lines, "Figure 3E | Clinical separation is not RA")
    ra_null = pd.read_csv(ROOT / "cross_dataset_results" / "falsification_obf_rest_axis_vs_ra_group_separation.csv")
    broad_row = tables["obf_axis_sep"].query("axis == 'obf_clinical_vs_control_axis'").iloc[0]
    display_rows = pd.DataFrame([
        {"metric": "Broad clinical axis", "eta_squared": broad_row["eta_squared"], "p_value": broad_row["p_value"]},
        {"metric": "daily_total_cv", "eta_squared": tables["metric_test_results"].set_index("metric").loc["daily_total_cv", "eta_squared"], "p_value": tables["metric_test_results"].set_index("metric").loc["daily_total_cv", "p_value"]},
        {"metric": "daily_mean_cv", "eta_squared": tables["metric_test_results"].set_index("metric").loc["daily_mean_cv", "eta_squared"], "p_value": tables["metric_test_results"].set_index("metric").loc["daily_mean_cv", "p_value"]},
        {"metric": "active_value_consistency", "eta_squared": tables["metric_test_results"].set_index("metric").loc["active_value_consistency", "eta_squared"], "p_value": tables["metric_test_results"].set_index("metric").loc["active_value_consistency", "p_value"]},
        {"metric": "transition_rate", "eta_squared": tables["metric_test_results"].set_index("metric").loc["transition_rate", "eta_squared"], "p_value": tables["metric_test_results"].set_index("metric").loc["transition_rate", "p_value"]},
        {"metric": "relative_amplitude", "eta_squared": ra_null.set_index("metric").loc["relative_amplitude", "eta2"], "p_value": ra_null.set_index("metric").loc["relative_amplitude", "p"]},
        {"metric": "nh_pc2", "eta_squared": ra_null.set_index("metric").loc["nh_pc2", "eta2"], "p_value": ra_null.set_index("metric").loc["nh_pc2", "p"]},
    ])
    lines.append("Displayed rows:")
    lines.append(fmt_df(display_rows, digits=6))
    lines.append("")
    lines.append("Full OBF metric test table:")
    lines.append(fmt_df(tables["metric_test_results"], digits=6))
    lines.append("")
    lines.append("RA/null comparison table:")
    lines.append(fmt_df(ra_null, digits=6))

    subsection(lines, "Figure 3F | Broad vs split diagnoses")
    broad = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis'")
    split = tables["depadhd_joint_global"].copy()
    lines.append("Broad clinical axis rows:")
    lines.append(fmt_df(broad, digits=6))
    lines.append("")
    lines.append("Depression/ADHD split-axis rows:")
    lines.append(fmt_df(split, digits=6))

    subsection(lines, "Figure 3G | Outcome selectivity matrix")
    summary = tables["ra_summary"].iloc[0]
    act_thick = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_ThickAvg'").iloc[0]
    act_gray = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_GrayVol'").iloc[0]
    act_mean = tables["hypothesis_global"].query("dataset == 'pooled' and score == 'activation_score' and brain_metric == 'global_MeanCurv'").iloc[0]
    clin_all = tables["clinical_joint_global"].query("score == 'obf_clinical_vs_control_axis'")
    clin_gray = clin_all.loc[clin_all["brain_metric"] == "global_GrayVol"].iloc[0]
    clin_mean = clin_all.loc[clin_all["brain_metric"] == "global_MeanCurv"].iloc[0]
    clin_thick = clin_all.loc[clin_all["brain_metric"] == "global_ThickAvg"].iloc[0]
    ra_spec = tables["ra_specificity"].set_index("brain_metric")
    selectivity = pd.DataFrame([
        {"axis": "Rest / RA", "outcome": "MeanCurv", "beta": summary["reg_beta_ra_z"], "p": summary["reg_p_ra"], "roi_count": 9},
        {"axis": "Rest / RA", "outcome": "ThickAvg", "beta": ra_spec.loc["global_ThickAvg", "beta_ra"], "p": ra_spec.loc["global_ThickAvg", "p_ra"], "roi_count": 0},
        {"axis": "Rest / RA", "outcome": "GrayVol", "beta": ra_spec.loc["global_GrayVol", "beta_ra"], "p": ra_spec.loc["global_GrayVol", "p_ra"], "roi_count": 0},
        {"axis": "Activation", "outcome": "MeanCurv", "beta": act_mean["beta_score_z"], "p": act_mean["p_score"], "roi_count": 0},
        {"axis": "Activation", "outcome": "ThickAvg", "beta": act_thick["beta_score_z"], "p": act_thick["p_score"], "roi_count": 2},
        {"axis": "Activation", "outcome": "GrayVol", "beta": act_gray["beta_score_z"], "p": act_gray["p_score"], "roi_count": 0},
        {"axis": "Clinical", "outcome": "MeanCurv", "beta": clin_mean["beta_score"], "p": clin_mean["p_score"], "roi_count": 0},
        {"axis": "Clinical", "outcome": "ThickAvg", "beta": clin_thick["beta_score"], "p": clin_thick["p_score"], "roi_count": 0},
        {"axis": "Clinical", "outcome": "GrayVol", "beta": clin_gray["beta_score"], "p": clin_gray["p_score"], "roi_count": 3},
    ])
    lines.append("Exact matrix values:")
    lines.append(fmt_df(selectivity, digits=6))

    OUTDIR.mkdir(parents=True, exist_ok=True)
    OUTFILE.write_text("\n".join(lines), encoding="utf-8")
    print(str(OUTFILE))


if __name__ == "__main__":
    main()
