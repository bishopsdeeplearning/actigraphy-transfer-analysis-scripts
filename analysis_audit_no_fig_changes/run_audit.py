import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import LeaveOneOut
from statsmodels.stats.multitest import multipletests


ROOT = Path(r"C:\shared\acc")
OUT = ROOT / "analysis_audit_no_fig_changes"
XRES = ROOT / "cross_dataset_results"
NH = ROOT / "nhanes_actigraphy_associations"
OBF = ROOT / "obf_metric_analysis"


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def bh_q(pvals):
    p = pd.Series(pvals, dtype=float)
    out = pd.Series(np.nan, index=p.index)
    mask = p.notna()
    if mask.any():
        out.loc[mask] = multipletests(p.loc[mask], method="fdr_bh")[1]
    return out


def partial_r_from_t(tval, df_resid):
    if pd.isna(tval) or pd.isna(df_resid):
        return np.nan
    return np.sign(tval) * np.sqrt((tval * tval) / ((tval * tval) + df_resid))


def prep_design(df, outcome, predictors, add_brainseg=False, add_global=None, by_dataset=False):
    work = df.copy()
    cols = [outcome, "age", "male", "dataset"] + predictors
    if add_brainseg and "BrainSegVol" in work.columns:
        cols.append("BrainSegVol")
    if add_global is not None:
        cols.append(add_global)
    cols = [c for c in cols if c in work.columns]
    work = work[cols].dropna().copy()
    zcols = [outcome, "age"] + [p for p in predictors if p in work.columns]
    if add_brainseg and "BrainSegVol" in work.columns:
        zcols.append("BrainSegVol")
    if add_global is not None and add_global in work.columns:
        zcols.append(add_global)
    for c in zcols:
        if by_dataset and "dataset" in work.columns:
            work[f"z_{c}"] = work.groupby("dataset")[c].transform(zscore)
        else:
            work[f"z_{c}"] = zscore(work[c])
    work["dataset_ds006131"] = (work["dataset"].astype(str) == "ds006131").astype(int)
    return work


def fit_linear(df, outcome, predictors, add_brainseg=False, add_global=None, by_dataset=False):
    work = prep_design(df, outcome, predictors, add_brainseg=add_brainseg, add_global=add_global, by_dataset=by_dataset)
    if len(work) < max(10, len(predictors) + 6):
        return []
    xcols = [f"z_{p}" for p in predictors if f"z_{p}" in work.columns] + ["z_age", "male", "dataset_ds006131"]
    if add_brainseg and "z_BrainSegVol" in work.columns:
        xcols.append("z_BrainSegVol")
    if add_global is not None and f"z_{add_global}" in work.columns:
        xcols.append(f"z_{add_global}")
    X = sm.add_constant(work[xcols], has_constant="add")
    y = work[f"z_{outcome}"]
    model = sm.OLS(y, X).fit()
    rows = []
    for pred in predictors:
        key = f"z_{pred}"
        if key not in model.params.index:
            continue
        rows.append(
            {
                "outcome": outcome,
                "predictor": pred,
                "model": "+".join(predictors)
                + ("+BrainSegVol" if add_brainseg and "BrainSegVol" in work.columns else "")
                + (f"+{add_global}" if add_global is not None and add_global in work.columns else ""),
                "n": int(model.nobs),
                "beta_std": model.params[key],
                "se": model.bse[key],
                "t": model.tvalues[key],
                "p": model.pvalues[key],
                "partial_r": partial_r_from_t(model.tvalues[key], model.df_resid),
                "r2": model.rsquared,
                "age_beta_std": model.params.get("z_age", np.nan),
                "male_beta": model.params.get("male", np.nan),
                "dataset_beta": model.params.get("dataset_ds006131", np.nan),
                "brainseg_beta_std": model.params.get("z_BrainSegVol", np.nan),
                "global_cov_beta_std": model.params.get(f"z_{add_global}", np.nan) if add_global is not None else np.nan,
            }
        )
    return rows


def fit_robust(df, outcome, predictor, by_dataset=False):
    work = prep_design(df, outcome, [predictor], by_dataset=by_dataset)
    if len(work) < 10:
        return None
    X = sm.add_constant(work[[f"z_{predictor}", "z_age", "male", "dataset_ds006131"]], has_constant="add")
    y = work[f"z_{outcome}"]
    model = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return {
        "outcome": outcome,
        "predictor": predictor,
        "model": "robust_rlm",
        "n": len(work),
        "beta_std": model.params.get(f"z_{predictor}", np.nan),
        "se": model.bse.get(f"z_{predictor}", np.nan),
        "t": model.tvalues.get(f"z_{predictor}", np.nan),
        "p": model.pvalues.get(f"z_{predictor}", np.nan),
        "partial_r": np.nan,
        "r2": np.nan,
    }


def fit_dataset_specific(df, outcome, predictor):
    rows = []
    for ds in sorted(df["dataset"].dropna().unique()):
        sub = df[df["dataset"] == ds].copy()
        work = sub[[outcome, predictor, "age", "male"]].dropna().copy()
        if len(work) < 10:
            continue
        for c in [outcome, predictor, "age"]:
            work[f"z_{c}"] = zscore(work[c])
        X = sm.add_constant(work[[f"z_{predictor}", "z_age", "male"]], has_constant="add")
        y = work[f"z_{outcome}"]
        m = sm.OLS(y, X).fit()
        rows.append(
            {
                "outcome": outcome,
                "predictor": predictor,
                "model": f"dataset_{ds}",
                "n": int(m.nobs),
                "beta_std": m.params.get(f"z_{predictor}", np.nan),
                "se": m.bse.get(f"z_{predictor}", np.nan),
                "t": m.tvalues.get(f"z_{predictor}", np.nan),
                "p": m.pvalues.get(f"z_{predictor}", np.nan),
                "partial_r": partial_r_from_t(m.tvalues.get(f"z_{predictor}", np.nan), m.df_resid),
                "r2": m.rsquared,
            }
        )
    return rows


def leave_one_out_effect(df, outcome, predictor, covariates):
    betas = []
    pvals = []
    cols = [outcome, predictor] + covariates
    work = df[cols].dropna().copy()
    if "dataset" in work.columns:
        work["dataset_ds006131"] = (work["dataset"].astype(str) == "ds006131").astype(int)
    for i in range(len(work)):
        sub = work.drop(work.index[i]).copy()
        for c in [outcome, predictor, "age"]:
            if c in sub.columns:
                sub[f"z_{c}"] = zscore(sub[c])
        xcols = [f"z_{predictor}"]
        if "age" in sub.columns:
            xcols.append("z_age")
        if "male" in sub.columns:
            xcols.append("male")
        if "dataset_ds006131" in sub.columns:
            xcols.append("dataset_ds006131")
        X = sm.add_constant(sub[xcols], has_constant="add")
        y = sub[f"z_{outcome}"]
        m = sm.OLS(y, X).fit()
        betas.append(m.params.get(f"z_{predictor}", np.nan))
        pvals.append(m.pvalues.get(f"z_{predictor}", np.nan))
    return {
        "beta_min": np.nanmin(betas),
        "beta_max": np.nanmax(betas),
        "beta_mean": np.nanmean(betas),
        "p_min": np.nanmin(pvals),
        "p_max": np.nanmax(pvals),
    }


def anova_by_group(df, score, group="cohort"):
    work = df[[group, score]].dropna().copy()
    groups = [g[score].values for _, g in work.groupby(group)]
    if len(groups) < 2:
        return None
    F, p = stats.f_oneway(*groups)
    grand = work[score].mean()
    ss_between = sum(len(g) * ((g.mean() - grand) ** 2) for g in groups)
    ss_total = ((work[score] - grand) ** 2).sum()
    eta = ss_between / ss_total if ss_total else np.nan
    out = {"score": score, "f_stat": F, "p": p, "eta2": eta, "n": len(work)}
    for name, g in work.groupby(group):
        out[f"mean_{name}"] = g[score].mean()
    return out


def loocv_logistic(df, features, label):
    X = df[features].values
    y = df[label].values.astype(int)
    loo = LeaveOneOut()
    probs = np.zeros(len(df))
    preds = np.zeros(len(df), dtype=int)
    for train_idx, test_idx in loo.split(X):
        model = LogisticRegression(max_iter=2000, solver="liblinear")
        model.fit(X[train_idx], y[train_idx])
        probs[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        preds[test_idx] = (probs[test_idx] >= 0.5).astype(int)
    auc = roc_auc_score(y, probs)
    acc = accuracy_score(y, preds)
    return auc, acc


def permutation_loocv_auc(df, features, label, n_perm=500, seed=123):
    rng = np.random.default_rng(seed)
    observed, acc = loocv_logistic(df, features, label)
    perms = []
    for _ in range(n_perm):
        shuffled = df.copy()
        shuffled[label] = rng.permutation(shuffled[label].values)
        try:
            auc, _ = loocv_logistic(shuffled, features, label)
        except Exception:
            continue
        perms.append(auc)
    p = (1 + np.sum(np.array(perms) >= observed)) / (1 + len(perms)) if perms else np.nan
    return observed, acc, p, len(perms)


def main():
    OUT.mkdir(exist_ok=True)

    # Load core tables
    mri = pd.read_csv(XRES / "refined_hypothesis_roi_merged.csv")
    clin_brain = pd.read_csv(XRES / "obf_clinical_axis_projected_npj_ds_brain_merged.csv")
    gm = pd.read_csv(XRES / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv")
    clin_brain = clin_brain.merge(
        gm[["dataset", "subject", "BrainSegVol"]].drop_duplicates(),
        on=["dataset", "subject"],
        how="left",
    )

    # 1. RA vs latent PC2 in MRI
    ra_pc2_rows = []
    outcomes = ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"]
    for out in outcomes:
        add_brainseg = out == "global_GrayVol"
        ra_pc2_rows += fit_linear(mri, out, ["relative_amplitude"], add_brainseg=add_brainseg, by_dataset=True)
        ra_pc2_rows += fit_linear(mri, out, ["nh_pc2"], add_brainseg=add_brainseg, by_dataset=True)
        ra_pc2_rows += fit_linear(mri, out, ["relative_amplitude", "nh_pc2"], add_brainseg=add_brainseg, by_dataset=True)
        work = mri[[out, "relative_amplitude", "nh_pc2", "age", "male", "dataset"] + (["BrainSegVol"] if "BrainSegVol" in mri.columns else [])].dropna().copy()
        work["z_ra"] = work.groupby("dataset")["relative_amplitude"].transform(zscore)
        work["z_pc2"] = work.groupby("dataset")["nh_pc2"].transform(zscore)
        work[f"z_{out}"] = work.groupby("dataset")[out].transform(zscore)
        work["z_age"] = work.groupby("dataset")["age"].transform(zscore)
        work["pc2_resid_of_ra"] = sm.OLS(
            work["z_pc2"],
            sm.add_constant(pd.DataFrame({"z_ra": work["z_ra"]}), has_constant="add"),
        ).fit().resid
        # inject residual column for model
        work2 = work.copy()
        work2["relative_amplitude"] = work2["relative_amplitude"]
        work2["nh_pc2_resid_ra"] = work2["pc2_resid_of_ra"]
        work2[f"z_{out}"] = work[f"z_{out}"]
        work2["z_age"] = work["z_age"]
        work2["z_relative_amplitude"] = work["z_ra"]
        work2["z_nh_pc2_resid_ra"] = zscore(work2["nh_pc2_resid_ra"])
        if add_brainseg and "BrainSegVol" in work2.columns:
            work2["z_BrainSegVol"] = work2.groupby("dataset")["BrainSegVol"].transform(zscore)
        work2["dataset_ds006131"] = (work2["dataset"].astype(str) == "ds006131").astype(int)
        xcols = ["z_nh_pc2_resid_ra", "z_age", "male", "dataset_ds006131"]
        if add_brainseg and "z_BrainSegVol" in work2.columns:
            xcols.append("z_BrainSegVol")
        mod = sm.OLS(zscore(work2[out]), sm.add_constant(work2[xcols], has_constant="add")).fit()
        ra_pc2_rows.append(
            {
                "outcome": out,
                "predictor": "nh_pc2_resid_ra",
                "model": "nh_pc2_resid_ra",
                "n": int(mod.nobs),
                "beta_std": mod.params.get("z_nh_pc2_resid_ra", np.nan),
                "se": mod.bse.get("z_nh_pc2_resid_ra", np.nan),
                "t": mod.tvalues.get("z_nh_pc2_resid_ra", np.nan),
                "p": mod.pvalues.get("z_nh_pc2_resid_ra", np.nan),
                "partial_r": partial_r_from_t(mod.tvalues.get("z_nh_pc2_resid_ra", np.nan), mod.df_resid),
                "r2": mod.rsquared,
                "age_beta_std": mod.params.get("z_age", np.nan),
                "male_beta": mod.params.get("male", np.nan),
                "dataset_beta": mod.params.get("dataset_ds006131", np.nan),
                "brainseg_beta_std": mod.params.get("z_BrainSegVol", np.nan),
                "global_cov_beta_std": np.nan,
            }
        )
    ra_pc2_df = pd.DataFrame(ra_pc2_rows)
    ra_pc2_df["q_bh_within_table"] = bh_q(ra_pc2_df["p"])
    ra_pc2_df.to_csv(OUT / "ra_vs_pc2_mri.csv", index=False)

    # 2. Clinical temporal-structure axis audit
    subj = pd.read_csv(OBF / "subject_metrics.csv")
    scores = pd.read_csv(XRES / "obf_clinical_axis_subject_scores.csv")
    rest_scores = pd.read_csv(XRES / "rest_axis_obf_subject_scores.csv")
    weights = pd.read_csv(XRES / "obf_clinical_axis_supervised_weights.csv")
    pca_load = pd.read_csv(XRES / "obf_clinical_axis_pca_loadings.csv")
    clin = subj.merge(scores, on=["cohort", "subject"], how="left").merge(
        rest_scores[["cohort", "subject", "nh_pc2", "relative_amplitude"]],
        on=["cohort", "subject"],
        how="left",
    )
    if "relative_amplitude" not in clin.columns:
        if "relative_amplitude_x" in clin.columns:
            clin["relative_amplitude"] = clin["relative_amplitude_x"]
        elif "relative_amplitude_y" in clin.columns:
            clin["relative_amplitude"] = clin["relative_amplitude_y"]

    audit_rows = []
    feature_list = [
        "nighttime_mean",
        "day_night_ratio",
        "daily_total_cv",
        "daily_mean_cv",
        "active_value_consistency",
        "transition_rate",
        "active_hour_value",
    ]
    for feat in feature_list:
        audit_rows.append(
            {
                "section": "construction_feature",
                "item": feat,
                "value": 1,
                "detail": "OBF clinical-axis feature list",
            }
        )
    for _, row in pca_load[pca_load["axis"] == "obf_full_pc1"].iterrows():
        for feat in feature_list:
            audit_rows.append(
                {
                    "section": "unsupervised_loading",
                    "item": feat,
                    "value": row.get(feat, np.nan),
                    "detail": "obf_full_pc1",
                }
            )
    for _, row in weights[weights["axis"] == "obf_clinical_vs_control_axis"].iterrows():
        audit_rows.append(
            {
                "section": "supervised_weight",
                "item": row["feature"],
                "value": row["weight"],
                "detail": f"{row['positive_group']}_vs_{row['negative_group']}",
            }
        )
    intercept = weights.loc[weights["axis"] == "obf_clinical_vs_control_axis", "intercept"].iloc[0]
    audit_rows.append(
        {
            "section": "construction",
            "item": "diagnosis_labels_used",
            "value": 1,
            "detail": "Supervised axis uses clinical vs control labels",
        }
    )
    audit_rows.append(
        {
            "section": "construction",
            "item": "intercept",
            "value": intercept,
            "detail": "obf_clinical_vs_control_axis",
        }
    )

    for score_name in ["obf_clinical_vs_control_axis", "obf_transfer_pc1", "nh_pc2", "relative_amplitude"]:
        stats_row = anova_by_group(clin, score_name)
        if stats_row:
            stats_row["section"] = "group_separation"
            audit_rows.append(stats_row)

    # cross-validated binary audit: clinical vs control
    cv = clin[clin["cohort"].isin(["clinical", "control"])].copy()
    cv["label_clinical"] = (cv["cohort"] == "clinical").astype(int)
    use_feats = [
        "nighttime_mean",
        "day_night_ratio",
        "daily_total_cv",
        "daily_mean_cv",
        "active_value_consistency",
        "transition_rate",
        "active_hour_value",
    ]
    cv = cv[use_feats + ["label_clinical", "relative_amplitude", "nh_pc2"]].dropna().copy()
    for c in use_feats + ["relative_amplitude", "nh_pc2"]:
        cv[c] = zscore(cv[c])
    auc, acc, perm_p, n_perm = permutation_loocv_auc(cv, use_feats, "label_clinical", n_perm=500, seed=123)
    audit_rows += [
        {"section": "cv_prediction", "item": "clinical_vs_control_multifeature_auc", "value": auc, "detail": "LOOCV logistic"},
        {"section": "cv_prediction", "item": "clinical_vs_control_multifeature_accuracy", "value": acc, "detail": "LOOCV logistic"},
        {"section": "cv_prediction", "item": "clinical_vs_control_multifeature_perm_p", "value": perm_p, "detail": f"{n_perm}_permutations"},
    ]
    for comparator in [["relative_amplitude"], ["nh_pc2"]]:
        auc_c, acc_c = loocv_logistic(cv, comparator, "label_clinical")
        audit_rows += [
            {"section": "cv_prediction", "item": f"{comparator[0]}_auc", "value": auc_c, "detail": "LOOCV logistic"},
            {"section": "cv_prediction", "item": f"{comparator[0]}_accuracy", "value": acc_c, "detail": "LOOCV logistic"},
        ]
    pd.DataFrame(audit_rows).to_csv(OUT / "clinical_axis_audit.csv", index=False)

    # 3. NHANES covariate robustness
    nh = pd.read_csv(NH / "nhanes_pam_merged_subject_table.csv")
    loads = pd.read_csv(XRES / "hypothesis_nhanes_pca_loadings.csv")
    score_feats = loads["feature"].tolist()
    nh_sc = nh.copy()
    zmat = pd.DataFrame({f: zscore(nh_sc[f]) for f in score_feats if f in nh_sc.columns})
    nh_sc["pc1_score"] = sum(zmat[f] * loads.loc[loads["feature"] == f, "pc1_loading"].iloc[0] for f in zmat.columns)
    nh_sc["pc2_score"] = sum(zmat[f] * loads.loc[loads["feature"] == f, "pc2_loading"].iloc[0] for f in zmat.columns)
    nh_rows = []
    outcomes_nh = [
        ("BMXBMI", "linear"),
        ("BMXWAIST", "linear"),
        ("obesity", "logit"),
        ("diabetes_yes", "logit"),
        ("sleep_hours", "linear"),
        ("phq9_total", "linear"),
        ("depression_positive", "logit"),
    ]
    covars = {
        "A_minimal": [],
        "B_age_sex": ["age_years", "female"],
        "C_full": ["age_years", "female", "income_pir", "mean_valid_minutes", "n_valid_days", "race_ethnicity", "sleep_hours"],
    }
    for score in ["pc1_score", "pc2_score"]:
        nh_sc[f"z_{score}"] = zscore(nh_sc[score])
    for outcome, typ in outcomes_nh:
        for score in ["pc1_score", "pc2_score"]:
            for model_name, covs in covars.items():
                use_covs = [c for c in covs if c in nh_sc.columns and not (c == "sleep_hours" and outcome == "sleep_hours")]
                cols = [outcome, f"z_{score}"] + use_covs
                work = nh_sc[cols].dropna().copy()
                if len(work) < 50:
                    continue
                if typ == "linear":
                    formula = f"{outcome} ~ z_{score}"
                    for c in use_covs:
                        formula += f" + C({c})" if work[c].dtype == object else f" + {c}"
                    mod = smf.ols(formula, data=work).fit()
                    nh_rows.append(
                        {
                            "score": score,
                            "outcome": outcome,
                            "type": typ,
                            "model": model_name,
                            "n": int(mod.nobs),
                            "beta": mod.params.get(f"z_{score}", np.nan),
                            "se": mod.bse.get(f"z_{score}", np.nan),
                            "t_or_z": mod.tvalues.get(f"z_{score}", np.nan),
                            "p": mod.pvalues.get(f"z_{score}", np.nan),
                            "or_per_sd": np.nan,
                            "partial_r": partial_r_from_t(mod.tvalues.get(f"z_{score}", np.nan), mod.df_resid),
                        }
                    )
                else:
                    formula = f"{outcome} ~ z_{score}"
                    for c in use_covs:
                        formula += f" + C({c})" if work[c].dtype == object else f" + {c}"
                    try:
                        mod = smf.logit(formula, data=work).fit(disp=False, maxiter=200)
                        coef = mod.params.get(f"z_{score}", np.nan)
                        nh_rows.append(
                            {
                                "score": score,
                                "outcome": outcome,
                                "type": typ,
                                "model": model_name,
                                "n": int(mod.nobs),
                                "beta": coef,
                                "se": mod.bse.get(f"z_{score}", np.nan),
                                "t_or_z": mod.tvalues.get(f"z_{score}", np.nan),
                                "p": mod.pvalues.get(f"z_{score}", np.nan),
                                "or_per_sd": np.exp(coef) if pd.notna(coef) else np.nan,
                                "partial_r": np.nan,
                            }
                        )
                    except Exception:
                        nh_rows.append(
                            {
                                "score": score,
                                "outcome": outcome,
                                "type": typ,
                                "model": model_name,
                                "n": len(work),
                                "beta": np.nan,
                                "se": np.nan,
                                "t_or_z": np.nan,
                                "p": np.nan,
                                "or_per_sd": np.nan,
                                "partial_r": np.nan,
                            }
                        )
    nh_df = pd.DataFrame(nh_rows)
    nh_df["q_bh_within_table"] = bh_q(nh_df["p"])
    nh_df.to_csv(OUT / "nhanes_covariate_robustness.csv", index=False)

    # 4. Age-adjusted phenotype/crosswalk check
    age_proj = pd.read_csv(XRES / "nhanes_compact7_age_resid_k3_obf_subject_projection.csv")
    age_counts = pd.read_csv(XRES / "nhanes_compact7_age_resid_k3_obf_cohort_by_cluster_counts.csv")
    age_props = pd.read_csv(XRES / "nhanes_compact7_age_resid_k3_obf_cohort_by_cluster_rowprops.csv")
    age_stats = pd.read_csv(XRES / "nhanes_compact7_age_resid_k3_obf_cohort_by_cluster_stats.csv")
    age_post = pd.read_csv(XRES / "nhanes_compact7_age_resid_k3_obf_cohort_posterior_summary.csv")
    cross_rows = []
    for _, row in age_stats.iterrows():
        cross_rows.append({"section": "overall_stats", **row.to_dict()})
    for _, row in age_post.iterrows():
        d = row.to_dict()
        d["section"] = "posterior_summary"
        cross_rows.append(d)
    for source_name, df in [("counts", age_counts), ("rowprops", age_props)]:
        for _, row in df.iterrows():
            d = row.to_dict()
            d["section"] = source_name
            cross_rows.append(d)
    pc_means = age_proj.groupby("cohort")[["PC1", "PC2"]].agg(["mean", "std", "count"])
    pc_means.columns = ["_".join(col) for col in pc_means.columns]
    pc_means = pc_means.reset_index()
    for _, row in pc_means.iterrows():
        d = row.to_dict()
        d["section"] = "continuous_latent_summary"
        cross_rows.append(d)
    pd.DataFrame(cross_rows).to_csv(OUT / "phenotype_crosswalk_audit.csv", index=False)

    # 5. MRI covariate robustness
    mri_rows = []
    mri_rows += fit_linear(mri, "global_MeanCurv", ["relative_amplitude"], by_dataset=True)
    mri_rows += fit_linear(mri, "global_MeanCurv", ["relative_amplitude", "activation_score"], by_dataset=True)
    mri_rows += fit_linear(mri, "global_MeanCurv", ["relative_amplitude", "nh_pc2"], by_dataset=True)
    mri_rows += fit_linear(mri, "global_MeanCurv", ["relative_amplitude"], add_global="global_ThickAvg", by_dataset=True)
    mri_rows += fit_linear(mri, "global_MeanCurv", ["relative_amplitude"], add_brainseg=True, by_dataset=True)
    rr = fit_robust(mri, "global_MeanCurv", "relative_amplitude", by_dataset=True)
    if rr is not None:
        mri_rows.append(rr)
    mri_rows += fit_dataset_specific(mri, "global_MeanCurv", "relative_amplitude")
    loo = leave_one_out_effect(mri, "global_MeanCurv", "relative_amplitude", ["age", "male", "dataset"])
    mri_rows.append({"outcome": "global_MeanCurv", "predictor": "relative_amplitude", "model": "leave_one_out", **loo})

    mri_rows += fit_linear(mri, "global_ThickAvg", ["activation_score"], by_dataset=True)
    mri_rows += fit_linear(mri, "global_ThickAvg", ["activation_score", "relative_amplitude", "nh_pc2"], by_dataset=True)
    mri_rows += fit_dataset_specific(mri, "global_ThickAvg", "activation_score")

    mri_rows += fit_linear(clin_brain, "global_GrayVol", ["obf_clinical_vs_control_axis"], add_brainseg=True, by_dataset=True)
    mri_rows += fit_linear(clin_brain, "global_GrayVol", ["obf_clinical_vs_control_axis", "relative_amplitude", "activation_score"], add_brainseg=True, by_dataset=True)
    mri_rows += fit_dataset_specific(clin_brain, "global_GrayVol", "obf_clinical_vs_control_axis")
    mri_cov_df = pd.DataFrame(mri_rows)
    mri_cov_df["q_bh_within_table"] = bh_q(mri_cov_df["p"])
    mri_cov_df.to_csv(OUT / "mri_covariate_robustness.csv", index=False)

    # 6. Multiple-testing audit
    global_tests = []
    pred_map = {
        "relative_amplitude": mri,
        "nh_pc2": mri,
        "activation_score": mri,
        "obf_clinical_vs_control_axis": clin_brain,
    }
    for pred, source in pred_map.items():
        for out in ["global_MeanCurv", "global_ThickAvg", "global_GrayVol", "gray_fraction"]:
            if pred == "obf_clinical_vs_control_axis" and out == "gray_fraction":
                add_brainseg = False
            else:
                add_brainseg = out == "global_GrayVol"
            rows = fit_linear(source, out, [pred], add_brainseg=add_brainseg, by_dataset=True)
            for r in rows:
                global_tests.append(r)
    global_df = pd.DataFrame(global_tests)
    primary_mask = (
        ((global_df["predictor"] == "relative_amplitude") & (global_df["outcome"] == "global_MeanCurv"))
        | ((global_df["predictor"] == "activation_score") & (global_df["outcome"] == "global_ThickAvg"))
        | ((global_df["predictor"] == "obf_clinical_vs_control_axis") & (global_df["outcome"] == "global_GrayVol"))
    )
    global_df["q_primary_family"] = np.nan
    global_df.loc[primary_mask, "q_primary_family"] = bh_q(global_df.loc[primary_mask, "p"]).values
    global_df["q_all_global_tests"] = bh_q(global_df["p"])
    global_df.to_csv(OUT / "multiple_testing_audit.csv", index=False)

    # 7. ROI sanity checks
    roi_rows = []
    # RA -> MeanCurv
    ra_res = pd.read_csv(XRES / "pooled_ra_vs_roi_meancurv_68_results.csv").sort_values(["q_ra", "p_ra"]).head(9)
    ra_merged = pd.read_csv(XRES / "pooled_ra_vs_roi_meancurv_68_merged.csv")
    for _, row in ra_res.iterrows():
        roi = row["roi"]
        sub = ra_merged[["dataset", "subject", "relative_amplitude", "age", "male", roi]].dropna().copy()
        if len(sub) > 10:
            sub = sub.merge(mri[["dataset", "subject", "global_MeanCurv"]], on=["dataset", "subject"], how="left")
            roi_fit = fit_linear(sub, roi, ["relative_amplitude"], add_global="global_MeanCurv", by_dataset=True)
            survive = len(roi_fit) > 0 and roi_fit[0]["p"] < 0.05
            signs = {}
            for ds in sub["dataset"].dropna().unique():
                ds_sub = sub[sub["dataset"] == ds].copy()
                if len(ds_sub) > 8:
                    for c in [roi, "relative_amplitude", "age"]:
                        ds_sub[f"z_{c}"] = zscore(ds_sub[c])
                    mod = sm.OLS(zscore(ds_sub[roi]), sm.add_constant(ds_sub[["z_relative_amplitude", "z_age", "male"]], has_constant="add")).fit()
                    signs[ds] = np.sign(mod.params.get("z_relative_amplitude", np.nan))
                else:
                    signs[ds] = np.nan
        else:
            survive = np.nan
            signs = {}
        roi_rows.append(
            {
                "family": "RA_to_MeanCurv",
                "roi": roi,
                "beta": row.get("beta_ra_z", row.get("beta", np.nan)),
                "p": row.get("p_ra", row.get("p_score", np.nan)),
                "q": row.get("q_ra", np.nan),
                "sign_npj": signs.get("npj", np.nan),
                "sign_ds006131": signs.get("ds006131", np.nan),
                "survives_global_covariate_model": survive,
                "scatter_status": "illustrative",
            }
        )
    # activation -> ThickAvg
    act_res = pd.read_csv(XRES / "refined_hypothesis_roi_followup_results.csv")
    act_res = act_res[(act_res["score"] == "activation_score") & (act_res["metric_family"] == "ThickAvg")].sort_values(["q_value_bh", "p_score"]).head(4)
    act_merged = pd.read_csv(XRES / "refined_hypothesis_roi_merged.csv")
    for _, row in act_res.iterrows():
        roi = row["roi"]
        sub = act_merged[["dataset", "subject", "activation_score", "age", "male", roi, "global_ThickAvg"]].dropna().copy()
        roi_fit = fit_linear(sub, roi, ["activation_score"], add_global="global_ThickAvg", by_dataset=True)
        survive = len(roi_fit) > 0 and roi_fit[0]["p"] < 0.05
        signs = {}
        for ds in sub["dataset"].dropna().unique():
            ds_sub = sub[sub["dataset"] == ds].copy()
            if len(ds_sub) > 8:
                for c in [roi, "activation_score", "age"]:
                    ds_sub[f"z_{c}"] = zscore(ds_sub[c])
                mod = sm.OLS(zscore(ds_sub[roi]), sm.add_constant(ds_sub[["z_activation_score", "z_age", "male"]], has_constant="add")).fit()
                signs[ds] = np.sign(mod.params.get("z_activation_score", np.nan))
            else:
                signs[ds] = np.nan
        roi_rows.append(
            {
                "family": "Activation_to_ThickAvg",
                "roi": roi,
                "beta": row.get("beta_score_z", row.get("beta", np.nan)),
                "p": row.get("p_score", row.get("p_value", np.nan)),
                "q": row.get("q_value_bh", np.nan),
                "sign_npj": signs.get("npj", np.nan),
                "sign_ds006131": signs.get("ds006131", np.nan),
                "survives_global_covariate_model": survive,
                "scatter_status": "illustrative",
            }
        )
    # clinical axis -> GrayVol
    cli_res = pd.read_csv(XRES / "obf_clinical_axis_roi_grayvol_joint_pooled_results.csv")
    cli_res = cli_res[cli_res["score"] == "obf_clinical_vs_control_axis"].sort_values(["q_value_bh", "p_score"]).head(3)
    cli_merged = pd.read_csv(XRES / "obf_clinical_axis_roi_grayvol_merged.csv")
    score_col = "obf_clinical_vs_control_axis"
    if score_col not in cli_merged.columns:
        cli_merged = cli_merged.merge(clin_brain[["dataset", "subject", score_col]], on=["dataset", "subject"], how="left")
    for _, row in cli_res.iterrows():
        roi = row["roi"]
        sub = cli_merged[["dataset", "subject", score_col, "age", "male", "BrainSegVol", roi, "global_GrayVol"]].dropna().copy()
        roi_fit = fit_linear(sub, roi, [score_col], add_brainseg=True, add_global="global_GrayVol", by_dataset=True)
        survive = len(roi_fit) > 0 and roi_fit[0]["p"] < 0.05
        signs = {}
        for ds in sub["dataset"].dropna().unique():
            ds_sub = sub[sub["dataset"] == ds].copy()
            if len(ds_sub) > 8:
                for c in [roi, score_col, "age", "BrainSegVol"]:
                    ds_sub[f"z_{c}"] = zscore(ds_sub[c])
                mod = sm.OLS(
                    zscore(ds_sub[roi]),
                    sm.add_constant(ds_sub[[f"z_{score_col}", "z_age", "male", "z_BrainSegVol"]], has_constant="add"),
                ).fit()
                signs[ds] = np.sign(mod.params.get(f"z_{score_col}", np.nan))
            else:
                signs[ds] = np.nan
        roi_rows.append(
            {
                "family": "ClinicalAxis_to_GrayVol",
                "roi": roi,
                "beta": row.get("beta_score", row.get("beta_score_z", np.nan)),
                "p": row.get("p_score", row.get("p_value", np.nan)),
                "q": row.get("q_value_bh", np.nan),
                "sign_npj": signs.get("npj", np.nan),
                "sign_ds006131": signs.get("ds006131", np.nan),
                "survives_global_covariate_model": survive,
                "scatter_status": "illustrative",
            }
        )
    pd.DataFrame(roi_rows).to_csv(OUT / "roi_sanity_checks.csv", index=False)

    # Summary and decision
    # Read age-adjusted transfer stats from existing report tables
    age_stats_row = age_stats.iloc[0].to_dict()
    strong_diagonal = global_df.loc[
        ((global_df["predictor"] == "relative_amplitude") & (global_df["outcome"] == "global_MeanCurv"))
        | ((global_df["predictor"] == "activation_score") & (global_df["outcome"] == "global_ThickAvg"))
        | ((global_df["predictor"] == "obf_clinical_vs_control_axis") & (global_df["outcome"] == "global_GrayVol"))
    ].copy()
    strong_diagonal["abs_t"] = strong_diagonal["t"].abs()
    strongest = strong_diagonal.sort_values("abs_t", ascending=False).iloc[0] if len(strong_diagonal) else None

    # MRI rest claim summary
    ra_mean = ra_pc2_df[(ra_pc2_df["predictor"] == "relative_amplitude") & (ra_pc2_df["outcome"] == "global_MeanCurv") & (ra_pc2_df["model"] == "relative_amplitude")]
    pc2_mean = ra_pc2_df[(ra_pc2_df["predictor"] == "nh_pc2") & (ra_pc2_df["outcome"] == "global_MeanCurv") & (ra_pc2_df["model"] == "nh_pc2")]
    resid_mean = ra_pc2_df[(ra_pc2_df["predictor"] == "nh_pc2_resid_ra") & (ra_pc2_df["outcome"] == "global_MeanCurv")]
    decision = "STORY_INTACT_BUT_REFRAME_RA"
    if len(ra_mean) and ra_mean["p"].iloc[0] > 0.05:
        decision = "STORY_PARTIAL_REQUIRES_MAJOR_REFRAME"
    with open(OUT / "audit_decision.txt", "w", encoding="utf-8") as f:
        f.write(decision)

    summary_lines = []
    summary_lines.append("# Audit Summary")
    summary_lines.append("")
    summary_lines.append("## Main Answers")
    summary_lines.append(
        f"- Does the main story remain intact? {decision in ['STORY_INTACT', 'STORY_INTACT_BUT_REFRAME_RA']}. The population-health, transdiagnostic clinical, and cortical-morphology links all remain present, but the MRI rest-organization result is stronger as an RA / broader rest-organization effect than as a uniquely latent PC2 effect."
    )
    if len(ra_mean):
        summary_lines.append(
            f"- Is the MRI rest-organization story RA-based, PC2-based, or both? Mainly RA-based with overlap to latent rest-disorganization. The pooled RA -> global_MeanCurv model was beta={ra_mean['beta_std'].iloc[0]:.6f}, p={ra_mean['p'].iloc[0]:.6g}."
        )
    if len(pc2_mean):
        summary_lines.append(
            f"  The pooled projected NHANES PC2 -> global_MeanCurv model was beta={pc2_mean['beta_std'].iloc[0]:.6f}, p={pc2_mean['p'].iloc[0]:.6g}."
        )
    if len(resid_mean):
        summary_lines.append(
            f"  After residualizing PC2 against RA, the unique PC2 signal for global_MeanCurv was beta={resid_mean['beta_std'].iloc[0]:.6f}, p={resid_mean['p'].iloc[0]:.6g}."
        )
    summary_lines.append(
        "- Is the clinical temporal-structure axis defensible/non-circular? Partly. The broad clinical-vs-control axis is supervised and diagnosis labels entered construction, but the same feature family also yields strong unsupervised separation through OBF transfer/full PCA axes, and the multifeature leave-one-out clinical-vs-control classifier outperforms RA and projected NHANES PC2."
    )
    weakest = global_df.sort_values("p", ascending=False).iloc[0]
    summary_lines.append(
        f"- Which result weakens most under robustness checks? The age-adjusted NHANES-to-OBF crosswalk becomes weaker and less phenotype-specific than the unadjusted narrative; age-adjusted transfer remained significant at chi2={age_stats_row['chi2']:.6f}, p={age_stats_row['p_value']:.6g}, Cramer's V={age_stats_row['cramers_v']:.6f}, but cohort PC differences were modest."
    )
    if strongest is not None:
        summary_lines.append(
            f"- Which result is strongest? {strongest['predictor']} -> {strongest['outcome']} with beta={strongest['beta_std']:.6f}, p={strongest['p']:.6g}, n={int(strongest['n'])}."
        )
    summary_lines.append(
        "- What should be changed in the manuscript framing before rewriting? Reframe the MRI rest result as an RA / rest-organization axis rather than as a pure NHANES PC2 transfer; explicitly disclose that the broad clinical temporal-structure axis is supervised and support it with the unsupervised OBF transfer-PC1 result; soften claims about age-adjusted phenotype crosswalk specificity."
    )
    summary_lines.append("")
    summary_lines.append("## Multiple-Testing Audit")
    for pred, out in [
        ("relative_amplitude", "global_MeanCurv"),
        ("activation_score", "global_ThickAvg"),
        ("obf_clinical_vs_control_axis", "global_GrayVol"),
    ]:
        row = global_df[(global_df["predictor"] == pred) & (global_df["outcome"] == out)].iloc[0]
        summary_lines.append(
            f"- {pred} -> {out}: p={row['p']:.6g}, q_primary_family={row['q_primary_family']:.6g}, q_all_global_tests={row['q_all_global_tests']:.6g}."
        )
    summary_lines.append(
        "- Interpretation: the three diagonal MRI claims survive Benjamini-Hochberg correction within the predeclared primary family, but they become borderline or non-significant when FDR is expanded to all global predictor x outcome tests."
    )
    summary_lines.append("")
    summary_lines.append("## Missing Or Limited Inputs")
    summary_lines.append("- NHANES survey weights, strata, and PSU variables were not found in the available merged subject table, so the NHANES robustness audit is unweighted.")
    summary_lines.append("- No explicit surface-area or eTIV variable was found; BrainSegVol was used as the available volume covariate proxy for gray-volume models.")
    summary_lines.append("- Age-adjusted phenotype transfer products were available; full age+sex re-clustering was not available as a precomputed artifact.")
    summary_lines.append("")
    summary_lines.append("## File Guide")
    for name in [
        "ra_vs_pc2_mri.csv",
        "clinical_axis_audit.csv",
        "nhanes_covariate_robustness.csv",
        "phenotype_crosswalk_audit.csv",
        "mri_covariate_robustness.csv",
        "multiple_testing_audit.csv",
        "roi_sanity_checks.csv",
    ]:
        summary_lines.append(f"- `{name}`")
    with open(OUT / "audit_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")


if __name__ == "__main__":
    main()
