from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f_oneway
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression


BASE = Path(r"C:\shared\acc")
OUT = BASE / "cross_dataset_results"

OBF_METRICS = BASE / "obf_metric_analysis" / "subject_metrics.csv"
GLOBAL_BRAIN = OUT / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"
ROI_BRAIN = OUT / "pooled_core_features_vs_roi_pial68_merged.csv"
HYPOTHESIS_SCORES = OUT / "hypothesis_projected_scores_npj_ds_brain_merged.csv"

NPJ_PARQUET_DIR = BASE / "npj_dataset" / "smartwatch_parquets"
DS_PARQUET_DIR = BASE / "ds006131_parquet"
DS_MANIFEST = DS_PARQUET_DIR / "ds006131_page_parquet_manifest.csv"

MIN_DS_VALID_DAYS = 10
NPJ_TZ = "America/Toronto"

FULL_FEATURES = [
    "nighttime_mean",
    "day_night_ratio",
    "daily_total_cv",
    "daily_mean_cv",
    "active_value_consistency",
    "transition_rate",
    "active_hour_value",
]
TRANSFER_FEATURES = [
    "nighttime_mean",
    "day_night_ratio",
    "daily_total_cv",
    "daily_mean_cv",
    "active_value_consistency",
    "active_hour_value",
]

GLOBAL_METRICS = ["global_GrayVol", "gray_fraction", "global_ThickAvg", "global_MeanCurv"]
GROUP_ORDER = ["control", "adhd", "clinical", "depression", "schizophrenia"]


def natural_key(text: str) -> list[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def zscore_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return pd.Series(np.nan, index=s.index, dtype=float)
    return (s - s.mean()) / sd


def zscore_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({col: zscore_series(df[col]) for col in cols}, index=df.index)


def bh_fdr(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=float)[order]
    adjusted = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        value = ranked[i] * m / rank
        prev = min(prev, value)
        adjusted[i] = min(prev, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out.tolist()


def eta_squared(groups: list[pd.Series]) -> float:
    arrays = [g.dropna().to_numpy(dtype=float) for g in groups]
    arrays = [a for a in arrays if len(a) > 0]
    grand = np.concatenate(arrays)
    grand_mean = float(np.mean(grand))
    ss_between = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in arrays)
    ss_total = float(np.sum((grand - grand_mean) ** 2))
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def circular_rolling_mean(values: np.ndarray, window: int, mode: str) -> tuple[float, int]:
    doubled = np.concatenate([values, values])
    means = np.array([float(np.mean(doubled[start : start + window])) for start in range(len(values))], dtype=float)
    if mode == "min":
        idx = int(np.argmin(means))
        return float(means[idx]), idx
    idx = int(np.argmax(means))
    return float(means[idx]), idx


def run_lengths(binary_values: np.ndarray, state: int) -> np.ndarray:
    target = (binary_values == state).astype(int)
    padded = np.pad(target, (1, 1), constant_values=0)
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return ends - starts


def compute_transfer_features_from_activity(df: pd.DataFrame, activity_col: str, date_col: str, hour_col: str) -> dict[str, float]:
    hourly_profile = df.groupby(hour_col)[activity_col].mean().reindex(range(24))
    daytime_mean = float(hourly_profile.loc[8:19].mean())
    nighttime_mean = float(pd.concat([hourly_profile.loc[0:5], hourly_profile.loc[22:23]]).mean())
    active_hour_value = float(hourly_profile.max())

    daily = (
        df.groupby(date_col)
        .agg(
            activity_total=(activity_col, "sum"),
            activity_mean=(activity_col, "mean"),
            minute_count=(activity_col, "size"),
        )
        .copy()
    )
    valid_daily = daily[daily["minute_count"] >= max(1, min(720, int(daily["minute_count"].median())))]

    daily_hourly = (
        df.groupby([date_col, hour_col])[activity_col].mean().reset_index().pivot(index=date_col, columns=hour_col, values=activity_col)
    )
    valid_dates = valid_daily.index.intersection(daily_hourly.index)
    daily_hourly = daily_hourly.loc[valid_dates]
    if not daily_hourly.empty:
        daily_active_value = daily_hourly.max(axis=1)
        active_value_consistency = float(daily_active_value.std(ddof=1)) if len(daily_active_value) > 1 else float("nan")
    else:
        active_value_consistency = float("nan")

    out = {
        "nighttime_mean": nighttime_mean,
        "day_night_ratio": float(daytime_mean / (nighttime_mean + 1e-9)),
        "daily_total_cv": float(valid_daily["activity_total"].std(ddof=1) / valid_daily["activity_total"].mean())
        if len(valid_daily) > 1 and float(valid_daily["activity_total"].mean()) > 0
        else float("nan"),
        "daily_mean_cv": float(valid_daily["activity_mean"].std(ddof=1) / valid_daily["activity_mean"].mean())
        if len(valid_daily) > 1 and float(valid_daily["activity_mean"].mean()) > 0
        else float("nan"),
        "active_value_consistency": active_value_consistency,
        "active_hour_value": active_hour_value,
    }
    return out


def compute_npj_transfer_features(parquet_path: Path) -> dict[str, object]:
    subject = parquet_path.name.replace("_raw_watch.parquet", "")
    cols = ["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"]
    df = pd.read_parquet(parquet_path, columns=cols)
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=cols).copy()
    if df.empty:
        return {"dataset": "npj", "subject": subject}

    rec = (
        df.groupby("csv_index", sort=False)
        .agg(
            file_epoch_s=("file_epoch_s", "first"),
            acc_x_std=("acc_x", "std"),
            acc_y_std=("acc_y", "std"),
            acc_z_std=("acc_z", "std"),
        )
        .reset_index()
    )
    rec["activity"] = rec[["acc_x_std", "acc_y_std", "acc_z_std"]].mean(axis=1)
    rec = rec.replace([np.inf, -np.inf], np.nan).dropna(subset=["file_epoch_s", "activity"]).copy()
    if rec.empty:
        return {"dataset": "npj", "subject": subject}

    dt = pd.to_datetime(rec["file_epoch_s"], unit="s", utc=True).dt.tz_convert(NPJ_TZ)
    rec["local_date"] = dt.dt.date.astype(str)
    rec["clock_hour"] = dt.dt.hour
    feats = compute_transfer_features_from_activity(rec, "activity", "local_date", "clock_hour")
    feats.update({"dataset": "npj", "subject": subject, "n_activity_rows": int(len(rec)), "n_dates": int(rec["local_date"].nunique())})
    return feats


def compute_ds_transfer_features(parquet_path: Path, n_valid_days: float) -> dict[str, object]:
    subject = parquet_path.name.replace("_page_summary.parquet", "")
    cols = ["local_date", "clock_hour", "mean_acc_xyz_std", "n_valid_hours"]
    df = pd.read_parquet(parquet_path, columns=cols)
    df["clock_hour"] = pd.to_numeric(df["clock_hour"], errors="coerce")
    df["mean_acc_xyz_std"] = pd.to_numeric(df["mean_acc_xyz_std"], errors="coerce")
    df["n_valid_hours"] = pd.to_numeric(df["n_valid_hours"], errors="coerce")
    df = df[(df["n_valid_hours"] > 0) & np.isfinite(df["mean_acc_xyz_std"])].copy()
    if df.empty:
        return {"dataset": "ds006131", "subject": subject, "n_valid_days_gt0h": n_valid_days}

    feats = compute_transfer_features_from_activity(df, "mean_acc_xyz_std", "local_date", "clock_hour")
    feats.update(
        {
            "dataset": "ds006131",
            "subject": subject,
            "n_valid_days_gt0h": float(n_valid_days),
            "n_activity_rows": int(len(df)),
            "n_dates": int(pd.Series(df["local_date"]).astype(str).nunique()),
        }
    )
    return feats


def fit_obf_pca_scores(obf: pd.DataFrame, features: list[str], prefix: str) -> tuple[pd.DataFrame, pd.DataFrame, PCA]:
    sub = obf[["cohort", "subject"] + features].dropna().copy()
    z = zscore_frame(sub, features)
    pca = PCA(n_components=min(len(features), len(features)))
    pcs = pca.fit_transform(z.to_numpy(dtype=float))
    score_cols = []
    for i in range(min(3, pcs.shape[1])):
        col = f"{prefix}_pc{i+1}"
        sub[col] = pcs[:, i]
        score_cols.append(col)
    loading_rows = []
    for i, comp in enumerate(pca.components_, start=1):
        row = {"axis": f"{prefix}_pc{i}", "explained_variance_ratio": float(pca.explained_variance_ratio_[i - 1])}
        row.update({f: float(w) for f, w in zip(features, comp)})
        loading_rows.append(row)
    return sub[["cohort", "subject"] + score_cols], pd.DataFrame(loading_rows), pca


def fit_supervised_axis(obf: pd.DataFrame, features: list[str], positive_group: str, negative_group: str, axis_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = obf[obf["cohort"].isin([positive_group, negative_group])][["cohort", "subject"] + features].dropna().copy()
    z = zscore_frame(sub, features)
    y = (sub["cohort"] == positive_group).astype(int).to_numpy(dtype=int)
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    clf.fit(z.to_numpy(dtype=float), y)
    coef = clf.coef_[0]

    full = obf[["cohort", "subject"] + features].dropna().copy()
    full_z = zscore_frame(full, features)
    full[axis_name] = clf.intercept_[0] + full_z.to_numpy(dtype=float) @ coef

    weights = pd.DataFrame(
        {
            "axis": axis_name,
            "positive_group": positive_group,
            "negative_group": negative_group,
            "feature": features,
            "weight": coef,
            "intercept": clf.intercept_[0],
        }
    )
    return full[["cohort", "subject", axis_name]], weights


def project_linear_axis(df: pd.DataFrame, features: list[str], weights: pd.Series, intercept: float, axis_name: str) -> pd.Series:
    z = zscore_frame(df, features)
    return intercept + z[features].to_numpy(dtype=float) @ weights.loc[features].to_numpy(dtype=float)


def fit_global_model(df: pd.DataFrame, metric: str, score: str, pooled: bool) -> dict[str, object]:
    sub = df.copy()
    if "male" not in sub.columns or sub["male"].isna().all():
        sub["male"] = np.where(sub["sex"] == "M", 1.0, 0.0)
    if pooled:
        sub[f"{metric}_z"] = sub.groupby("dataset")[metric].transform(zscore_series)
        sub[f"{score}_z"] = sub.groupby("dataset")[score].transform(zscore_series)
        sub["age_z"] = sub.groupby("dataset")["age"].transform(zscore_series)
        sub["dataset_ds006131"] = (sub["dataset"] == "ds006131").astype(float)
        cols = [f"{metric}_z", f"{score}_z", "age_z", "male", "dataset_ds006131"]
        sub = sub[cols].dropna()
        X = sm.add_constant(sub[[f"{score}_z", "age_z", "male", "dataset_ds006131"]], has_constant="add")
        model = sm.OLS(sub[f"{metric}_z"], X).fit()
        key = f"{score}_z"
    else:
        cols = [metric, score, "age", "male"]
        sub = sub[cols].dropna()
        X = sm.add_constant(sub[[score, "age", "male"]], has_constant="add")
        model = sm.OLS(sub[metric], X).fit()
        key = score
    return {
        "n": int(len(sub)),
        "beta_score": float(model.params[key]),
        "se_score": float(model.bse[key]),
        "t_score": float(model.tvalues[key]),
        "p_score": float(model.pvalues[key]),
        "r2": float(model.rsquared),
    }


def fit_joint_global_model(df: pd.DataFrame, metric: str, score: str) -> dict[str, object]:
    sub = df.copy()
    if "male" not in sub.columns or sub["male"].isna().all():
        sub["male"] = np.where(sub["sex"] == "M", 1.0, 0.0)
    sub[f"{metric}_z"] = sub.groupby("dataset")[metric].transform(zscore_series)
    sub[f"{score}_z"] = sub.groupby("dataset")[score].transform(zscore_series)
    sub["ra_z"] = sub.groupby("dataset")["relative_amplitude"].transform(zscore_series)
    sub["activation_z"] = sub.groupby("dataset")["activation_score"].transform(zscore_series)
    sub["age_z"] = sub.groupby("dataset")["age"].transform(zscore_series)
    sub["dataset_ds006131"] = (sub["dataset"] == "ds006131").astype(float)
    cols = [f"{metric}_z", f"{score}_z", "ra_z", "activation_z", "age_z", "male", "dataset_ds006131"]
    sub = sub[cols].dropna()
    X = sm.add_constant(sub[[f"{score}_z", "ra_z", "activation_z", "age_z", "male", "dataset_ds006131"]], has_constant="add")
    model = sm.OLS(sub[f"{metric}_z"], X).fit()
    return {
        "n": int(len(sub)),
        "beta_score": float(model.params[f"{score}_z"]),
        "p_score": float(model.pvalues[f"{score}_z"]),
        "beta_ra": float(model.params["ra_z"]),
        "p_ra": float(model.pvalues["ra_z"]),
        "beta_activation": float(model.params["activation_z"]),
        "p_activation": float(model.pvalues["activation_z"]),
        "r2": float(model.rsquared),
    }


def fit_roi_grayvol_models(df: pd.DataFrame, score: str, dataset_mode: str) -> pd.DataFrame:
    roi_cols = [c for c in df.columns if c.endswith("__GrayVol")]
    sub = df.copy() if dataset_mode == "pooled" else df[df["dataset"] == dataset_mode].copy()
    rows = []
    for roi in roi_cols:
        dat = sub.copy()
        if "male" not in dat.columns or dat["male"].isna().all():
            dat["male"] = np.where(dat["sex"] == "M", 1.0, 0.0)
        if dataset_mode == "pooled":
            dat[f"{roi}_z"] = dat.groupby("dataset")[roi].transform(zscore_series)
            dat[f"{score}_z"] = dat.groupby("dataset")[score].transform(zscore_series)
            dat["age_z"] = dat.groupby("dataset")["age"].transform(zscore_series)
            dat["dataset_ds006131"] = (dat["dataset"] == "ds006131").astype(float)
            keep = [f"{roi}_z", f"{score}_z", "age_z", "male", "dataset_ds006131"]
            dat = dat[keep].dropna()
            X = sm.add_constant(dat[[f"{score}_z", "age_z", "male", "dataset_ds006131"]], has_constant="add")
            model = sm.OLS(dat[f"{roi}_z"], X).fit()
            key = f"{score}_z"
        else:
            keep = [roi, score, "age", "male"]
            dat = dat[keep].dropna()
            X = sm.add_constant(dat[[score, "age", "male"]], has_constant="add")
            model = sm.OLS(dat[roi], X).fit()
            key = score
        rows.append(
            {
                "dataset_mode": dataset_mode,
                "score": score,
                "roi": roi,
                "n": int(len(dat)),
                "beta_score": float(model.params[key]),
                "se_score": float(model.bse[key]),
                "t_score": float(model.tvalues[key]),
                "p_score": float(model.pvalues[key]),
                "r2": float(model.rsquared),
            }
        )
    out = pd.DataFrame(rows).sort_values("p_score").reset_index(drop=True)
    out["q_value_bh"] = bh_fdr(out["p_score"].tolist())
    return out


def fit_roi_grayvol_joint_models(df: pd.DataFrame, score: str) -> pd.DataFrame:
    roi_cols = [c for c in df.columns if c.endswith("__GrayVol")]
    rows = []
    for roi in roi_cols:
        dat = df.copy()
        if "male" not in dat.columns or dat["male"].isna().all():
            dat["male"] = np.where(dat["sex"] == "M", 1.0, 0.0)
        dat[f"{roi}_z"] = dat.groupby("dataset")[roi].transform(zscore_series)
        dat[f"{score}_z"] = dat.groupby("dataset")[score].transform(zscore_series)
        dat["ra_z"] = dat.groupby("dataset")["relative_amplitude"].transform(zscore_series)
        dat["activation_z"] = dat.groupby("dataset")["activation_score"].transform(zscore_series)
        dat["age_z"] = dat.groupby("dataset")["age"].transform(zscore_series)
        dat["dataset_ds006131"] = (dat["dataset"] == "ds006131").astype(float)
        keep = [f"{roi}_z", f"{score}_z", "ra_z", "activation_z", "age_z", "male", "dataset_ds006131"]
        dat = dat[keep].dropna()
        X = sm.add_constant(dat[[f"{score}_z", "ra_z", "activation_z", "age_z", "male", "dataset_ds006131"]], has_constant="add")
        model = sm.OLS(dat[f"{roi}_z"], X).fit()
        rows.append(
            {
                "score": score,
                "roi": roi,
                "n": int(len(dat)),
                "beta_score": float(model.params[f"{score}_z"]),
                "p_score": float(model.pvalues[f"{score}_z"]),
                "beta_ra": float(model.params["ra_z"]),
                "p_ra": float(model.pvalues["ra_z"]),
                "beta_activation": float(model.params["activation_z"]),
                "p_activation": float(model.pvalues["activation_z"]),
                "r2": float(model.rsquared),
            }
        )
    out = pd.DataFrame(rows).sort_values("p_score").reset_index(drop=True)
    out["q_value_bh"] = bh_fdr(out["p_score"].tolist())
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)

    obf = pd.read_csv(OBF_METRICS)

    # OBF latent structure.
    obf_full_scores, obf_full_loadings, _ = fit_obf_pca_scores(obf, FULL_FEATURES, "obf_full")
    obf_transfer_scores, obf_transfer_loadings, _ = fit_obf_pca_scores(obf, TRANSFER_FEATURES, "obf_transfer")
    obf_scz_scores, obf_scz_weights = fit_supervised_axis(obf, TRANSFER_FEATURES, "schizophrenia", "control", "obf_scz_vs_control_axis")
    obf_clin_scores, obf_clin_weights = fit_supervised_axis(obf, TRANSFER_FEATURES, "clinical", "control", "obf_clinical_vs_control_axis")

    obf_axes = (
        obf[["cohort", "subject"]]
        .merge(obf_full_scores, on=["cohort", "subject"], how="left")
        .merge(obf_transfer_scores, on=["cohort", "subject"], how="left")
        .merge(obf_scz_scores, on=["cohort", "subject"], how="left")
        .merge(obf_clin_scores, on=["cohort", "subject"], how="left")
    )

    # Compute transferable features in MRI cohorts only for subjects with brain data.
    global_brain = pd.read_csv(GLOBAL_BRAIN)
    brain_subjects = {
        "npj": sorted(global_brain.loc[global_brain["dataset"] == "npj", "subject"].dropna().astype(str).unique().tolist(), key=natural_key),
        "ds006131": sorted(global_brain.loc[global_brain["dataset"] == "ds006131", "subject"].dropna().astype(str).unique().tolist(), key=natural_key),
    }

    npj_rows = []
    for subj in brain_subjects["npj"]:
        path = NPJ_PARQUET_DIR / f"{subj}_raw_watch.parquet"
        if path.exists():
            npj_rows.append(compute_npj_transfer_features(path))
    npj_feat = pd.DataFrame(npj_rows)

    manifest = pd.read_csv(DS_MANIFEST)
    manifest["n_valid_days_gt0h"] = pd.to_numeric(manifest["n_valid_days_gt0h"], errors="coerce")
    ds_rows = []
    for subj in brain_subjects["ds006131"]:
        row = manifest.loc[manifest["subject"] == subj]
        if row.empty:
            continue
        n_valid_days = float(row["n_valid_days_gt0h"].iloc[0])
        if not np.isfinite(n_valid_days) or n_valid_days < MIN_DS_VALID_DAYS:
            continue
        path = DS_PARQUET_DIR / f"{subj}_page_summary.parquet"
        if path.exists():
            ds_rows.append(compute_ds_transfer_features(path, n_valid_days))
    ds_feat = pd.DataFrame(ds_rows)

    mri_feat = pd.concat([npj_feat, ds_feat], ignore_index=True)

    # Project OBF-derived axes into MRI cohorts using within-dataset standardized transferable features.
    weights_scz = obf_scz_weights.set_index("feature")["weight"]
    weights_clin = obf_clin_weights.set_index("feature")["weight"]
    intercept_scz = float(obf_scz_weights["intercept"].iloc[0])
    intercept_clin = float(obf_clin_weights["intercept"].iloc[0])

    feat_z = []
    for dataset, chunk in mri_feat.groupby("dataset"):
        z = zscore_frame(chunk, TRANSFER_FEATURES)
        z["dataset"] = dataset
        z["subject"] = chunk["subject"].to_numpy()
        feat_z.append(z)
    mri_feat_z = pd.concat(feat_z, ignore_index=True)

    pca_weights = obf_transfer_loadings.set_index("axis")[TRANSFER_FEATURES]
    mri_feat = mri_feat.merge(mri_feat_z, on=["dataset", "subject"], suffixes=("", "_z"))
    mri_feat["obf_transfer_pc1"] = mri_feat[[f"{f}_z" for f in TRANSFER_FEATURES]].to_numpy(dtype=float) @ pca_weights.loc["obf_transfer_pc1", TRANSFER_FEATURES].to_numpy(dtype=float)
    mri_feat["obf_transfer_pc2"] = mri_feat[[f"{f}_z" for f in TRANSFER_FEATURES]].to_numpy(dtype=float) @ pca_weights.loc["obf_transfer_pc2", TRANSFER_FEATURES].to_numpy(dtype=float)
    mri_feat["obf_scz_vs_control_axis"] = project_linear_axis(mri_feat, TRANSFER_FEATURES, weights_scz, intercept_scz, "obf_scz_vs_control_axis")
    mri_feat["obf_clinical_vs_control_axis"] = project_linear_axis(mri_feat, TRANSFER_FEATURES, weights_clin, intercept_clin, "obf_clinical_vs_control_axis")

    # Save feature and score tables.
    obf_loadings = pd.concat(
        [
            obf_full_loadings.assign(axis_family="obf_full_pca"),
            obf_transfer_loadings.assign(axis_family="obf_transfer_pca"),
        ],
        ignore_index=True,
    )
    supervised_weights = pd.concat([obf_scz_weights, obf_clin_weights], ignore_index=True)
    obf_axes.to_csv(OUT / "obf_clinical_axis_subject_scores.csv", index=False)
    obf_loadings.to_csv(OUT / "obf_clinical_axis_pca_loadings.csv", index=False)
    supervised_weights.to_csv(OUT / "obf_clinical_axis_supervised_weights.csv", index=False)
    mri_feat.to_csv(OUT / "obf_clinical_axis_projected_features_npj_ds.csv", index=False)

    # OBF axis separation stats.
    axis_cols = [c for c in obf_axes.columns if c not in {"cohort", "subject"}]
    obf_sep_rows = []
    for axis in axis_cols:
        groups = [obf_axes.loc[obf_axes["cohort"] == cohort, axis].dropna() for cohort in GROUP_ORDER]
        if min(len(g) for g in groups) < 2:
            continue
        f_stat, p_value = f_oneway(*groups)
        means = obf_axes.groupby("cohort")[axis].mean().to_dict()
        obf_sep_rows.append(
            {
                "axis": axis,
                "f_stat": float(f_stat),
                "p_value": float(p_value),
                "eta_squared": eta_squared(groups),
                **{f"{cohort}_mean": float(means.get(cohort, np.nan)) for cohort in GROUP_ORDER},
            }
        )
    obf_sep = pd.DataFrame(obf_sep_rows).sort_values("p_value").reset_index(drop=True)
    if not obf_sep.empty:
        obf_sep["q_value_bh"] = bh_fdr(obf_sep["p_value"].tolist())
    obf_sep.to_csv(OUT / "obf_clinical_axis_obf_group_separation.csv", index=False)

    # Brain merges and global models.
    roi_brain = pd.read_csv(ROI_BRAIN)
    hyp = pd.read_csv(HYPOTHESIS_SCORES)
    brain_merge = global_brain.merge(
        mri_feat[["dataset", "subject"] + TRANSFER_FEATURES + ["obf_transfer_pc1", "obf_transfer_pc2", "obf_scz_vs_control_axis", "obf_clinical_vs_control_axis"]],
        on=["dataset", "subject"],
        how="left",
    ).merge(
        hyp[["dataset", "subject", "activation_score", "relative_amplitude"]],
        on=["dataset", "subject"],
        how="left",
    )
    brain_merge.to_csv(OUT / "obf_clinical_axis_projected_npj_ds_brain_merged.csv", index=False)

    score_list = ["obf_transfer_pc1", "obf_transfer_pc2", "obf_scz_vs_control_axis", "obf_clinical_vs_control_axis"]
    global_rows = []
    joint_rows = []
    for score in score_list:
        for dataset_mode in ["npj", "ds006131", "pooled"]:
            sub = brain_merge if dataset_mode == "pooled" else brain_merge[brain_merge["dataset"] == dataset_mode]
            for metric in GLOBAL_METRICS:
                row = {"score": score, "dataset_mode": dataset_mode, "brain_metric": metric}
                row.update(fit_global_model(sub, metric, score, pooled=(dataset_mode == "pooled")))
                global_rows.append(row)
        for metric in GLOBAL_METRICS:
            row = {"score": score, "brain_metric": metric}
            row.update(fit_joint_global_model(brain_merge, metric, score))
            joint_rows.append(row)
    global_res = pd.DataFrame(global_rows)
    if not global_res.empty:
        global_res["q_value_bh"] = np.nan
        for (score, dataset_mode), idx in global_res.groupby(["score", "dataset_mode"]).groups.items():
            pvals = global_res.loc[idx, "p_score"].tolist()
            global_res.loc[idx, "q_value_bh"] = bh_fdr(pvals)
    global_res.to_csv(OUT / "obf_clinical_axis_global_brain_results.csv", index=False)

    joint_res = pd.DataFrame(joint_rows)
    if not joint_res.empty:
        joint_res["q_value_bh"] = np.nan
        for score, idx in joint_res.groupby("score").groups.items():
            joint_res.loc[idx, "q_value_bh"] = bh_fdr(joint_res.loc[idx, "p_score"].tolist())
    joint_res.to_csv(OUT / "obf_clinical_axis_joint_global_models.csv", index=False)

    # ROI GrayVol.
    roi_merge = roi_brain.drop(columns=[c for c in TRANSFER_FEATURES if c in roi_brain.columns], errors="ignore").merge(
        mri_feat[["dataset", "subject"] + TRANSFER_FEATURES + score_list],
        on=["dataset", "subject"],
        how="left",
    )
    roi_merge = roi_merge.merge(
        hyp[["dataset", "subject", "activation_score", "relative_amplitude"]],
        on=["dataset", "subject"],
        how="left",
    )
    roi_merge.to_csv(OUT / "obf_clinical_axis_roi_grayvol_merged.csv", index=False)

    roi_blocks = []
    for score in score_list:
        for mode in ["npj", "ds006131", "pooled"]:
            roi_blocks.append(fit_roi_grayvol_models(roi_merge, score, mode))
    roi_res = pd.concat(roi_blocks, ignore_index=True)
    roi_res.to_csv(OUT / "obf_clinical_axis_roi_grayvol_results.csv", index=False)
    roi_res[roi_res["q_value_bh"] < 0.05].to_csv(OUT / "obf_clinical_axis_roi_grayvol_fdr_sig.csv", index=False)

    roi_joint_blocks = [fit_roi_grayvol_joint_models(roi_merge, score) for score in score_list]
    roi_joint = pd.concat(roi_joint_blocks, ignore_index=True)
    roi_joint.to_csv(OUT / "obf_clinical_axis_roi_grayvol_joint_pooled_results.csv", index=False)
    roi_joint[roi_joint["q_value_bh"] < 0.05].to_csv(OUT / "obf_clinical_axis_roi_grayvol_joint_pooled_fdr_sig.csv", index=False)

    # Report.
    lines = []
    lines.append("OBF clinical axis transfer to NPJ + ds006131")
    lines.append("")
    lines.append("Feature sets:")
    lines.append(f"  OBF full PCA features: {', '.join(FULL_FEATURES)}")
    lines.append(f"  Transferable MRI projection features: {', '.join(TRANSFER_FEATURES)}")
    lines.append("  transition_rate omitted from MRI projection because the OBF active_binary > 0 definition does not transport cleanly to accelerometer-variance data.")
    lines.append("")
    lines.append("OBF PCA loadings (transferable axis):")
    for axis in ["obf_transfer_pc1", "obf_transfer_pc2"]:
        row = obf_transfer_loadings.set_index("axis").loc[axis]
        lines.append(f"  {axis}: explained_variance_ratio={row['explained_variance_ratio']:.3f}")
        for feat in TRANSFER_FEATURES:
            lines.append(f"    {feat}: {row[feat]:+.3f}")
    lines.append("")
    if not obf_sep.empty:
        lines.append("OBF group separation on derived axes:")
        for _, r in obf_sep.iterrows():
            lines.append(f"  {r['axis']}: F={r['f_stat']:.3f}, p={r['p_value']:.4g}, eta^2={r['eta_squared']:.3f}, q={r['q_value_bh']:.4g}")
    lines.append("")
    lines.append("Top pooled global brain results:")
    pooled_top = global_res[global_res["dataset_mode"] == "pooled"].sort_values("p_score").head(12)
    for _, r in pooled_top.iterrows():
        lines.append(
            f"  {r['score']} -> {r['brain_metric']}: beta={r['beta_score']:+.3f}, p={r['p_score']:.4g}, q={r['q_value_bh']:.4g}, n={int(r['n'])}, r2={r['r2']:.3f}"
        )
    lines.append("")
    lines.append("Top pooled joint models (+RA + activation_score):")
    joint_top = joint_res.sort_values("p_score").head(12)
    for _, r in joint_top.iterrows():
        lines.append(
            f"  {r['score']} -> {r['brain_metric']}: beta_score={r['beta_score']:+.3f}, p_score={r['p_score']:.4g}, beta_ra={r['beta_ra']:+.3f}, p_ra={r['p_ra']:.4g}, beta_activation={r['beta_activation']:+.3f}, p_activation={r['p_activation']:.4g}, q={r['q_value_bh']:.4g}"
        )
    lines.append("")
    lines.append("Top pooled ROI GrayVol results:")
    pooled_roi_top = roi_res[roi_res["dataset_mode"] == "pooled"].sort_values("p_score").head(20)
    for _, r in pooled_roi_top.iterrows():
        lines.append(
            f"  {r['score']} -> {r['roi']}: beta={r['beta_score']:+.3f}, p={r['p_score']:.4g}, q={r['q_value_bh']:.4g}, n={int(r['n'])}"
        )
    lines.append("")
    lines.append("Top pooled ROI GrayVol joint models (+RA + activation_score):")
    joint_roi_top = roi_joint.sort_values("p_score").head(20)
    for _, r in joint_roi_top.iterrows():
        lines.append(
            f"  {r['score']} -> {r['roi']}: beta_score={r['beta_score']:+.3f}, p_score={r['p_score']:.4g}, beta_ra={r['beta_ra']:+.3f}, p_ra={r['p_ra']:.4g}, beta_activation={r['beta_activation']:+.3f}, p_activation={r['p_activation']:.4g}, q={r['q_value_bh']:.4g}"
        )
    (OUT / "obf_clinical_axis_transfer_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
