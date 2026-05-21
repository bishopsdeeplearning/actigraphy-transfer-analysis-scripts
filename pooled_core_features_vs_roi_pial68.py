from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

NPJ_NUMERIC = BASE / "npj_dataset" / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv"
DS_FS_DIR = BASE / "ds006131_T1_DWI_metadata" / "freesurfer_cbrain"
GLOBAL_BRAIN = OUT_DIR / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"
NPJ_FEATURES = OUT_DIR / "nhanes_phenotypes_applied_to_npj.csv"
DS_FEATURES = OUT_DIR / "nhanes_phenotypes_applied_to_ds006131.csv"

FEATURES = ["active_hour_value", "active_quiet_amplitude", "m10_mean", "daytime_mean"]
METRICS = ["ThickAvg", "GrayVol", "MeanCurv"]


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return pd.Series(np.nan, index=s.index, dtype=float)
    return (s - s.mean()) / sd


def bh(series: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=series.index, dtype=float)
    mask = series.notna()
    if mask.any():
        out.loc[mask] = multipletests(series.loc[mask], method="fdr_bh")[1]
    return out


def ds_base_subject(folder_name: str) -> str:
    m = re.match(r"^(sub-[A-Za-z0-9]+)-\d+$", folder_name)
    return m.group(1) if m else folder_name


def parse_pial_stats(path: Path, hemi_prefix: str) -> dict[str, float]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("# ColHeaders"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not find ROI table in {path}")

    out: dict[str, float] = {}
    for line in lines[header_idx + 1 :]:
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        roi = parts[0].strip()
        out[f"{hemi_prefix}_aparc_pial__{roi}__GrayVol"] = float(parts[3])
        out[f"{hemi_prefix}_aparc_pial__{roi}__ThickAvg"] = float(parts[4])
        out[f"{hemi_prefix}_aparc_pial__{roi}__MeanCurv"] = float(parts[6])
    return out


def load_npj_rois() -> pd.DataFrame:
    sample = pd.read_csv(NPJ_NUMERIC, nrows=1)
    roi_cols = sorted(
        [
            c
            for c in sample.columns
            if ("lh_aparc_pial__" in c or "rh_aparc_pial__" in c)
            and any(c.endswith(f"__{metric}") for metric in METRICS)
        ]
    )
    df = pd.read_csv(NPJ_NUMERIC, usecols=["subject", *roi_cols])
    df["dataset"] = "npj"
    return df


def load_ds_rois(expected_cols: list[str]) -> pd.DataFrame:
    rows = []
    for subdir in sorted([p for p in DS_FS_DIR.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        row = {"dataset": "ds006131", "subject": ds_base_subject(subdir.name)}
        row.update(parse_pial_stats(subdir / "stats" / "lh.aparc.pial.stats", "lh"))
        row.update(parse_pial_stats(subdir / "stats" / "rh.aparc.pial.stats", "rh"))
        rows.append(row)
    df = pd.DataFrame(rows)
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing ds ROI columns: {missing[:10]}")
    return df[["dataset", "subject", *expected_cols]]


def fit_model(df: pd.DataFrame, feature: str, roi_col: str) -> dict[str, object]:
    sub = df[["dataset", "age", "male", feature, roi_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    if n < 20 or sub[feature].nunique() < 2 or sub[roi_col].nunique() < 2:
        return {"feature": feature, "roi": roi_col, "n": n}

    sub["feature_z_within_dataset"] = np.nan
    sub["roi_z_within_dataset"] = np.nan
    sub["age_z_within_dataset"] = np.nan
    for dataset, idx in sub.groupby("dataset").groups.items():
        sub.loc[idx, "feature_z_within_dataset"] = zscore(sub.loc[idx, feature])
        sub.loc[idx, "roi_z_within_dataset"] = zscore(sub.loc[idx, roi_col])
        sub.loc[idx, "age_z_within_dataset"] = zscore(sub.loc[idx, "age"])

    work = sub.dropna(subset=["feature_z_within_dataset", "roi_z_within_dataset", "age_z_within_dataset", "male"]).copy()
    n = len(work)
    if n < 20 or work["feature_z_within_dataset"].nunique() < 2:
        return {"feature": feature, "roi": roi_col, "n": n}

    X = pd.DataFrame(
        {
            "feature_z": work["feature_z_within_dataset"].astype(float),
            "age_z": work["age_z_within_dataset"].astype(float),
            "male": pd.to_numeric(work["male"], errors="coerce").astype(float),
            "dataset_ds006131": (work["dataset"] == "ds006131").astype(float),
        }
    )
    X = sm.add_constant(X, has_constant="add")
    fit = sm.OLS(work["roi_z_within_dataset"].astype(float), X).fit()
    metric = roi_col.split("__")[-1]
    return {
        "feature": feature,
        "roi": roi_col,
        "metric_family": metric,
        "n": n,
        "beta_feature_z": float(fit.params["feature_z"]),
        "p_feature": float(fit.pvalues["feature_z"]),
        "t_feature": float(fit.tvalues["feature_z"]),
        "beta_age_z": float(fit.params["age_z"]),
        "p_age": float(fit.pvalues["age_z"]),
        "t_age": float(fit.tvalues["age_z"]),
        "beta_male": float(fit.params["male"]),
        "p_male": float(fit.pvalues["male"]),
        "t_male": float(fit.tvalues["male"]),
        "beta_dataset": float(fit.params["dataset_ds006131"]),
        "p_dataset": float(fit.pvalues["dataset_ds006131"]),
        "t_dataset": float(fit.tvalues["dataset_ds006131"]),
        "r2": float(fit.rsquared),
        "feature_stronger_than_age": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["age_z"])),
        "feature_stronger_than_sex": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["male"])),
        "feature_stronger_than_both": abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["age_z"])) and abs(float(fit.tvalues["feature_z"])) > abs(float(fit.tvalues["male"])),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    brain = pd.read_csv(GLOBAL_BRAIN)
    npj_feat = pd.read_csv(NPJ_FEATURES)[["dataset", "subject", *FEATURES]]
    ds_feat = pd.read_csv(DS_FEATURES)[["dataset", "subject", *FEATURES]]
    feature_df = pd.concat([npj_feat, ds_feat], ignore_index=True)

    npj_rois = load_npj_rois()
    roi_cols = [c for c in npj_rois.columns if c not in {"dataset", "subject"}]
    expected_n = 68 * len(METRICS)
    if len(roi_cols) != expected_n:
        raise ValueError(f"Expected {expected_n} ROI columns, found {len(roi_cols)}")
    ds_rois = load_ds_rois(roi_cols)
    roi_df = pd.concat([npj_rois, ds_rois], ignore_index=True)

    merged = brain.merge(feature_df, on=["dataset", "subject"], how="inner").merge(roi_df, on=["dataset", "subject"], how="inner")
    merged.to_csv(OUT_DIR / "pooled_core_features_vs_roi_pial68_merged.csv", index=False)

    rows = []
    for feature in FEATURES:
        for roi_col in roi_cols:
            rows.append(fit_model(merged, feature, roi_col))
    results = pd.DataFrame(rows)

    results["q_value_bh"] = np.nan
    for metric in METRICS:
        for feature in FEATURES:
            mask = (results["metric_family"] == metric) & (results["feature"] == feature)
            results.loc[mask, "q_value_bh"] = bh(pd.to_numeric(results.loc[mask, "p_feature"], errors="coerce")).to_numpy()
    results = results.sort_values(["metric_family", "feature", "q_value_bh", "p_feature", "roi"], na_position="last").reset_index(drop=True)
    results.to_csv(OUT_DIR / "pooled_core_features_vs_roi_pial68_results.csv", index=False)
    results[results["q_value_bh"] < 0.05].to_csv(OUT_DIR / "pooled_core_features_vs_roi_pial68_fdr_sig.csv", index=False)

    top_rows = []
    for metric in METRICS:
        for feature in FEATURES:
            sub = results[(results["metric_family"] == metric) & (results["feature"] == feature)].dropna(subset=["p_feature"]).sort_values(["q_value_bh", "p_feature"])
            top_rows.extend(sub.head(5).to_dict("records"))
    pd.DataFrame(top_rows).to_csv(OUT_DIR / "pooled_core_features_vs_roi_pial68_top_hits.csv", index=False)

    lines = []
    lines.append("Pooled core shared ACC features vs 68 pial cortical parcels")
    lines.append("Within-dataset z-scoring before pooling")
    lines.append("")
    for metric in METRICS:
        lines.append(metric)
        for feature in FEATURES:
            sub = results[(results["metric_family"] == metric) & (results["feature"] == feature)].dropna(subset=["p_feature"]).sort_values(["q_value_bh", "p_feature"])
            sig_n = int((sub["q_value_bh"] < 0.05).sum())
            lines.append(f"  {feature}: FDR-significant={sig_n}")
            for _, row in sub.head(3).iterrows():
                lines.append(
                    f"    {row['roi']} | beta={row['beta_feature_z']:.3f} | p={row['p_feature']:.4g} | q={row['q_value_bh']:.4g} | stronger_than_both={row['feature_stronger_than_both']}"
                )
        lines.append("")

    report_path = OUT_DIR / "pooled_core_features_vs_roi_pial68_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
