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
SCORES = OUT_DIR / "hypothesis_projected_scores_npj_ds.csv"

SCREENS = [
    ("relative_amplitude", "MeanCurv"),
    ("nh_pc2", "MeanCurv"),
    ("activation_score", "ThickAvg"),
    ("nh_pc1", "ThickAvg"),
]


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return pd.Series(np.nan, index=s.index, dtype=float)
    return (s - s.mean()) / sd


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
            and (c.endswith("__ThickAvg") or c.endswith("__MeanCurv"))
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
    return df[["dataset", "subject", *expected_cols]]


def fit_model(df: pd.DataFrame, score_col: str, roi_col: str) -> dict[str, object]:
    sub = df[["dataset", "age", "male", score_col, roi_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    if n < 20 or sub[score_col].nunique() < 2 or sub[roi_col].nunique() < 2:
        return {"score": score_col, "roi": roi_col, "n": n}

    sub["score_z"] = np.nan
    sub["roi_z"] = np.nan
    sub["age_z"] = np.nan
    for dataset, idx in sub.groupby("dataset").groups.items():
        sub.loc[idx, "score_z"] = zscore(sub.loc[idx, score_col])
        sub.loc[idx, "roi_z"] = zscore(sub.loc[idx, roi_col])
        sub.loc[idx, "age_z"] = zscore(sub.loc[idx, "age"])
    sub = sub.dropna().copy()
    if len(sub) < 20:
        return {"score": score_col, "roi": roi_col, "n": len(sub)}

    X = pd.DataFrame(
        {
            "score_z": pd.to_numeric(sub["score_z"], errors="coerce").astype(float),
            "age_z": pd.to_numeric(sub["age_z"], errors="coerce").astype(float),
            "male": pd.to_numeric(sub["male"], errors="coerce").astype(float),
            "dataset_ds006131": (sub["dataset"] == "ds006131").astype(float),
        }
    )
    X = sm.add_constant(X, has_constant="add")
    y = sub["roi_z"].astype(float)
    fit = sm.OLS(y, X).fit()
    family = roi_col.split("__")[-1]
    return {
        "score": score_col,
        "roi": roi_col,
        "metric_family": family,
        "n": int(len(sub)),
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
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    brain = pd.read_csv(GLOBAL_BRAIN)
    scores = pd.read_csv(SCORES)
    merged_globals = brain.merge(scores, on=["dataset", "subject"], how="inner")

    score_corr = []
    for dataset_name in ["npj", "ds006131", "pooled"]:
        sub = merged_globals if dataset_name == "pooled" else merged_globals[merged_globals["dataset"] == dataset_name]
        corr = sub[["relative_amplitude", "nh_pc2", "activation_score", "nh_pc1", "obf_psy_axis"]].corr()
        corr.insert(0, "row", corr.index)
        corr.insert(0, "dataset", dataset_name)
        score_corr.append(corr.reset_index(drop=True))
    pd.concat(score_corr, ignore_index=True).to_csv(OUT_DIR / "hypothesis_score_correlation_matrices.csv", index=False)

    npj_rois = load_npj_rois()
    roi_cols = [c for c in npj_rois.columns if c not in {"dataset", "subject"}]
    ds_rois = load_ds_rois(roi_cols)
    roi_df = pd.concat([npj_rois, ds_rois], ignore_index=True)
    merged = merged_globals.merge(roi_df, on=["dataset", "subject"], how="inner")
    merged.to_csv(OUT_DIR / "refined_hypothesis_roi_merged.csv", index=False)

    rows = []
    for score_col, family in SCREENS:
        target_cols = [c for c in roi_cols if c.endswith(f"__{family}")]
        for roi_col in target_cols:
            rows.append(fit_model(merged, score_col, roi_col))
    results = pd.DataFrame(rows)
    results["q_value_bh"] = np.nan
    for score_col, family in SCREENS:
        mask = (results["score"] == score_col) & (results["metric_family"] == family)
        p = pd.to_numeric(results.loc[mask, "p_score"], errors="coerce")
        good = p.notna()
        if good.any():
            q = multipletests(p.loc[good], method="fdr_bh")[1]
            results.loc[p.loc[good].index, "q_value_bh"] = q
    results = results.sort_values(["score", "metric_family", "q_value_bh", "p_score", "roi"], na_position="last").reset_index(drop=True)
    results.to_csv(OUT_DIR / "refined_hypothesis_roi_followup_results.csv", index=False)

    lines = []
    lines.append("Refined ROI follow-up after integrated hypothesis search")
    lines.append("")
    for score_col, family in SCREENS:
        sub = results[(results["score"] == score_col) & (results["metric_family"] == family)].dropna(subset=["p_score"]).sort_values(["q_value_bh", "p_score"])
        sig_n = int((sub["q_value_bh"] < 0.05).sum())
        lines.append(f"{score_col} -> {family}: FDR-significant={sig_n}")
        for _, row in sub.head(8).iterrows():
            lines.append(
                f"  {row['roi']} | beta={row['beta_score_z']:+.3f} | p={row['p_score']:.4g} | q={row['q_value_bh']:.4g}"
            )
        lines.append("")
    report_path = OUT_DIR / "refined_hypothesis_roi_followup_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
