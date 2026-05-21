from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


BASE = Path(r"C:\shared\acc")
OUT = BASE / "cross_dataset_results"

ROI_MERGED = OUT / "pooled_core_features_vs_roi_pial68_merged.csv"
FEATURES_MERGED = OUT / "nhanes_phenotypes_applied_to_npj_ds_brain_merged.csv"

OUT_RESULTS = OUT / "clinical_like_features_vs_roi_grayvol_results.csv"
OUT_SIG = OUT / "clinical_like_features_vs_roi_grayvol_fdr_sig.csv"
OUT_REPORT = OUT / "clinical_like_features_vs_roi_grayvol_report.txt"


FEATURES = [
    "active_hour_value",
    "active_quiet_amplitude",
    "m10_mean",
    "daytime_mean",
    "nighttime_mean",
    "quietest_hour_value",
    "relative_amplitude",
    "l5_mean",
    "day_night_ratio",
    "hourly_entropy",
]


def bh_fdr(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = np.array(p_values, dtype=float)[order]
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


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def fit(df: pd.DataFrame, y: str, x: str, pooled: bool):
    sub = df.copy()
    if pooled:
        sub[f"{y}_z"] = sub.groupby("dataset")[y].transform(zscore)
        sub[f"{x}_z"] = sub.groupby("dataset")[x].transform(zscore)
        sub["age_z"] = sub.groupby("dataset")["age"].transform(zscore)
        if "male" not in sub.columns or sub["male"].isna().all():
            sub["male"] = np.where(sub["sex"] == "M", 1.0, 0.0)
        sub["dataset_ds006131"] = (sub["dataset"] == "ds006131").astype(float)
        cols = [f"{y}_z", f"{x}_z", "age_z", "male", "dataset_ds006131"]
        sub = sub[cols].dropna()
        X = sm.add_constant(sub[[f"{x}_z", "age_z", "male", "dataset_ds006131"]], has_constant="add")
        model = sm.OLS(sub[f"{y}_z"], X).fit()
        return model, len(sub), f"{x}_z"
    else:
        if "male" not in sub.columns or sub["male"].isna().all():
            sub["male"] = np.where(sub["sex"] == "M", 1.0, 0.0)
        cols = [y, x, "age", "male"]
        sub = sub[cols].dropna()
        X = sm.add_constant(sub[[x, "age", "male"]], has_constant="add")
        model = sm.OLS(sub[y], X).fit()
        return model, len(sub), x


def main():
    roi_df = pd.read_csv(ROI_MERGED)
    feat_df = pd.read_csv(FEATURES_MERGED)
    merge_cols = ["dataset", "subject"] + [c for c in FEATURES if c in feat_df.columns]
    df = roi_df.drop(columns=[c for c in FEATURES if c in roi_df.columns], errors="ignore").merge(
        feat_df[merge_cols], on=["dataset", "subject"], how="left"
    )

    roi_cols = [c for c in df.columns if c.endswith("__GrayVol")]
    rows = []
    for dataset_mode in ["npj", "ds006131", "pooled"]:
        dsub = df.copy() if dataset_mode == "pooled" else df[df["dataset"] == dataset_mode].copy()
        for feature in FEATURES:
            if feature not in dsub.columns:
                continue
            block_rows = []
            for roi in roi_cols:
                model, n, key = fit(dsub, roi, feature, pooled=(dataset_mode == "pooled"))
                block_rows.append({
                    "dataset_mode": dataset_mode,
                    "feature": feature,
                    "roi": roi,
                    "n": n,
                    "beta_feature": float(model.params[key]),
                    "p_feature": float(model.pvalues[key]),
                    "t_feature": float(model.tvalues[key]),
                    "beta_age": float(model.params[[c for c in model.params.index if c.startswith('age')][0]]),
                    "p_age": float(model.pvalues[[c for c in model.pvalues.index if c.startswith('age')][0]]),
                    "r2": float(getattr(model, "rsquared", np.nan)),
                })
            block = pd.DataFrame(block_rows).sort_values("p_feature").reset_index(drop=True)
            block["q_value_bh"] = bh_fdr(block["p_feature"].tolist())
            rows.append(block)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(OUT_RESULTS, index=False)
    sig = res[res["q_value_bh"] < 0.05].copy()
    sig.to_csv(OUT_SIG, index=False)

    lines = []
    lines.append("Clinical-like ACC features vs cortical ROI GrayVol")
    lines.append("")
    lines.append("Features tested (available in both MRI cohorts):")
    for f in FEATURES:
        lines.append(f"  - {f}")
    lines.append("")
    lines.append("Unavailable clinically interesting features for this cross-dataset ROI-gray analysis:")
    for f in ["daily_total_cv", "daily_mean_cv", "transition_rate", "pct_zero", "lag24_autocorr", "interdaily_stability", "active_value_consistency", "quiet_value_consistency"]:
        lines.append(f"  - {f}")
    lines.append("")
    for mode in ["npj", "ds006131", "pooled"]:
        sub = res[res["dataset_mode"] == mode]
        lines.append(f"{mode}:")
        sig_sub = sub[sub["q_value_bh"] < 0.05]
        lines.append(f"  FDR-significant GrayVol ROI hits: {len(sig_sub)}")
        top = sub.sort_values("q_value_bh").head(12)
        for _, r in top.iterrows():
            lines.append(
                f"  {r['feature']} -> {r['roi']}: beta={r['beta_feature']:+.3f}, p={r['p_feature']:.4g}, q={r['q_value_bh']:.4g}"
            )
        lines.append("")
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
