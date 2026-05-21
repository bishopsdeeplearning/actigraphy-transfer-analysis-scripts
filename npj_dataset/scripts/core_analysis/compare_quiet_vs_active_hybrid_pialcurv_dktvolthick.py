from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal


BASE = Path(__file__).resolve().parents[1]
RESULTS2 = BASE / "results2"

ACC_QUIET = RESULTS2 / "quietest_hour_acc_defensible_metrics_vs_all_freesurfer_long.csv"
ACC_ACTIVE = RESULTS2 / "most_active_hour_acc_defensible_metrics_vs_all_freesurfer_long.csv"
GRAV_QUIET = RESULTS2 / "canonical_quiet_inter_night_gravity_cortical_only_long.csv"
GRAV_ACTIVE = RESULTS2 / "most_active_hour_gravity_age_sex_cortical_only_long.csv"

OUT_LONG = RESULTS2 / "quiet_vs_active_hybrid_pialcurv_dktvolthick_long.csv"
OUT_MEASURE = RESULTS2 / "quiet_vs_active_hybrid_pialcurv_dktvolthick_measure_summary.csv"
OUT_TOP = RESULTS2 / "quiet_vs_active_hybrid_pialcurv_dktvolthick_top_hits.csv"
OUT_SUMMARY = RESULTS2 / "quiet_vs_active_hybrid_pialcurv_dktvolthick_summary.txt"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out


def keep_hybrid(df: pd.DataFrame, rcol: str) -> pd.DataFrame:
    out = df.copy()
    bf = out["brain_feature"].astype(str)
    keep_curv = bf.str.contains("aparc_pial") & bf.str.endswith("__MeanCurv")
    keep_other = bf.str.contains("aparc_DKTatlas") & bf.str.endswith(("__GrayVol", "__ThickAvg"))
    out = out[keep_curv | keep_other].copy()
    out["measure_family"] = out["brain_feature"].str.extract(r"__(GrayVol|ThickAvg|MeanCurv)$", expand=False)
    out["roi"] = out["brain_feature"].str.extract(r"^[lr]h_[^_]+(?:_[^_]+)?__(.*?)__(?:GrayVol|ThickAvg|MeanCurv)$", expand=False)
    out["effect_r"] = pd.to_numeric(out[rcol], errors="coerce")
    out["p"] = pd.to_numeric(out["p"], errors="coerce")
    out["abs_r"] = np.abs(out["effect_r"])
    return out


def add_local_q(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    valid = np.isfinite(df["p"].to_numpy(dtype=float))
    q = np.full(len(df), np.nan, dtype=float)
    if valid.any():
        q[valid] = bh_fdr(df.loc[valid, "p"].to_numpy(dtype=float))
    df["q_hybrid"] = q
    return df


def summarize_measure_families(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (analysis, measure), sub in df.groupby(["analysis", "measure_family"], sort=False):
        top = sub.sort_values(["q_hybrid", "p", "abs_r"], ascending=[True, True, False]).head(1)
        row = {
            "analysis": analysis,
            "measure_family": measure,
            "n_tests": len(sub),
            "hits_q_lt_0p05": int((sub["q_hybrid"] < 0.05).sum()),
            "hits_q_lt_0p1": int((sub["q_hybrid"] < 0.10).sum()),
            "mean_abs_r": float(sub["abs_r"].mean()),
            "median_abs_r": float(sub["abs_r"].median()),
            "p_lt_0p05_count": int((sub["p"] < 0.05).sum()),
        }
        if not top.empty:
            row["top_feature"] = top.iloc[0]["brain_feature"]
            row["top_r"] = float(top.iloc[0]["effect_r"])
            row["top_p"] = float(top.iloc[0]["p"])
            row["top_q"] = float(top.iloc[0]["q_hybrid"])
        rows.append(row)
    return pd.DataFrame(rows)


def measure_contrast_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for analysis, sub in df.groupby("analysis", sort=False):
        groups = []
        labels = []
        for measure in ["MeanCurv", "GrayVol", "ThickAvg"]:
            vals = sub.loc[sub["measure_family"] == measure, "abs_r"].dropna().to_numpy(dtype=float)
            groups.append(vals)
            labels.append(measure)
        stat, p = kruskal(*groups)
        means = {measure: float(sub.loc[sub["measure_family"] == measure, "abs_r"].mean()) for measure in labels}
        rows.append(
            {
                "analysis": analysis,
                "kruskal_stat": float(stat),
                "kruskal_p": float(p),
                "mean_abs_r_meancurv": means["MeanCurv"],
                "mean_abs_r_grayvol": means["GrayVol"],
                "mean_abs_r_thickavg": means["ThickAvg"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    analyses: list[pd.DataFrame] = []

    acc_quiet = keep_hybrid(pd.read_csv(ACC_QUIET), "r")
    acc_quiet = acc_quiet[acc_quiet["acc_metric"] == "still_run_max_fraction_abs"].copy()
    acc_quiet["analysis"] = "ACC quietest-hour still-run"
    analyses.append(add_local_q(acc_quiet))

    acc_active = keep_hybrid(pd.read_csv(ACC_ACTIVE), "r")
    acc_active = acc_active[acc_active["acc_metric"] == "still_run_max_fraction_abs"].copy()
    acc_active["analysis"] = "ACC most-active-hour still-run"
    analyses.append(add_local_q(acc_active))

    grav_quiet = keep_hybrid(pd.read_csv(GRAV_QUIET).rename(columns={"r": "effect_r_src"}), "effect_r_src")
    grav_quiet = grav_quiet[grav_quiet["night_metric"] == "qh_grav_instability_mean_nights"].copy()
    grav_quiet["analysis"] = "Gravity quiet inter-night instability"
    analyses.append(add_local_q(grav_quiet))

    grav_active = keep_hybrid(pd.read_csv(GRAV_ACTIVE).rename(columns={"partial_r": "effect_r_src"}), "effect_r_src")
    grav_active = grav_active[grav_active["micro_feature"] == "grav_orientation_instability"].copy()
    grav_active["analysis"] = "Gravity most-active-hour instability"
    analyses.append(add_local_q(grav_active))

    all_df = pd.concat(analyses, ignore_index=True)
    all_df.to_csv(OUT_LONG, index=False)

    measure_summary = summarize_measure_families(all_df)
    measure_summary.to_csv(OUT_MEASURE, index=False)
    contrast_summary = measure_contrast_tests(all_df)

    top_hits = (
        all_df.sort_values(["analysis", "q_hybrid", "p", "abs_r"], ascending=[True, True, True, False])
        .groupby("analysis", group_keys=False)
        .head(15)
        .reset_index(drop=True)
    )
    top_hits.to_csv(OUT_TOP, index=False)

    lines = [
        "Hybrid comparison: aparc_pial MeanCurv + DKT GrayVol/ThickAvg",
        "",
        "Per-analysis overall counts:",
    ]
    for analysis, sub in all_df.groupby("analysis", sort=False):
        lines.extend(
            [
                f"{analysis}:",
                f"  tests = {len(sub)}",
                f"  q<0.05 = {(sub['q_hybrid'] < 0.05).sum()}",
                f"  q<0.1 = {(sub['q_hybrid'] < 0.10).sum()}",
            ]
        )
    lines.append("")
    lines.append("Measure-family summaries:")
    for row in measure_summary.itertuples(index=False):
        lines.append(
            f"{row.analysis} | {row.measure_family}: hits q<0.05={row.hits_q_lt_0p05}, q<0.1={row.hits_q_lt_0p1}, "
            f"mean|r|={row.mean_abs_r:.3f}, median|r|={row.median_abs_r:.3f}, top={row.top_feature}, "
            f"top_r={row.top_r:.3f}, top_p={row.top_p:.3g}, top_q={row.top_q:.3g}"
        )
    lines.append("")
    lines.append("Between-measure contrasts (Kruskal on |r|):")
    for row in contrast_summary.itertuples(index=False):
        lines.append(
            f"{row.analysis}: p={row.kruskal_p:.3g}, mean|r| MeanCurv={row.mean_abs_r_meancurv:.3f}, "
            f"GrayVol={row.mean_abs_r_grayvol:.3f}, ThickAvg={row.mean_abs_r_thickavg:.3f}"
        )
    OUT_SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
