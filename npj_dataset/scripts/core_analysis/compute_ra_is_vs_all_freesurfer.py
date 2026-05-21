from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:/shared/smartwatch_data")
PROCESSED = BASE / "processed"
RESULTS2 = BASE / "results2"

CURVE_PATH = RESULTS2 / "all_subjects_15min_meanxyz_curves_6x10.csv"
BRAIN_PATH = RESULTS2 / "all_freesurfer_numeric_features_by_subject.csv"

OUT_METRICS = RESULTS2 / "ra_is_by_subject.csv"
OUT_LONG = RESULTS2 / "ra_is_vs_all_freesurfer_long.csv"
OUT_Q005 = RESULTS2 / "fdr_significant_ra_is_vs_all_freesurfer_q_lt_0p05.csv"
OUT_Q01 = RESULTS2 / "fdr_significant_ra_is_vs_all_freesurfer_q_lt_0p1.csv"
OUT_SUMMARY = RESULTS2 / "ra_is_vs_all_freesurfer_summary.txt"

P_BINS = 96


def compute_recording_level_acc_std(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(
        parquet_path,
        columns=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"],
    )
    for c in ["file_epoch_s", "acc_x", "acc_y", "acc_z"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["csv_index", "file_epoch_s", "mean_xyz_std"])

    g = df.groupby("csv_index", sort=False)
    rec = g.agg(
        file_epoch_s=("file_epoch_s", "first"),
        acc_x_std=("acc_x", "std"),
        acc_y_std=("acc_y", "std"),
        acc_z_std=("acc_z", "std"),
    ).reset_index()
    rec["mean_xyz_std"] = rec[["acc_x_std", "acc_y_std", "acc_z_std"]].mean(axis=1)
    rec = rec.replace([np.inf, -np.inf], np.nan).dropna(subset=["file_epoch_s", "mean_xyz_std"])
    return rec[["csv_index", "file_epoch_s", "mean_xyz_std"]]


def compute_subject_is(subject: str) -> float:
    parquet_path = PROCESSED / f"{subject}_raw_watch.parquet"
    if not parquet_path.exists():
        return np.nan
    rec = compute_recording_level_acc_std(parquet_path)
    if rec.empty:
        return np.nan

    dt = pd.to_datetime(rec["file_epoch_s"], unit="s", utc=True).dt.tz_convert("America/Toronto")
    rec["date"] = dt.dt.date.astype(str)
    rec["bin15"] = dt.dt.hour * 4 + (dt.dt.minute // 15)

    seq = (
        rec.groupby(["date", "bin15"], as_index=False)["mean_xyz_std"]
        .mean()
        .sort_values(["date", "bin15"])
        .reset_index(drop=True)
    )
    if seq.empty or len(seq) < P_BINS:
        return np.nan

    x = seq["mean_xyz_std"].to_numpy(dtype=float)
    x_bar = x.mean()
    denom = np.sum((x - x_bar) ** 2)
    if not np.isfinite(denom) or denom <= 0:
        return np.nan

    hourly_means = seq.groupby("bin15")["mean_xyz_std"].mean().reindex(range(P_BINS))
    if hourly_means.isna().any():
        return np.nan
    num = len(x) * np.sum((hourly_means.to_numpy(dtype=float) - x_bar) ** 2)
    return float(num / (P_BINS * denom))


def compute_subject_ra(curve_sub: pd.DataFrame) -> tuple[float, float, float]:
    arr = (
        curve_sub.sort_values("bin15")["mean_acc_xyz_std"]
        .to_numpy(dtype=float)
    )
    if len(arr) != P_BINS or not np.isfinite(arr).all():
        return np.nan, np.nan, np.nan

    # Circular windows
    ext = np.concatenate([arr, arr])
    l5_bins = 20
    m10_bins = 40
    l5_vals = np.array([ext[i:i + l5_bins].mean() for i in range(P_BINS)])
    m10_vals = np.array([ext[i:i + m10_bins].mean() for i in range(P_BINS)])
    l5 = float(l5_vals.min())
    m10 = float(m10_vals.max())
    ra = float((m10 - l5) / (m10 + l5)) if (m10 + l5) > 0 else np.nan
    return ra, l5, m10


def main():
    curves = pd.read_csv(CURVE_PATH)
    brain = pd.read_csv(BRAIN_PATH)

    subjects = sorted(set(curves["subject"]).intersection(brain["subject"]))
    rows = []
    for subject in subjects:
        curve_sub = curves[curves["subject"] == subject].copy()
        ra, l5, m10 = compute_subject_ra(curve_sub)
        is_val = compute_subject_is(subject)
        rows.append(
            {
                "subject": subject,
                "relative_amplitude": ra,
                "l5_mean": l5,
                "m10_mean": m10,
                "interdaily_stability": is_val,
            }
        )

    metrics = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    metrics.to_csv(OUT_METRICS, index=False)

    merged = metrics.merge(brain, on="subject", how="inner")
    brain_cols = [c for c in brain.columns if c != "subject"]
    metric_cols = ["relative_amplitude", "interdaily_stability"]

    out_rows = []
    for metric in metric_cols:
        x = pd.to_numeric(merged[metric], errors="coerce")
        for brain_col in brain_cols:
            y = pd.to_numeric(merged[brain_col], errors="coerce")
            sub = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
            n = len(sub)
            if n < 10 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
                continue
            r, p = pearsonr(sub["x"], sub["y"])
            if not (np.isfinite(r) and np.isfinite(p)):
                continue
            out_rows.append(
                {
                    "metric": metric,
                    "brain_feature": brain_col,
                    "n": n,
                    "r": float(r),
                    "p": float(p),
                }
            )

    long_df = pd.DataFrame(out_rows).sort_values(["metric", "p", "brain_feature"]).reset_index(drop=True)
    long_df["q"] = np.nan
    for metric in metric_cols:
        mask = long_df["metric"] == metric
        if mask.any():
            long_df.loc[mask, "q"] = multipletests(long_df.loc[mask, "p"], method="fdr_bh")[1]
    long_df.to_csv(OUT_LONG, index=False)
    long_df[long_df["q"] < 0.05].to_csv(OUT_Q005, index=False)
    long_df[long_df["q"] < 0.1].to_csv(OUT_Q01, index=False)

    lines = [
        "Relative amplitude and interdaily stability vs all FreeSurfer features",
        f"N subjects with RA/IS metrics: {metrics['subject'].nunique()}",
        "",
    ]
    for metric in metric_cols:
        sub = long_df[long_df["metric"] == metric].copy()
        lines.extend(
            [
                f"{metric}_tests,{len(sub)}",
                f"{metric}_q_lt_0p05,{int((sub['q'] < 0.05).sum())}",
                f"{metric}_q_lt_0p1,{int((sub['q'] < 0.1).sum())}",
                f"{metric}_top_hits:",
            ]
        )
        for _, row in sub.nsmallest(15, "p").iterrows():
            lines.append(
                f"  {row['brain_feature']} | r={row['r']:.3f} | p={row['p']:.4g} | q={row['q']:.4g} | n={int(row['n'])}"
            )
        lines.append("")
    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
