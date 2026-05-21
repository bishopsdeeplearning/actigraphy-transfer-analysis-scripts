from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


BASE = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE / "processed"
RESULTS_DIR = BASE / "results2"
QUIET_HOUR_CSV = RESULTS_DIR / "quietest_hour_microstructure_by_subject.csv"
FS_CSV = RESULTS_DIR / "all_freesurfer_numeric_features_by_subject.csv"
TZ = "America/Toronto"

STILL_THR = 0.04

METRIC_COLS = [
    "still_run_max_fraction_abs",
    "still_fraction_abs",
    "dyn_mag_mean",
    "dyn_mag_median",
    "dyn_mag_q90",
    "dyn_mag_iqr",
    "still_transition_rate_abs",
    "dyn_jerk_rms",
    "dyn_mag_lag1_autocorr",
    "burst_frac_3mad",
]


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


def dynamic_magnitude(acc: np.ndarray) -> np.ndarray:
    centered = acc - np.mean(acc, axis=0, keepdims=True)
    return np.linalg.norm(centered, axis=1)


def lag1_autocorr(x: np.ndarray) -> float:
    if len(x) < 3:
        return np.nan
    x0 = x[:-1] - np.mean(x[:-1])
    x1 = x[1:] - np.mean(x[1:])
    denom = np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1))
    if denom <= 0:
        return np.nan
    return float(np.sum(x0 * x1) / denom)


def longest_run_fraction(flags: np.ndarray) -> float:
    if len(flags) == 0:
        return np.nan
    best = 0
    cur = 0
    for flag in flags:
        if flag:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return float(best / len(flags))


def recording_metrics(df: pd.DataFrame) -> dict[str, float] | None:
    acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float)
    acc = acc[np.isfinite(acc).all(axis=1)]
    if len(acc) < 16:
        return None

    dm = dynamic_magnitude(acc)
    if len(dm) < 16:
        return None
    jerk = np.diff(dm)

    still = dm <= STILL_THR
    still_transition_rate = float(np.mean(still[1:] != still[:-1])) if len(still) > 1 else np.nan

    med = float(np.median(dm))
    mad = float(np.median(np.abs(dm - med)))
    if not np.isfinite(mad) or mad <= 1e-8:
        burst_frac_3mad = np.nan
    else:
        burst_frac_3mad = float(np.mean(dm > (med + 3.0 * mad)))

    return {
        "still_run_max_fraction_abs": longest_run_fraction(still),
        "still_fraction_abs": float(np.mean(still)),
        "dyn_mag_mean": float(np.mean(dm)),
        "dyn_mag_median": float(np.median(dm)),
        "dyn_mag_q90": float(np.quantile(dm, 0.90)),
        "dyn_mag_iqr": float(np.quantile(dm, 0.75) - np.quantile(dm, 0.25)),
        "still_transition_rate_abs": still_transition_rate,
        "dyn_jerk_rms": float(np.sqrt(np.mean(jerk * jerk))) if len(jerk) else np.nan,
        "dyn_mag_lag1_autocorr": lag1_autocorr(dm),
        "burst_frac_3mad": burst_frac_3mad,
    }


def subject_metrics(path: Path, quietest_hour: int) -> dict[str, float] | None:
    subject = path.stem.replace("_raw_watch", "")
    df = pd.read_parquet(path, columns=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"])
    if df.empty:
        return None

    ts = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(TZ)
    quiet_df = df[ts.dt.hour == int(quietest_hour)].copy()
    if quiet_df.empty:
        return None

    rec_rows = []
    for _, rec in quiet_df.groupby("csv_index", sort=False):
        feats = recording_metrics(rec)
        if feats is not None:
            rec_rows.append(feats)
    if not rec_rows:
        return None

    feat_df = pd.DataFrame(rec_rows)
    out = {
        "subject": subject,
        "quietest_hour": int(quietest_hour),
        "n_recordings_in_hour": int(len(feat_df)),
        "still_threshold_abs": STILL_THR,
    }
    for col in METRIC_COLS:
        out[col] = float(feat_df[col].mean())
    return out


def summarize_hits(corr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, sub in corr_df.groupby("acc_metric", sort=False):
        q05 = int((np.isfinite(sub["q"]) & (sub["q"] < 0.05)).sum())
        q10 = int((np.isfinite(sub["q"]) & (sub["q"] < 0.10)).sum())
        best = sub[np.isfinite(sub["p"])].sort_values(["q", "p", "abs_r"], ascending=[True, True, False]).head(1)
        if best.empty:
            rows.append({"acc_metric": metric, "hits_q_lt_0p05": q05, "hits_q_lt_0p1": q10})
            continue
        row = best.iloc[0]
        rows.append(
            {
                "acc_metric": metric,
                "hits_q_lt_0p05": q05,
                "hits_q_lt_0p1": q10,
                "best_brain_feature": row["brain_feature"],
                "best_r": row["r"],
                "best_p": row["p"],
                "best_q": row["q"],
            }
        )
    return pd.DataFrame(rows).sort_values(["hits_q_lt_0p05", "hits_q_lt_0p1", "best_p"], ascending=[False, False, True])


def main() -> None:
    quiet = pd.read_csv(QUIET_HOUR_CSV)[["subject", "quietest_hour"]].copy()
    subject_rows = []
    for row in quiet.itertuples(index=False):
        path = PROCESSED_DIR / f"{row.subject}_raw_watch.parquet"
        if not path.exists():
            continue
        out = subject_metrics(path, row.quietest_hour)
        if out is not None:
            subject_rows.append(out)

    subject_df = pd.DataFrame(subject_rows).sort_values("subject").reset_index(drop=True)
    out_subject = RESULTS_DIR / "quietest_hour_acc_defensible_metrics_by_subject.csv"
    subject_df.to_csv(out_subject, index=False)

    fs = pd.read_csv(FS_CSV)
    merged = subject_df.merge(fs, on="subject", how="inner")
    brain_cols = [c for c in fs.columns if c != "subject"]

    rows = []
    for metric in METRIC_COLS:
        y = pd.to_numeric(merged[metric], errors="coerce").to_numpy(dtype=float)
        for brain_col in brain_cols:
            x = pd.to_numeric(merged[brain_col], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            n = int(mask.sum())
            if n < 3:
                rows.append({"acc_metric": metric, "brain_feature": brain_col, "n": n, "r": np.nan, "p": np.nan})
                continue
            xx = x[mask]
            yy = y[mask]
            if np.std(xx) == 0 or np.std(yy) == 0:
                rows.append({"acc_metric": metric, "brain_feature": brain_col, "n": n, "r": np.nan, "p": np.nan})
                continue
            r, p = pearsonr(xx, yy)
            rows.append({"acc_metric": metric, "brain_feature": brain_col, "n": n, "r": float(r), "p": float(p)})

    corr_df = pd.DataFrame(rows)
    valid = np.isfinite(corr_df["p"].to_numpy(dtype=float))
    q = np.full(len(corr_df), np.nan, dtype=float)
    q[valid] = bh_fdr(corr_df.loc[valid, "p"].to_numpy(dtype=float))
    corr_df["q"] = q
    corr_df["abs_r"] = np.abs(corr_df["r"])
    corr_df = corr_df.sort_values(["q", "p", "abs_r"], ascending=[True, True, False]).reset_index(drop=True)

    out_long = RESULTS_DIR / "quietest_hour_acc_defensible_metrics_vs_all_freesurfer_long.csv"
    out_fdr05 = RESULTS_DIR / "quietest_hour_acc_defensible_metrics_vs_all_freesurfer_fdr_q_lt_0p05.csv"
    out_fdr10 = RESULTS_DIR / "quietest_hour_acc_defensible_metrics_vs_all_freesurfer_fdr_q_lt_0p1.csv"
    out_summary_csv = RESULTS_DIR / "quietest_hour_acc_defensible_metrics_hit_summary.csv"
    out_summary_txt = RESULTS_DIR / "quietest_hour_acc_defensible_metrics_vs_all_freesurfer_summary.txt"

    corr_df.to_csv(out_long, index=False)
    corr_df[np.isfinite(corr_df["q"]) & (corr_df["q"] < 0.05)].to_csv(out_fdr05, index=False)
    corr_df[np.isfinite(corr_df["q"]) & (corr_df["q"] < 0.10)].to_csv(out_fdr10, index=False)

    hit_summary = summarize_hits(corr_df)
    hit_summary.to_csv(out_summary_csv, index=False)

    top = corr_df[np.isfinite(corr_df["p"])].sort_values(["q", "p", "abs_r"], ascending=[True, True, False]).head(20)
    lines = [
        f"subjects_with_defensible_metrics: {len(subject_df)}",
        f"subjects_merged_with_brain: {len(merged)}",
        f"acc_metrics_tested: {len(METRIC_COLS)}",
        f"brain_features_tested: {len(brain_cols)}",
        f"total_tests: {len(METRIC_COLS) * len(brain_cols)}",
        f"fixed_still_threshold_abs_mps2: {STILL_THR}",
        f"hits_q_lt_0p05: {int((np.isfinite(corr_df['q']) & (corr_df['q'] < 0.05)).sum())}",
        f"hits_q_lt_0p1: {int((np.isfinite(corr_df['q']) & (corr_df['q'] < 0.10)).sum())}",
        f"outfile_subjects: {out_subject}",
        f"outfile_long: {out_long}",
        f"outfile_hit_summary: {out_summary_csv}",
        "metric_level_summary:",
    ]
    for row in hit_summary.itertuples(index=False):
        lines.append(
            f"{row.acc_metric}: q<0.05={int(row.hits_q_lt_0p05)}, q<0.1={int(row.hits_q_lt_0p1)}, "
            f"best={getattr(row, 'best_brain_feature', '')}, r={getattr(row, 'best_r', np.nan)}, "
            f"p={getattr(row, 'best_p', np.nan)}, q={getattr(row, 'best_q', np.nan)}"
        )
    lines.append("top_hits:")
    for row in top.itertuples(index=False):
        lines.append(
            f"{row.acc_metric} vs {row.brain_feature}: r={row.r:.4f}, p={row.p:.6g}, q={row.q:.6g}, n={int(row.n)}"
        )
    out_summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
