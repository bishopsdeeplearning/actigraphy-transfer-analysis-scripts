from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:/shared/smartwatch_data")
PROCESSED = BASE / "processed"
RESULTS2 = BASE / "results2"

QUIET_HOUR_PATH = RESULTS2 / "quietest_hour_microstructure_by_subject.csv"
BRAIN_PATH = RESULTS2 / "all_freesurfer_numeric_features_by_subject.csv"

OUT_NIGHTLY = RESULTS2 / "canonical_quiet_hour_nightly_metrics_long.csv"
OUT_SUBJECT = RESULTS2 / "canonical_quiet_hour_10_inter_night_metrics_by_subject.csv"
OUT_LONG = RESULTS2 / "canonical_quiet_hour_10_inter_night_metrics_vs_all_freesurfer_long.csv"
OUT_FDR = RESULTS2 / "fdr_significant_canonical_quiet_hour_10_inter_night_metrics_vs_all_freesurfer.csv"
OUT_SUMMARY = RESULTS2 / "canonical_quiet_hour_10_inter_night_metrics_vs_all_freesurfer_summary.txt"


FEATURES = [
    "qh_acc_std_mean_nights",
    "qh_acc_std_sd_nights",
    "qh_acc_std_cv_nights",
    "qh_acc_inactivity_mean_nights",
    "qh_acc_inactivity_sd_nights",
    "qh_acc_jerk_mean_nights",
    "qh_acc_jerk_sd_nights",
    "qh_grav_tilt_mean_nights",
    "qh_grav_tilt_sd_nights",
    "qh_grav_instability_mean_nights",
]


def compute_acc_xyz_std(acc):
    if acc.shape[0] < 3:
        return np.nan
    axis_std = np.std(acc, axis=0, ddof=1)
    if not np.isfinite(axis_std).all():
        return np.nan
    return float(np.mean(axis_std))


def acc_recording_metrics(acc):
    if acc.shape[0] < 4:
        return None
    mag = np.linalg.norm(acc, axis=1)
    if not np.isfinite(mag).all():
        return None
    acc_std = compute_acc_xyz_std(acc)
    quiet_thresh = np.quantile(mag, 0.25)
    inactivity = float(np.mean(mag <= quiet_thresh))
    dacc = np.diff(acc, axis=0)
    jerk_mag = np.linalg.norm(dacc, axis=1)
    jerk_rms = float(np.sqrt(np.mean(jerk_mag**2))) if len(jerk_mag) else np.nan
    return {
        "acc_std": acc_std,
        "acc_inactivity_fraction": inactivity,
        "acc_jerk_rms": jerk_rms,
    }


def gravity_recording_metrics(grav):
    if grav.shape[0] < 4:
        return None
    norms = np.linalg.norm(grav, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-8)
    if valid.sum() < 4:
        return None
    g = grav[valid]
    norms = norms[valid]
    u = g / norms[:, None]
    uz = np.clip(np.abs(u[:, 2]), 0, 1)
    tilt_deg = np.degrees(np.arccos(uz))
    dots = np.sum(u[1:] * u[:-1], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    ang = np.arccos(dots)
    return {
        "grav_tilt_mean_deg": float(np.mean(tilt_deg)),
        "grav_orientation_instability": float(np.mean(np.abs(ang))) if len(ang) else np.nan,
    }


def cv(mean, sd):
    if not np.isfinite(mean) or not np.isfinite(sd) or mean == 0:
        return np.nan
    return float(sd / mean)


def main():
    quiet = pd.read_csv(QUIET_HOUR_PATH)[["subject", "quietest_hour"]].copy()

    nightly_rows = []
    subject_rows = []

    for _, row in quiet.iterrows():
        subject = row["subject"]
        qh = int(row["quietest_hour"])
        parquet_path = PROCESSED / f"{subject}_raw_watch.parquet"
        if not parquet_path.exists():
            continue

        df = pd.read_parquet(
            parquet_path,
            columns=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z"],
        )
        if df.empty:
            continue

        df["file_epoch_s"] = pd.to_numeric(df["file_epoch_s"], errors="coerce")
        for col in ["acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["file_epoch_s"]).copy()
        if df.empty:
            continue

        dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert("America/Toronto")
        df["local_date"] = dt.dt.date.astype(str)
        df["hour"] = dt.dt.hour
        df = df[df["hour"] == qh].copy()
        if df.empty:
            continue

        rec_rows = []
        for csv_index, rec in df.groupby("csv_index", sort=False):
            acc = rec[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float)
            acc = acc[np.isfinite(acc).all(axis=1)]
            grav = rec[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float)
            grav = grav[np.isfinite(grav).all(axis=1)]
            accm = acc_recording_metrics(acc)
            gravm = gravity_recording_metrics(grav)
            if accm is None or gravm is None:
                continue
            out = {
                "subject": subject,
                "quietest_hour": qh,
                "local_date": rec["local_date"].iloc[0],
                "csv_index": int(csv_index),
            }
            out.update(accm)
            out.update(gravm)
            rec_rows.append(out)

        if not rec_rows:
            continue

        rec_df = pd.DataFrame(rec_rows)
        night_df = (
            rec_df.groupby(["subject", "quietest_hour", "local_date"], as_index=False)[
                ["acc_std", "acc_inactivity_fraction", "acc_jerk_rms", "grav_tilt_mean_deg", "grav_orientation_instability"]
            ]
            .mean()
        )
        nightly_rows.append(night_df)

        n_nights = len(night_df)
        acc_std_mean = float(night_df["acc_std"].mean())
        acc_std_sd = float(night_df["acc_std"].std(ddof=1)) if n_nights > 1 else np.nan
        acc_inact_mean = float(night_df["acc_inactivity_fraction"].mean())
        acc_inact_sd = (
            float(night_df["acc_inactivity_fraction"].std(ddof=1)) if n_nights > 1 else np.nan
        )
        acc_jerk_mean = float(night_df["acc_jerk_rms"].mean())
        acc_jerk_sd = float(night_df["acc_jerk_rms"].std(ddof=1)) if n_nights > 1 else np.nan
        grav_tilt_mean = float(night_df["grav_tilt_mean_deg"].mean())
        grav_tilt_sd = (
            float(night_df["grav_tilt_mean_deg"].std(ddof=1)) if n_nights > 1 else np.nan
        )
        grav_instab_mean = float(night_df["grav_orientation_instability"].mean())

        subject_rows.append(
            {
                "subject": subject,
                "quietest_hour": qh,
                "n_nights": n_nights,
                "qh_acc_std_mean_nights": acc_std_mean,
                "qh_acc_std_sd_nights": acc_std_sd,
                "qh_acc_std_cv_nights": cv(acc_std_mean, acc_std_sd),
                "qh_acc_inactivity_mean_nights": acc_inact_mean,
                "qh_acc_inactivity_sd_nights": acc_inact_sd,
                "qh_acc_jerk_mean_nights": acc_jerk_mean,
                "qh_acc_jerk_sd_nights": acc_jerk_sd,
                "qh_grav_tilt_mean_nights": grav_tilt_mean,
                "qh_grav_tilt_sd_nights": grav_tilt_sd,
                "qh_grav_instability_mean_nights": grav_instab_mean,
            }
        )

    nightly_df = pd.concat(nightly_rows, ignore_index=True)
    nightly_df.to_csv(OUT_NIGHTLY, index=False)

    subject_df = pd.DataFrame(subject_rows).sort_values("subject").reset_index(drop=True)
    subject_df.to_csv(OUT_SUBJECT, index=False)

    brain = pd.read_csv(BRAIN_PATH)
    merged = subject_df.merge(brain, on="subject", how="inner")
    brain_cols = [c for c in brain.columns if c != "subject"]

    rows = []
    for feat in FEATURES:
        for brain_col in brain_cols:
            sub = merged[[feat, brain_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sub) < 10:
                continue
            if sub[feat].nunique() < 2 or sub[brain_col].nunique() < 2:
                continue
            r, p = pearsonr(sub[feat], sub[brain_col])
            if not (np.isfinite(r) and np.isfinite(p)):
                continue
            rows.append(
                {
                    "night_metric": feat,
                    "brain_feature": brain_col,
                    "n": len(sub),
                    "r": float(r),
                    "p": float(p),
                }
            )

    long_df = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    long_df["q"] = multipletests(long_df["p"], method="fdr_bh")[1] if len(long_df) else []
    long_df.to_csv(OUT_LONG, index=False)

    sig = long_df[long_df["q"] < 0.05].copy()
    sig.to_csv(OUT_FDR, index=False)

    summary = [
        "Canonical quiet hour: 10 inter-night metrics vs all FreeSurfer features",
        f"N subjects with subject-level metrics: {subject_df['subject'].nunique()}",
        f"N nightly metrics: {len(FEATURES)}",
        f"N brain features: {len(brain_cols)}",
        f"N total tests: {len(long_df)}",
        f"N FDR-significant hits (q < 0.05): {len(sig)}",
        "",
        "Top 25 hits:",
    ]
    for _, row in long_df.head(25).iterrows():
        summary.append(
            f"- {row['night_metric']} vs {row['brain_feature']}: "
            f"r = {row['r']:.4f}, p = {row['p']:.4g}, q = {row['q']:.4g}, n = {int(row['n'])}"
        )
    OUT_SUMMARY.write_text("\n".join(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
