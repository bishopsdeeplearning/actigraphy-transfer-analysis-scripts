from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

NPJ_PARQUET_DIR = BASE / "npj_dataset" / "smartwatch_parquets"
DS_PARQUET_DIR = BASE / "ds006131_parquet"
DS_MANIFEST = DS_PARQUET_DIR / "ds006131_page_parquet_manifest.csv"
GLOBAL_BRAIN = OUT_DIR / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv"

P_BINS = 96
MIN_DS_VALID_DAYS = 10
NPJ_TZ = "America/Toronto"
BRAIN_METRICS = ["global_GrayVol", "gray_fraction", "global_ThickAvg", "global_MeanCurv"]
CIRCADIAN_METRICS = [
    "relative_amplitude",
    "l5_mean",
    "m10_mean",
    "amplitude",
    "mean_24h_activity",
    "peak_bin15",
    "trough_bin15",
]


def natural_key(text: str) -> list[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def compute_ra_from_curve(arr: np.ndarray) -> tuple[float, float, float]:
    if len(arr) != P_BINS or not np.isfinite(arr).all():
        return np.nan, np.nan, np.nan
    ext = np.concatenate([arr, arr])
    l5_bins = 20
    m10_bins = 40
    l5_vals = np.array([ext[i : i + l5_bins].mean() for i in range(P_BINS)], dtype=float)
    m10_vals = np.array([ext[i : i + m10_bins].mean() for i in range(P_BINS)], dtype=float)
    l5 = float(l5_vals.min())
    m10 = float(m10_vals.max())
    ra = float((m10 - l5) / (m10 + l5)) if (m10 + l5) > 0 else np.nan
    return ra, l5, m10


def summarize_curve(arr: np.ndarray) -> dict[str, float]:
    ra, l5, m10 = compute_ra_from_curve(arr)
    return {
        "relative_amplitude": ra,
        "l5_mean": l5,
        "m10_mean": m10,
        "amplitude": m10 - l5 if np.isfinite(m10) and np.isfinite(l5) else np.nan,
        "mean_24h_activity": float(np.nanmean(arr)) if np.isfinite(arr).all() else np.nan,
        "peak_bin15": float(np.argmax(arr)) if np.isfinite(arr).all() else np.nan,
        "trough_bin15": float(np.argmin(arr)) if np.isfinite(arr).all() else np.nan,
    }


def compute_npj_subject_curve_metrics(parquet_path: Path) -> dict[str, object]:
    subject = parquet_path.name.replace("_raw_watch.parquet", "")
    df = pd.read_parquet(
        parquet_path,
        columns=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"],
    )
    for col in ["file_epoch_s", "acc_x", "acc_y", "acc_z"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z"]).copy()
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
    rec["mean_acc_xyz_std"] = rec[["acc_x_std", "acc_y_std", "acc_z_std"]].mean(axis=1)
    rec = rec.replace([np.inf, -np.inf], np.nan).dropna(subset=["file_epoch_s", "mean_acc_xyz_std"]).copy()
    if rec.empty:
        return {"dataset": "npj", "subject": subject}

    dt = pd.to_datetime(rec["file_epoch_s"], unit="s", utc=True).dt.tz_convert(NPJ_TZ)
    rec["bin15"] = dt.dt.hour * 4 + (dt.dt.minute // 15)
    curve = rec.groupby("bin15")["mean_acc_xyz_std"].mean().reindex(range(P_BINS))
    valid_bins = int(curve.notna().sum())
    if valid_bins < P_BINS:
        return {
            "dataset": "npj",
            "subject": subject,
            "n_recording_chunks": int(len(rec)),
            "valid_curve_bins": valid_bins,
        }
    arr = curve.to_numpy(dtype=float)
    out = summarize_curve(arr)
    out.update(
        {
            "dataset": "npj",
            "subject": subject,
            "n_recording_chunks": int(len(rec)),
            "valid_curve_bins": valid_bins,
        }
    )
    return out


def compute_ds_subject_curve_metrics(parquet_path: Path, n_valid_days: float) -> dict[str, object]:
    subject = parquet_path.name.replace("_page_summary.parquet", "")
    df = pd.read_parquet(parquet_path, columns=["bin15", "mean_acc_xyz_std", "n_valid_hours", "local_date"])
    df["n_valid_hours"] = pd.to_numeric(df["n_valid_hours"], errors="coerce")
    df["mean_acc_xyz_std"] = pd.to_numeric(df["mean_acc_xyz_std"], errors="coerce")
    df = df[(df["n_valid_hours"] > 0) & np.isfinite(df["mean_acc_xyz_std"])].copy()
    if df.empty:
        return {"dataset": "ds006131", "subject": subject, "n_valid_days_gt0h": n_valid_days}

    curve = df.groupby("bin15")["mean_acc_xyz_std"].mean().reindex(range(P_BINS))
    valid_bins = int(curve.notna().sum())
    if valid_bins < P_BINS:
        return {
            "dataset": "ds006131",
            "subject": subject,
            "n_valid_days_gt0h": n_valid_days,
            "n_valid_dates": int(pd.Series(df["local_date"]).astype(str).nunique()),
            "valid_curve_bins": valid_bins,
        }
    arr = curve.to_numpy(dtype=float)
    out = summarize_curve(arr)
    out.update(
        {
            "dataset": "ds006131",
            "subject": subject,
            "n_valid_days_gt0h": float(n_valid_days),
            "n_valid_dates": int(pd.Series(df["local_date"]).astype(str).nunique()),
            "valid_curve_bins": valid_bins,
        }
    )
    return out


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return pd.Series(np.nan, index=s.index, dtype=float)
    return (s - s.mean()) / sd


def fit_model(df: pd.DataFrame, brain_metric: str, circadian_metric: str) -> dict[str, object]:
    sub = df[[brain_metric, "age", "male", circadian_metric]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    if n < 10 or sub[brain_metric].nunique() < 2 or sub["age"].nunique() < 2 or sub[circadian_metric].nunique() < 2:
        return {
            "brain_metric": brain_metric,
            "circadian_metric": circadian_metric,
            "n": n,
        }

    work = pd.DataFrame(
        {
            "y_z": zscore(sub[brain_metric]),
            "age_z": zscore(sub["age"]),
            "male": pd.to_numeric(sub["male"], errors="coerce"),
            "circ_z": zscore(sub[circadian_metric]),
        }
    ).dropna()
    n = len(work)
    if n < 10 or work["age_z"].nunique() < 2 or work["circ_z"].nunique() < 2 or work["male"].nunique() < 2:
        return {
            "brain_metric": brain_metric,
            "circadian_metric": circadian_metric,
            "n": n,
        }

    X = sm.add_constant(work[["age_z", "male", "circ_z"]], has_constant="add")
    fit = sm.OLS(work["y_z"], X).fit()

    t_age = float(fit.tvalues["age_z"])
    t_male = float(fit.tvalues["male"])
    t_circ = float(fit.tvalues["circ_z"])
    return {
        "brain_metric": brain_metric,
        "circadian_metric": circadian_metric,
        "n": n,
        "beta_age_z": float(fit.params["age_z"]),
        "p_age": float(fit.pvalues["age_z"]),
        "t_age": t_age,
        "beta_male": float(fit.params["male"]),
        "p_male": float(fit.pvalues["male"]),
        "t_male": t_male,
        "beta_circ_z": float(fit.params["circ_z"]),
        "p_circ": float(fit.pvalues["circ_z"]),
        "t_circ": t_circ,
        "r2": float(fit.rsquared),
        "circ_stronger_than_age": abs(t_circ) > abs(t_age),
        "circ_stronger_than_sex": abs(t_circ) > abs(t_male),
        "circ_stronger_than_both": abs(t_circ) > abs(t_age) and abs(t_circ) > abs(t_male),
    }


def load_npj_circadian_metrics() -> pd.DataFrame:
    rows = []
    for parquet_path in sorted(NPJ_PARQUET_DIR.glob("*_raw_watch.parquet"), key=lambda p: natural_key(p.name)):
        rows.append(compute_npj_subject_curve_metrics(parquet_path))
    return pd.DataFrame(rows)


def load_ds_circadian_metrics() -> pd.DataFrame:
    manifest = pd.read_csv(DS_MANIFEST)
    manifest["n_valid_days_gt0h"] = pd.to_numeric(manifest["n_valid_days_gt0h"], errors="coerce")
    rows = []
    eligible = manifest[manifest["n_valid_days_gt0h"] >= MIN_DS_VALID_DAYS].copy()
    for _, row in eligible.sort_values("subject", key=lambda s: s.map(natural_key)).iterrows():
        subject = str(row["subject"])
        parquet_path = DS_PARQUET_DIR / f"{subject}_page_summary.parquet"
        rows.append(compute_ds_subject_curve_metrics(parquet_path, float(row["n_valid_days_gt0h"])))
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    brain = pd.read_csv(GLOBAL_BRAIN)
    npj_circ = load_npj_circadian_metrics()
    ds_circ = load_ds_circadian_metrics()
    circ = pd.concat([npj_circ, ds_circ], ignore_index=True)
    circ.to_csv(OUT_DIR / "circadian_metrics_from_parquets_npj_vs_ds006131.csv", index=False)

    merged = brain.merge(circ, on=["dataset", "subject"], how="inner")
    merged.to_csv(OUT_DIR / "circadian_metrics_vs_global_brain_merged.csv", index=False)

    model_rows = []
    for dataset_name in ["npj", "ds006131"]:
        df = merged[merged["dataset"] == dataset_name].copy()
        for brain_metric in BRAIN_METRICS:
            for circadian_metric in CIRCADIAN_METRICS:
                row = fit_model(df, brain_metric, circadian_metric)
                row["dataset"] = dataset_name
                model_rows.append(row)

    models = pd.DataFrame(model_rows)
    models.to_csv(OUT_DIR / "circadian_vs_global_brain_age_sex_models.csv", index=False)

    summary_rows = []
    valid_models = models.dropna(subset=["p_circ"]).copy()
    for dataset_name in ["npj", "ds006131"]:
        sub = valid_models[valid_models["dataset"] == dataset_name].copy()
        for brain_metric in BRAIN_METRICS:
            metric_sub = sub[sub["brain_metric"] == brain_metric].copy().sort_values(["p_circ", "circadian_metric"])
            if metric_sub.empty:
                continue
            best = metric_sub.iloc[0]
            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "brain_metric": brain_metric,
                    "best_circadian_metric": best["circadian_metric"],
                    "n": int(best["n"]),
                    "beta_circ_z": best["beta_circ_z"],
                    "p_circ": best["p_circ"],
                    "t_circ": best["t_circ"],
                    "p_age": best["p_age"],
                    "t_age": best["t_age"],
                    "p_male": best["p_male"],
                    "t_male": best["t_male"],
                    "circ_stronger_than_age": bool(best["circ_stronger_than_age"]),
                    "circ_stronger_than_sex": bool(best["circ_stronger_than_sex"]),
                    "circ_stronger_than_both": bool(best["circ_stronger_than_both"]),
                    "r2": best["r2"],
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "circadian_vs_global_brain_best_hits_summary.csv", index=False)

    lines = []
    lines.append("Basic circadian metrics from Parquet layers vs global FreeSurfer metrics")
    lines.append("")
    lines.append(f"NPJ merged subjects: {merged.loc[merged['dataset'] == 'npj', 'subject'].nunique()}")
    lines.append(f"ds006131 merged subjects: {merged.loc[merged['dataset'] == 'ds006131', 'subject'].nunique()} (>= {MIN_DS_VALID_DAYS} valid days)")
    lines.append("")

    for dataset_name in ["npj", "ds006131"]:
        lines.append(dataset_name)
        sub = summary[summary["dataset"] == dataset_name].copy()
        for _, row in sub.iterrows():
            lines.append(
                f"  {row['brain_metric']}: best={row['best_circadian_metric']} | beta_circ_z={row['beta_circ_z']:.3f} | "
                f"p_circ={row['p_circ']:.4g} | t_circ={row['t_circ']:.3f} | "
                f"p_age={row['p_age']:.4g} | t_age={row['t_age']:.3f} | "
                f"p_male={row['p_male']:.4g} | t_male={row['t_male']:.3f} | "
                f"stronger_than_both={row['circ_stronger_than_both']}"
            )
        stronger = valid_models[(valid_models["dataset"] == dataset_name) & (valid_models["circ_stronger_than_both"] == True)]
        lines.append(f"  models where circadian term beats both age and sex by |t|: {len(stronger)} / {len(valid_models[valid_models['dataset'] == dataset_name])}")
        lines.append("")

    report_path = OUT_DIR / "circadian_vs_global_brain_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved: {OUT_DIR / 'circadian_metrics_from_parquets_npj_vs_ds006131.csv'}")
    print(f"Saved: {OUT_DIR / 'circadian_metrics_vs_global_brain_merged.csv'}")
    print(f"Saved: {OUT_DIR / 'circadian_vs_global_brain_age_sex_models.csv'}")
    print(f"Saved: {OUT_DIR / 'circadian_vs_global_brain_best_hits_summary.csv'}")
    print(f"Saved: {report_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
