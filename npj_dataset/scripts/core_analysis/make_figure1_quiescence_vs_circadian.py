from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import f_oneway


BASE = Path(r"C:\shared\smartwatch_data")
RESULTS2 = BASE / "results2"
OUTDIR = RESULTS2 / "nature_figures"
OUTDIR.mkdir(parents=True, exist_ok=True)
PROCESSED = BASE / "processed"
TZ = ZoneInfo("America/Toronto")

STABLE_SUBJECT = "s14"
UNSTABLE_SUBJECT = "s20"
RAW_EXAMPLE_SUBJECT = "s3"
RAW_ACTIVE_DATE = "2023-12-12"
RAW_ACTIVE_CSV_INDEX = 2469
RAW_SLEEP_DATE = "2023-12-27"
RAW_SLEEP_CSV_INDEX = 4293
INTER_NIGHT_EXAMPLE_SUBJECT = "s49"

POSTERIOR_COLOR = "#1f77b4"
UNSTABLE_COLOR = "#c0392b"
NEUTRAL_COLOR = "#4d4d4d"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_subject_curve(curves: pd.DataFrame, subject: str) -> pd.DataFrame:
    return curves[curves["subject"] == subject].sort_values("bin15").copy()


@lru_cache(maxsize=None)
def read_subject_watch(subject: str) -> pd.DataFrame:
    cols = ["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z"]
    df = pd.read_parquet(PROCESSED / f"{subject}_raw_watch.parquet", columns=cols)
    df["file_epoch_s"] = pd.to_numeric(df["file_epoch_s"], errors="coerce")
    df = df.dropna(subset=["file_epoch_s"]).copy()
    return df


def build_subject_daily_curves(subject: str, mode: str = "acc") -> tuple[pd.DataFrame, pd.DataFrame]:
    df = read_subject_watch(subject).copy()
    dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(TZ)
    df["local_date"] = dt.dt.strftime("%Y-%m-%d")
    df["bin15"] = (dt.dt.hour * 4 + (dt.dt.minute // 15)).astype(int)
    df["hour"] = df["bin15"] / 4.0
    if mode == "acc":
        colname = "mean_acc_xyz_std"
        daily = (
            df.groupby(["local_date", "bin15", "hour"], as_index=False)[["acc_x", "acc_y", "acc_z"]]
            .std(ddof=0)
            .assign(mean_acc_xyz_std=lambda x: x[["acc_x", "acc_y", "acc_z"]].mean(axis=1))
            [["local_date", "bin15", "hour", "mean_acc_xyz_std"]]
        )
    else:
        grav = df[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float)
        norm = np.linalg.norm(grav, axis=1, keepdims=True)
        grav_u = grav / np.clip(norm, 1e-8, None)
        df["ux"] = grav_u[:, 0]
        df["uy"] = grav_u[:, 1]
        df["uz"] = grav_u[:, 2]
        colname = "mean_grav_instability"
        grp = df.groupby(["local_date", "bin15", "hour"], sort=False)
        rows = []
        for (local_date, bin15, hour), c in grp:
            u = c[["ux", "uy", "uz"]].to_numpy(dtype=float)
            cos = np.sum(u[1:] * u[:-1], axis=1)
            value = float(np.mean(np.arccos(np.clip(cos, -1.0, 1.0)))) if len(u) > 1 else 0.0
            rows.append(
                {
                    "local_date": local_date,
                    "bin15": int(bin15),
                    "hour": float(hour),
                    "mean_grav_instability": value,
                }
            )
        daily = pd.DataFrame(rows)
    grand = daily.groupby(["bin15", "hour"], as_index=False)[colname].mean()
    return daily, grand


def get_raw_chunk(subject: str, date_str: str, hour: int, mode: str) -> tuple[pd.DataFrame, dict[str, float]]:
    df = read_subject_watch(subject).copy()
    dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(TZ)
    df = df.copy()
    df["local_date"] = dt.dt.strftime("%Y-%m-%d")
    df["local_hour"] = dt.dt.hour
    sub = df[(df["local_date"] == date_str) & (df["local_hour"] == hour)].copy()
    if sub.empty:
        raise ValueError(f"No data for {subject} {date_str} hour {hour}")

    chunk_rows = []
    for chunk_id, c in sub.groupby("csv_index"):
        vm = np.sqrt(c["acc_x"] ** 2 + c["acc_y"] ** 2 + c["acc_z"] ** 2)
        grav = c[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float)
        norm = np.linalg.norm(grav, axis=1, keepdims=True)
        grav_u = grav / np.clip(norm, 1e-8, None)
        cos = np.sum(grav_u[1:] * grav_u[:-1], axis=1)
        grav_inst = float(np.mean(np.arccos(np.clip(cos, -1.0, 1.0)))) if len(c) > 1 else 0.0
        chunk_rows.append(
            {
                "csv_index": int(chunk_id),
                "acc_std": float(vm.std()),
                "grav_instability": grav_inst,
                "n": int(len(c)),
            }
        )
    metrics = pd.DataFrame(chunk_rows)
    full = metrics[metrics["n"].between(590, 610)].copy()
    if not full.empty:
        metrics = full
    if mode == "stable":
        chosen = int(metrics.sort_values(["acc_std", "grav_instability"]).iloc[0]["csv_index"])
    else:
        chosen = int(metrics.sort_values(["grav_instability", "acc_std"], ascending=[False, False]).iloc[0]["csv_index"])
    chosen_metrics = metrics[metrics["csv_index"] == chosen].iloc[0].to_dict()
    out = sub[sub["csv_index"] == chosen].copy().reset_index(drop=True)
    return out, chosen_metrics


def build_subject_quiet_hour_chunk_catalog(subject: str, quiet_hour: int) -> pd.DataFrame:
    rows = []
    df = read_subject_watch(subject).copy()
    dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(TZ)
    df["local_date"] = dt.dt.strftime("%Y-%m-%d")
    df["local_hour"] = dt.dt.hour
    df = df[df["local_hour"] == quiet_hour]
    for csv_index, c in df.groupby("csv_index", sort=False):
        n = int(len(c))
        if n < 590 or n > 610:
            continue
        vm = np.sqrt(c["acc_x"] ** 2 + c["acc_y"] ** 2 + c["acc_z"] ** 2).to_numpy()
        acc_std = float(np.std(vm))
        grav = c[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float)
        norm = np.linalg.norm(grav, axis=1, keepdims=True)
        grav_u = grav / np.clip(norm, 1e-8, None)
        cos = np.sum(grav_u[1:] * grav_u[:-1], axis=1)
        grav_inst = float(np.mean(np.arccos(np.clip(cos, -1.0, 1.0)))) if len(c) > 1 else 0.0
        rows.append(
            {
                "subject": subject,
                "local_date": c["local_date"].iloc[0],
                "hour": quiet_hour,
                "csv_index": int(csv_index),
                "n": n,
                "acc_std": acc_std,
                "grav_instability": grav_inst,
            }
        )
    return pd.DataFrame(rows)


def extract_specific_chunk(subject: str, date_str: str, csv_index: int) -> pd.DataFrame:
    df = read_subject_watch(subject).copy()
    dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(TZ)
    df = df.copy()
    df["local_date"] = dt.dt.strftime("%Y-%m-%d")
    out = df[(df["local_date"] == date_str) & (df["csv_index"] == int(csv_index))].copy().reset_index(drop=True)
    if out.empty:
        raise ValueError(f"Missing chunk {subject} {date_str} {csv_index}")
    return out


def choose_long_still_run_chunk(subject: str, quiet_hour: int, still_thr: float, n_target: int = 200) -> tuple[pd.DataFrame, dict[str, float]]:
    df = read_subject_watch(subject).copy()
    dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(TZ)
    df["local_date"] = dt.dt.strftime("%Y-%m-%d")
    df["local_hour"] = dt.dt.hour
    df = df[df["local_hour"] == quiet_hour].copy()
    best = None
    best_meta = None
    for csv_index, c in df.groupby("csv_index", sort=False):
        if len(c) < n_target:
            continue
        arr = c[["acc_x", "acc_y", "acc_z"]].iloc[:n_target].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr).all(axis=1)]
        if len(arr) < n_target:
            continue
        dm = np.linalg.norm(arr - np.mean(arr, axis=0, keepdims=True), axis=1)
        still = dm <= still_thr
        best_len = 0
        cur = 0
        best_start = 0
        cur_start = 0
        for i, flag in enumerate(still):
            if flag:
                if cur == 0:
                    cur_start = i
                cur += 1
                if cur > best_len:
                    best_len = cur
                    best_start = cur_start
            else:
                cur = 0
        score = (best_len, float(np.mean(still)), -float(np.mean(dm)))
        if best is None or score > best:
            best = score
            best_meta = {
                "subject": subject,
                "local_date": c["local_date"].iloc[0],
                "csv_index": int(csv_index),
                "best_len": int(best_len),
                "best_start": int(best_start),
                "still_fraction": float(np.mean(still)),
            }
    if best_meta is None:
        raise ValueError(f"No suitable quiet-hour chunk for {subject}")
    return extract_specific_chunk(subject, best_meta["local_date"], best_meta["csv_index"]), best_meta


def build_axis_grand_averages() -> tuple[pd.DataFrame, pd.DataFrame]:
    acc_cache = RESULTS2 / "figure1_cached_cohort_axes_acc_subject.csv"
    grav_cache = RESULTS2 / "figure1_cached_cohort_axes_grav_subject.csv"
    if acc_cache.exists() and grav_cache.exists():
        return pd.read_csv(acc_cache), pd.read_csv(grav_cache)

    subjects = [f"s{i}" for i in range(1, 53)]
    acc_rows = []
    grav_rows = []
    for subject in subjects:
        path = PROCESSED / f"{subject}_raw_watch.parquet"
        cols = ["file_epoch_s", "acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z"]
        df = pd.read_parquet(path, columns=cols)
        df["file_epoch_s"] = pd.to_numeric(df["file_epoch_s"], errors="coerce")
        df = df.dropna(subset=["file_epoch_s"]).copy()
        if df.empty:
            continue
        dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(TZ)
        df["bin15"] = (dt.dt.hour * 4 + (dt.dt.minute // 15)).astype(int)
        df["hour"] = df["bin15"] / 4.0

        acc_curve = (
            df.groupby(["bin15", "hour"], as_index=False)[["acc_x", "acc_y", "acc_z"]]
            .std(ddof=0)
            .assign(subject=subject)
        )
        grav_curve = (
            df.groupby(["bin15", "hour"], as_index=False)[["grav_x", "grav_y", "grav_z"]]
            .std(ddof=0)
            .assign(subject=subject)
        )
        acc_rows.append(acc_curve)
        grav_rows.append(grav_curve)

    acc_out = pd.concat(acc_rows, ignore_index=True)
    grav_out = pd.concat(grav_rows, ignore_index=True)
    acc_out.to_csv(acc_cache, index=False)
    grav_out.to_csv(grav_cache, index=False)
    return acc_out, grav_out


def summarize_axis_curves(curves: pd.DataFrame, axes: list[str], flip_axes: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves = curves.copy()
    flip_axes = flip_axes or set()
    for ax in axes:
        if ax in flip_axes:
            curves[ax] = -pd.to_numeric(curves[ax], errors="coerce")
        else:
            curves[ax] = pd.to_numeric(curves[ax], errors="coerce")
    if "subject" in curves.columns:
        for ax in axes:
            curves[ax] = curves[ax] - curves.groupby("subject")[ax].transform("mean")
    grouped = curves.groupby(["bin15", "hour"], as_index=False)
    mean_df = grouped[axes].mean()
    sem_df = grouped[axes].sem().rename(columns={ax: f"{ax}_sem" for ax in axes})
    summary = mean_df.merge(sem_df, on=["bin15", "hour"], how="left")

    p_rows = []
    for (bin15, hour), g in curves.groupby(["bin15", "hour"], sort=True):
        vals = [pd.to_numeric(g[ax], errors="coerce").dropna().to_numpy() for ax in axes]
        vals = [v for v in vals if len(v) >= 2]
        p = np.nan
        if len(vals) == 3:
            _, p = f_oneway(*vals)
        p_rows.append({"bin15": int(bin15), "hour": float(hour), "anova_p": float(p) if np.isfinite(p) else np.nan})
    p_df = pd.DataFrame(p_rows)
    return summary.merge(p_df, on=["bin15", "hour"], how="left"), curves


def collapse_summary_to_hourly(summary: pd.DataFrame, axes: list[str]) -> pd.DataFrame:
    summary = summary.copy()
    summary["hour_bin"] = np.floor(pd.to_numeric(summary["hour"], errors="coerce")).astype(int)
    rows = []
    for hour, g in summary.groupby("hour_bin", sort=True):
        row = {"hour": float(hour)}
        for a in axes:
            vals = pd.to_numeric(g[a], errors="coerce").to_numpy(dtype=float)
            sems = pd.to_numeric(g[f"{a}_sem"], errors="coerce").to_numpy(dtype=float)
            row[a] = float(np.nanmean(vals))
            row[f"{a}_sem"] = float(np.sqrt(np.nanmean(np.square(sems))))
        pvals = pd.to_numeric(g["anova_p"], errors="coerce").dropna().to_numpy(dtype=float)
        row["anova_p"] = float(np.nanmin(pvals)) if len(pvals) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("hour").reset_index(drop=True)


def zscore_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        x = pd.to_numeric(out[c], errors="coerce").to_numpy(dtype=float)
        mu = np.nanmean(x)
        sd = np.nanstd(x)
        out[c] = 0.0 if (not np.isfinite(sd) or sd == 0) else (x - mu) / sd
    return out


def meancenter_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        x = pd.to_numeric(out[c], errors="coerce").to_numpy(dtype=float)
        mu = np.nanmean(x)
        out[c] = x - mu
    return out


def add_curve_panel(ax, df: pd.DataFrame, title: str, color: str, quiet_hour: int | None = None, annotate: str | None = None):
    ax.plot(df["hour"], df["mean_acc_xyz_std"], color=color, lw=2.0)
    if quiet_hour is not None:
        ax.axvspan(quiet_hour, quiet_hour + 1, color=color, alpha=0.12, lw=0)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (hours)")
    ax.set_ylabel("Mean ACC xyz std")
    if annotate:
        ax.text(
            0.98,
            0.96,
            annotate,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "black", "lw": 0.6},
        )
def main() -> None:
    quiet = pd.read_csv(RESULTS2 / "quietest_hour_microstructure_by_subject.csv")
    quiet_def = pd.read_csv(RESULTS2 / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    inter = pd.read_csv(RESULTS2 / "canonical_quiet_hour_10_inter_night_metrics_by_subject.csv")
    nightly_inter = pd.read_csv(RESULTS2 / "canonical_quiet_hour_nightly_metrics_long.csv")
    demo = pd.read_csv(BASE / "results" / "subject_phase_mesor_lag.csv").copy()
    demo["subject"] = [f"s{i}" for i in range(1, len(demo) + 1)]
    quiet_hour_s14 = int(quiet.loc[quiet["subject"] == STABLE_SUBJECT, "quietest_hour"].iloc[0])
    quiet_hour_s3 = int(quiet.loc[quiet["subject"] == RAW_EXAMPLE_SUBJECT, "quietest_hour"].iloc[0])
    stable_daily_acc, stable_grand_acc = build_subject_daily_curves(STABLE_SUBJECT, mode="acc")
    unstable_daily_acc, unstable_grand_acc = build_subject_daily_curves(UNSTABLE_SUBJECT, mode="acc")
    stable_daily_grav, stable_grand_grav = build_subject_daily_curves(STABLE_SUBJECT, mode="grav")
    unstable_daily_grav, unstable_grand_grav = build_subject_daily_curves(UNSTABLE_SUBJECT, mode="grav")
    cohort_axes_acc, cohort_axes_grav = build_axis_grand_averages()
    cohort_acc_summary, _ = summarize_axis_curves(cohort_axes_acc, ["acc_x", "acc_y", "acc_z"], flip_axes={"acc_y", "acc_z"})
    cohort_grav_summary, _ = summarize_axis_curves(cohort_axes_grav, ["grav_x", "grav_y", "grav_z"], flip_axes={"grav_y", "grav_z"})
    cohort_acc_summary = collapse_summary_to_hourly(cohort_acc_summary, ["acc_x", "acc_y", "acc_z"])
    cohort_grav_summary = collapse_summary_to_hourly(cohort_grav_summary, ["grav_x", "grav_y", "grav_z"])

    still_thr = float(quiet_def["still_threshold_abs"].iloc[0])
    g_chunk, g_meta = choose_long_still_run_chunk(STABLE_SUBJECT, quiet_hour_s14, still_thr)
    sleep_row = {"subject": RAW_EXAMPLE_SUBJECT, "local_date": RAW_SLEEP_DATE, "csv_index": RAW_SLEEP_CSV_INDEX}
    active_row = {"subject": RAW_EXAMPLE_SUBJECT, "local_date": RAW_ACTIVE_DATE, "csv_index": RAW_ACTIVE_CSV_INDEX}

    sleep_raw = extract_specific_chunk(sleep_row["subject"], sleep_row["local_date"], int(sleep_row["csv_index"]))
    active_raw = extract_specific_chunk(active_row["subject"], active_row["local_date"], int(active_row["csv_index"]))

    sleep_acc = meancenter_cols(sleep_raw[["acc_x", "acc_y", "acc_z"]].iloc[:200].copy(), ["acc_x", "acc_y", "acc_z"])
    active_acc = meancenter_cols(active_raw[["acc_x", "acc_y", "acc_z"]].iloc[:200].copy(), ["acc_x", "acc_y", "acc_z"])
    sleep_grav = meancenter_cols(sleep_raw[["grav_x", "grav_y", "grav_z"]].iloc[:200].copy(), ["grav_x", "grav_y", "grav_z"])
    active_grav = meancenter_cols(active_raw[["grav_x", "grav_y", "grav_z"]].iloc[:200].copy(), ["grav_x", "grav_y", "grav_z"])
    t_raw = np.arange(len(sleep_acc)) / 10.0

    fig = plt.figure(figsize=(18, 15), facecolor="white")
    outer = fig.add_gridspec(3, 3, width_ratios=[1.25, 1.05, 1.0], height_ratios=[1, 1, 0.78], wspace=0.35, hspace=0.42)

    accA = outer[0, 0].subgridspec(2, 1, hspace=0.18)
    accB = outer[0, 1].subgridspec(2, 1, hspace=0.18)
    gravA = outer[1, 0].subgridspec(2, 1, hspace=0.18)
    gravB = outer[1, 1].subgridspec(2, 1, hspace=0.18)

    axA1 = fig.add_subplot(accA[0, 0])
    axA2 = fig.add_subplot(accA[1, 0], sharex=axA1)
    axB1 = fig.add_subplot(accB[0, 0])
    axB2 = fig.add_subplot(accB[1, 0], sharex=axB1, sharey=axB1)
    axC = fig.add_subplot(outer[0, 2])
    axD1 = fig.add_subplot(gravA[0, 0])
    axD2 = fig.add_subplot(gravA[1, 0], sharex=axD1)
    axE1 = fig.add_subplot(gravB[0, 0])
    axE2 = fig.add_subplot(gravB[1, 0], sharex=axE1)
    axF = fig.add_subplot(outer[1, 2])
    axG = fig.add_subplot(outer[2, 0])
    axH = fig.add_subplot(outer[2, 1])
    axI = fig.add_subplot(outer[2, 2])

    def draw_daily_panel(ax, daily, grand, title, value_col, ylabel, quiet_hour=None, active_hour=None):
        if quiet_hour is not None:
            ax.axvspan(float(quiet_hour), float(quiet_hour) + 1.0, color="#cfe8ff", alpha=0.45, zorder=0)
        if active_hour is not None:
            ax.axvspan(float(active_hour), float(active_hour) + 1.0, color="#ffe3c4", alpha=0.45, zorder=0)
        for _, day in daily.groupby("local_date"):
            ax.scatter(day["hour"], day[value_col], color="#c7c7c7", s=8, alpha=0.8, linewidths=0)
        ax.plot(grand["hour"], grand[value_col], color="black", lw=2.0)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_ylabel(ylabel)

    def draw_axis_summary(ax, summary, axes, title, ylabel):
        colors = {"acc_x": "#1f77b4", "acc_y": "#2ca02c", "acc_z": "#d62728", "grav_x": "#1f77b4", "grav_y": "#2ca02c", "grav_z": "#d62728"}
        for a in axes:
            mean = pd.to_numeric(summary[a], errors="coerce").to_numpy(dtype=float)
            sem = pd.to_numeric(summary[f"{a}_sem"], errors="coerce").to_numpy(dtype=float)
            x = pd.to_numeric(summary["hour"], errors="coerce").to_numpy(dtype=float)
            ax.plot(x, mean, color=colors[a], lw=1.7, label=a)
            ax.fill_between(x, mean - sem, mean + sem, color=colors[a], alpha=0.18, linewidth=0)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("Clock time (hours)")
        ax.set_ylabel(ylabel)
        sig = summary.loc[pd.to_numeric(summary["anova_p"], errors="coerce") < 0.05, "hour"].to_numpy(dtype=float)
        if len(sig):
            ymin, ymax = ax.get_ylim()
            ybar = ymax - 0.04 * (ymax - ymin)
            for h in sig:
                ax.plot([h, h + 0.25], [ybar, ybar], color="black", lw=1.0, solid_capstyle="butt")

    stable_active_hour = int(np.floor(float(stable_grand_acc.loc[stable_grand_acc["mean_acc_xyz_std"].idxmax(), "hour"])))
    unstable_active_hour = int(np.floor(float(unstable_grand_acc.loc[unstable_grand_acc["mean_acc_xyz_std"].idxmax(), "hour"])))
    unstable_quiet_hour = int(quiet.loc[quiet["subject"] == UNSTABLE_SUBJECT, "quietest_hour"].iloc[0])
    draw_daily_panel(axA1, stable_daily_acc, stable_grand_acc, f"A  {STABLE_SUBJECT}: all days + grand average", "mean_acc_xyz_std", "ACC xyz std", quiet_hour=quiet_hour_s14, active_hour=stable_active_hour)
    draw_daily_panel(axA2, unstable_daily_acc, unstable_grand_acc, f"{UNSTABLE_SUBJECT}: all days + grand average", "mean_acc_xyz_std", "ACC xyz std", quiet_hour=unstable_quiet_hour, active_hour=unstable_active_hour)
    axA2.set_xlabel("Clock time (hours)")

    acc_ylim = float(np.nanmax(np.abs(active_acc[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float))) * 1.08)
    for ax, raw_df, title in [
        (axB1, sleep_acc, f"B  ACC raw, {RAW_EXAMPLE_SUBJECT} sleep"),
        (axB2, active_acc, f"{RAW_EXAMPLE_SUBJECT} active"),
    ]:
        ax.plot(t_raw, raw_df["acc_x"].to_numpy(dtype=float), color="#1f77b4", lw=1.0, label="acc_x")
        ax.plot(t_raw, raw_df["acc_y"].to_numpy(dtype=float), color="#2ca02c", lw=1.0, label="acc_y")
        ax.plot(t_raw, raw_df["acc_z"].to_numpy(dtype=float), color="#d62728", lw=1.0, label="acc_z")
        ax.set_title(title, loc="left", fontweight="bold" if ax is axB1 else None, fontsize=10 if ax is axB1 else 9)
        ax.set_xlim(0, 20)
        ax.set_ylim(-acc_ylim, acc_ylim)
        ax.set_ylabel("ACC - mean")
    axB1.text(0.02, 0.04, f"{sleep_row['local_date']} | {int(sleep_row['csv_index'])}", transform=axB1.transAxes, ha="left", va="bottom", fontsize=7.5)
    axB2.text(0.02, 0.04, f"{RAW_ACTIVE_DATE} | {RAW_ACTIVE_CSV_INDEX}", transform=axB2.transAxes, ha="left", va="bottom", fontsize=7.5)
    axB2.set_xlabel("Time within recording (s)")
    axB1.legend(loc="upper right", fontsize=7, frameon=False)

    draw_axis_summary(axC, cohort_acc_summary, ["acc_x", "acc_y", "acc_z"], "C  Cohort ACC axis grand average", "Axis std")
    axC.legend(loc="upper right", fontsize=7, frameon=False)

    draw_daily_panel(axD1, stable_daily_grav, stable_grand_grav, f"D  {STABLE_SUBJECT}: gravity daily instability", "mean_grav_instability", "Gravity instability", quiet_hour=quiet_hour_s14, active_hour=stable_active_hour)
    draw_daily_panel(axD2, unstable_daily_grav, unstable_grand_grav, f"{UNSTABLE_SUBJECT}: gravity daily instability", "mean_grav_instability", "Gravity instability", quiet_hour=unstable_quiet_hour, active_hour=unstable_active_hour)
    axD2.set_xlabel("Clock time (hours)")

    grav_ylim = float(max(
        np.nanmax(np.abs(sleep_grav[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float))),
        np.nanmax(np.abs(active_grav[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float))),
    ) * 1.08)
    for ax, raw_df, title, meta in [
        (axE1, sleep_grav, f"E  Gravity raw, {RAW_EXAMPLE_SUBJECT} sleep", f"{RAW_SLEEP_DATE} | {RAW_SLEEP_CSV_INDEX}"),
        (axE2, active_grav, f"{RAW_EXAMPLE_SUBJECT} active", f"{RAW_ACTIVE_DATE} | {RAW_ACTIVE_CSV_INDEX}"),
    ]:
        ax.plot(t_raw, raw_df["grav_x"].to_numpy(dtype=float), color="#1f77b4", lw=1.0, label="grav_x")
        ax.plot(t_raw, raw_df["grav_y"].to_numpy(dtype=float), color="#2ca02c", lw=1.0, label="grav_y")
        ax.plot(t_raw, raw_df["grav_z"].to_numpy(dtype=float), color="#d62728", lw=1.0, label="grav_z")
        ax.set_title(title, loc="left", fontweight="bold" if ax is axE1 else None, fontsize=10 if ax is axE1 else 9)
        ax.set_xlim(0, 20)
        ax.set_ylim(-grav_ylim, grav_ylim)
        ax.set_ylabel("Gravity - mean")
        ax.text(0.02, 0.04, meta, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)
    axE2.set_xlabel("Time within recording (s)")
    axE1.legend(loc="upper right", fontsize=7, frameon=False)

    draw_axis_summary(axF, cohort_grav_summary, ["grav_x", "grav_y", "grav_z"], "F  Cohort gravity axis grand average", "Axis std")
    axF.legend(loc="upper right", fontsize=7, frameon=False)

    sleep_acc_chunk = g_chunk[["acc_x", "acc_y", "acc_z"]].iloc[:200].to_numpy(dtype=float)
    sleep_dyn_mag = np.linalg.norm(sleep_acc_chunk - np.mean(sleep_acc_chunk, axis=0, keepdims=True), axis=1)
    still = sleep_dyn_mag <= still_thr
    best_start = 0
    best_len = 0
    cur_start = 0
    cur_len = 0
    for i, flag in enumerate(still):
        if flag:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
        else:
            cur_len = 0
    best_end = best_start + best_len

    axG.plot(t_raw, sleep_dyn_mag, color="black", lw=1.5)
    axG.scatter(t_raw[still], sleep_dyn_mag[still], color="#a6cee3", s=12, zorder=2, label="below fixed threshold")
    if best_len > 0:
        axG.plot(t_raw[best_start:best_end], sleep_dyn_mag[best_start:best_end], color=POSTERIOR_COLOR, lw=2.6, zorder=3, label="longest still run")
    axG.axhline(still_thr, color=UNSTABLE_COLOR, lw=1.2, linestyle="--", label="fixed threshold (0.04 m/s²)")
    axG.set_title("G  ACC longest still-run example", loc="left", fontweight="bold", fontsize=10)
    axG.set_xlim(0, 20)
    axG.set_xlabel("Time within recording (s)")
    axG.set_ylabel("Dynamic ACC magnitude")
    axG.text(
        0.02,
        0.96,
        f"{g_meta['subject']} quiet hour\n{g_meta['local_date']} | {g_meta['csv_index']}\nstill_run_max_fraction_abs = {best_len / len(sleep_dyn_mag):.3f}",
        transform=axG.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "black", "lw": 0.5},
    )
    axG.legend(loc="upper right", fontsize=7, frameon=False)

    night_sub = nightly_inter[nightly_inter["subject"] == INTER_NIGHT_EXAMPLE_SUBJECT].copy()
    night_sub["local_date"] = pd.to_datetime(night_sub["local_date"])
    night_sub = night_sub.sort_values("local_date")
    mean_inst = float(night_sub["grav_orientation_instability"].mean())
    axH.plot(night_sub["local_date"], night_sub["grav_orientation_instability"], color=NEUTRAL_COLOR, lw=1.0, alpha=0.7)
    axH.scatter(night_sub["local_date"], night_sub["grav_orientation_instability"], color=UNSTABLE_COLOR, s=16, zorder=3)
    axH.axhline(mean_inst, color="black", lw=1.2, linestyle="--")
    axH.set_title("H  Inter-night gravity instability", loc="left", fontweight="bold", fontsize=10)
    axH.set_xlabel("Night")
    axH.set_ylabel("Nightly quiet-hour\norientation instability")
    axH.tick_params(axis="x", rotation=45)
    axH.text(
        0.02,
        0.96,
        f"{INTER_NIGHT_EXAMPLE_SUBJECT}\nmean = {mean_inst:.4f}",
        transform=axH.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "black", "lw": 0.5},
    )

    scatter_df = quiet[["subject", "inactivity_fraction"]].merge(
        inter[["subject", "qh_grav_instability_mean_nights"]], on="subject", how="inner"
    ).merge(demo[["subject", "male"]], on="subject", how="left")
    female = scatter_df[scatter_df["male"] == 0]
    male = scatter_df[scatter_df["male"] == 1]
    axI.scatter(female["inactivity_fraction"], female["qh_grav_instability_mean_nights"], color=POSTERIOR_COLOR, s=24, alpha=0.8, label="female")
    axI.scatter(male["inactivity_fraction"], male["qh_grav_instability_mean_nights"], color=UNSTABLE_COLOR, s=24, alpha=0.8, label="male")
    sns.regplot(
        data=scatter_df,
        x="inactivity_fraction",
        y="qh_grav_instability_mean_nights",
        scatter=False,
        ci=95,
        line_kws={"color": "black", "lw": 1.4},
        ax=axI,
    )
    r = np.corrcoef(scatter_df["inactivity_fraction"], scatter_df["qh_grav_instability_mean_nights"])[0, 1]
    n = len(scatter_df)
    t = r * np.sqrt((n - 2) / max(1e-12, 1 - r * r))
    from scipy.stats import t as student_t
    p = 2 * student_t.sf(abs(t), df=n - 2)
    axI.set_title("I  ACC vs gravity across subjects", loc="left", fontweight="bold", fontsize=10)
    axI.set_xlabel("inactivity_fraction")
    axI.set_ylabel("qh_grav_instability_mean_nights")
    axI.text(
        0.02,
        0.96,
        f"r = {r:.3f}\np = {p:.3f}",
        transform=axI.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "black", "lw": 0.5},
    )
    axI.legend(loc="upper right", fontsize=7, frameon=False)

    fig.suptitle("Figure 1. Longitudinal wearable data and quiescence metrics", y=0.992, fontweight="bold", fontsize=16)

    out_bases = [
        OUTDIR / "Figure1_quiescence_outperforms_circadian",
        OUTDIR / "Figure1_quiescence_outperforms_circadian_updated",
    ]
    for out_base in out_bases:
        fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
