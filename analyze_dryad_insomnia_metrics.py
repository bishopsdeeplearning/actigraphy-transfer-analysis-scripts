from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway


BASE_DIR = Path(
    r"C:\shared\acc\doi_10_5061_dryad_b8gtht7bh__v20210615\Supplementary_Material_Final\Supplementary Material_Final\Data"
)
OUT_DIR = Path(r"C:\shared\acc\dryad_metric_analysis")
GROUPS = ["CLIENT", "PARTNER"]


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
    output = np.empty(m, dtype=float)
    output[order] = adjusted
    return output.tolist()


def sem(values: pd.Series) -> float:
    values = values.dropna()
    if len(values) < 2:
        return float("nan")
    return float(values.std(ddof=1) / math.sqrt(len(values)))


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
    means = []
    for start in range(24):
        segment = doubled[start : start + window]
        means.append(float(np.mean(segment)))
    means = np.array(means)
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


def compute_is_iv(hourly_series: pd.Series) -> tuple[float, float]:
    series = hourly_series.dropna().to_numpy(dtype=float)
    p = len(series)
    if p < 48:
        return float("nan"), float("nan")
    grand_mean = float(np.mean(series))
    denom = float(np.sum((series - grand_mean) ** 2))
    if denom == 0:
        return float("nan"), float("nan")
    hour_labels = hourly_series.dropna().index.hour
    by_hour = pd.Series(series).groupby(hour_labels).mean().reindex(range(24))
    if by_hour.isna().any():
        return float("nan"), float("nan")
    is_value = float((p * np.sum((by_hour.to_numpy() - grand_mean) ** 2)) / (24 * denom))
    iv_value = float((p * np.sum(np.diff(series) ** 2)) / ((p - 1) * denom))
    return is_value, iv_value


def lag24_autocorr(hourly_series: pd.Series) -> float:
    series = hourly_series.dropna()
    if len(series) < 48:
        return float("nan")
    return float(series.autocorr(lag=24))


def parse_actiware_file(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        lines = f.read().splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith('"Line","Date","Time","Off-Wrist Status","Activity"'):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Epoch header not found in {path}")

    rows = []
    for line in lines[header_idx + 2 :]:
        if not line.strip():
            continue
        parsed = next(csv.reader([line]))
        if len(parsed) < 12:
            continue
        rows.append(parsed[:12])

    cols = [
        "line",
        "date",
        "time",
        "off_wrist",
        "activity",
        "marker",
        "white_light",
        "red_light",
        "green_light",
        "blue_light",
        "sleep_wake",
        "interval_status",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
    numeric_cols = ["off_wrist", "activity", "marker", "white_light", "red_light", "green_light", "blue_light", "sleep_wake"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    return df


def clean_epochs(df: pd.DataFrame) -> pd.DataFrame:
    out = df[
        df["activity"].notna()
        & (df["off_wrist"] == 0)
        & (~df["interval_status"].isin(["EXCLUDED"]))
    ].copy()
    out["date_only"] = out["timestamp"].dt.date.astype(str)
    out["hour"] = out["timestamp"].dt.hour
    out["minute_of_day"] = out["timestamp"].dt.hour * 60 + out["timestamp"].dt.minute
    out["active_binary"] = (out["activity"] > 0).astype(int)
    return out


def subject_metrics(path: Path, group: str) -> dict[str, float | str]:
    raw = parse_actiware_file(path)
    df = clean_epochs(raw)

    hourly_profile = df.groupby("hour")["activity"].mean().reindex(range(24))
    daily = df.groupby("date_only").agg(
        activity_total=("activity", "sum"),
        activity_mean=("activity", "mean"),
        minute_count=("activity", "size"),
        pct_zero=("active_binary", lambda x: 1 - float(np.mean(x))),
        sleep_prop=("sleep_wake", lambda x: float((x == 0).mean()) if x.notna().any() else np.nan),
    )
    valid_daily = daily[daily["minute_count"] >= 720].copy()

    daily_hourly = (
        df.groupby(["date_only", "hour"])["activity"].mean().reset_index().pivot(index="date_only", columns="hour", values="activity")
    )
    valid_dates = valid_daily.index.intersection(daily_hourly.index)
    daily_hourly = daily_hourly.loc[valid_dates]

    hourly_series = df.set_index("timestamp")["activity"].resample("1h").mean()

    quietest_hour = int(hourly_profile.idxmin())
    active_hour = int(hourly_profile.idxmax())
    quietest_value = float(hourly_profile.min())
    active_value = float(hourly_profile.max())

    l5_mean, l5_start = circular_rolling_mean(hourly_profile.to_numpy(dtype=float), 5, "min")
    m10_mean, m10_start = circular_rolling_mean(hourly_profile.to_numpy(dtype=float), 10, "max")
    ra = float((m10_mean - l5_mean) / (m10_mean + l5_mean)) if (m10_mean + l5_mean) > 0 else float("nan")

    is_value, iv_value = compute_is_iv(hourly_series)
    lag24 = lag24_autocorr(hourly_series)

    hourly_distribution = hourly_profile / float(hourly_profile.sum())
    hourly_distribution = hourly_distribution.replace([np.inf, -np.inf], np.nan).dropna()
    hourly_entropy = float(-np.sum(hourly_distribution * np.log(hourly_distribution + 1e-12)) / np.log(24))

    active_runs = run_lengths(df["active_binary"].to_numpy(dtype=int), 1)
    inactive_runs = run_lengths(df["active_binary"].to_numpy(dtype=int), 0)

    if not daily_hourly.empty:
        daily_quiet_hour = daily_hourly.idxmin(axis=1)
        daily_active_hour = daily_hourly.idxmax(axis=1)
        daily_quiet_value = daily_hourly.min(axis=1)
        daily_active_value = daily_hourly.max(axis=1)
        quiet_hour_consistency = float(daily_quiet_hour.std(ddof=1)) if len(daily_quiet_hour) > 1 else float("nan")
        active_hour_consistency = float(daily_active_hour.std(ddof=1)) if len(daily_active_hour) > 1 else float("nan")
        quiet_value_consistency = float(daily_quiet_value.std(ddof=1)) if len(daily_quiet_value) > 1 else float("nan")
        active_value_consistency = float(daily_active_value.std(ddof=1)) if len(daily_active_value) > 1 else float("nan")
    else:
        quiet_hour_consistency = float("nan")
        active_hour_consistency = float("nan")
        quiet_value_consistency = float("nan")
        active_value_consistency = float("nan")

    nighttime_mask = df["hour"].isin([0, 1, 2, 3, 4, 5])
    daytime_mean = float(hourly_profile.loc[8:19].mean())
    nighttime_mean = float(pd.concat([hourly_profile.loc[0:5], hourly_profile.loc[22:23]]).mean())
    morning_mean = float(hourly_profile.loc[6:11].mean())
    evening_mean = float(hourly_profile.loc[18:23].mean())
    total_activity = float(df["activity"].sum())

    metrics = {
        "group": group,
        "subject": path.stem,
        "n_rows_clean": int(len(df)),
        "n_dates": int(df["date_only"].nunique()),
        "mean_activity": float(df["activity"].mean()),
        "sd_activity": float(df["activity"].std(ddof=1)),
        "pct_zero": float((df["activity"] == 0).mean() * 100),
        "median_activity": float(df["activity"].median()),
        "iqr_activity": float(df["activity"].quantile(0.75) - df["activity"].quantile(0.25)),
        "daytime_mean": daytime_mean,
        "nighttime_mean": nighttime_mean,
        "nocturnal_fraction": float(df.loc[nighttime_mask, "activity"].sum() / total_activity) if total_activity > 0 else float("nan"),
        "day_night_ratio": float(daytime_mean / (nighttime_mean + 1e-9)),
        "morning_evening_ratio": float(morning_mean / (evening_mean + 1e-9)),
        "quietest_hour_value": quietest_value,
        "quietest_hour_clock": quietest_hour,
        "active_hour_value": active_value,
        "active_hour_clock": active_hour,
        "active_quiet_amplitude": float(active_value - quietest_value),
        "relative_amplitude": ra,
        "l5_mean": l5_mean,
        "l5_start_hour": int(l5_start),
        "m10_mean": m10_mean,
        "m10_start_hour": int(m10_start),
        "interdaily_stability": is_value,
        "intradaily_variability": iv_value,
        "lag24_autocorr": lag24,
        "hourly_entropy": hourly_entropy,
        "daily_total_cv": float(valid_daily["activity_total"].std(ddof=1) / valid_daily["activity_total"].mean())
        if len(valid_daily) > 1 and valid_daily["activity_total"].mean() > 0
        else float("nan"),
        "daily_mean_cv": float(valid_daily["activity_mean"].std(ddof=1) / valid_daily["activity_mean"].mean())
        if len(valid_daily) > 1 and valid_daily["activity_mean"].mean() > 0
        else float("nan"),
        "daily_sleep_prop_mean": float(valid_daily["sleep_prop"].mean()) if len(valid_daily) else float("nan"),
        "daily_sleep_prop_cv": float(valid_daily["sleep_prop"].std(ddof=1) / valid_daily["sleep_prop"].mean())
        if len(valid_daily) > 1 and valid_daily["sleep_prop"].mean() > 0
        else float("nan"),
        "quiet_hour_consistency": quiet_hour_consistency,
        "active_hour_consistency": active_hour_consistency,
        "quiet_value_consistency": quiet_value_consistency,
        "active_value_consistency": active_value_consistency,
        "mean_inactive_bout": float(np.mean(inactive_runs)) if len(inactive_runs) else float("nan"),
        "mean_active_bout": float(np.mean(active_runs)) if len(active_runs) else float("nan"),
        "transition_rate": float(np.mean(np.diff(df["active_binary"].to_numpy(dtype=int)) != 0)),
        "longest_inactive_bout_hours": float(np.max(inactive_runs) / 60) if len(inactive_runs) else float("nan"),
    }
    return metrics


def metric_catalog(df: pd.DataFrame) -> list[str]:
    excluded = {"group", "subject", "n_rows_clean", "n_dates"}
    return [c for c in df.columns if c not in excluded]


def analyze_metrics(subject_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for metric in metric_catalog(subject_df):
        groups = [subject_df.loc[subject_df["group"] == group, metric].dropna() for group in GROUPS]
        if min(len(g) for g in groups) < 2:
            continue
        f_stat, p_value = f_oneway(*groups)
        summary = subject_df.groupby("group")[metric].agg(mean="mean", sd="std", n="count").reindex(GROUPS)
        summary["sem"] = subject_df.groupby("group")[metric].apply(sem).reindex(GROUPS)
        means = summary["mean"].to_dict()
        results.append(
            {
                "metric": metric,
                "f_stat": float(f_stat),
                "p_value": float(p_value),
                "eta_squared": eta_squared(groups),
                "client_mean": float(summary.loc["CLIENT", "mean"]),
                "client_sem": float(summary.loc["CLIENT", "sem"]),
                "partner_mean": float(summary.loc["PARTNER", "mean"]),
                "partner_sem": float(summary.loc["PARTNER", "sem"]),
                "lower_group": min(means, key=means.get),
                "lower_mean": float(min(means.values())),
                "higher_group": max(means, key=means.get),
                "higher_mean": float(max(means.values())),
            }
        )
    result_df = pd.DataFrame(results).sort_values("p_value").reset_index(drop=True)
    result_df["q_value_bh"] = bh_fdr(result_df["p_value"].tolist())
    result_df["significant_fdr_0_05"] = result_df["q_value_bh"] < 0.05
    return result_df


def write_report(results: pd.DataFrame) -> None:
    significant = results[results["significant_fdr_0_05"]].copy()
    lines = []
    lines.append("# Dryad Insomnia Actigraphy Metric Sweep")
    lines.append("")
    lines.append("- Groups: CLIENT (chronic insomnia), PARTNER (healthy cohabiting partner)")
    lines.append(f"- Subject-level metrics tested: {len(results)}")
    lines.append(f"- FDR-significant metrics (q < 0.05): {len(significant)}")
    lines.append("")
    lines.append("## Top Metrics")
    lines.append("")
    for _, row in results.head(15).iterrows():
        lines.append(
            f"- `{row['metric']}`: p={row['p_value']:.3g}, q={row['q_value_bh']:.3g}, eta²={row['eta_squared']:.3f}; "
            f"CLIENT={row['client_mean']:.2f}, PARTNER={row['partner_mean']:.2f}"
        )
    lines.append("")
    lines.append("## Significant Metrics")
    lines.append("")
    for _, row in significant.iterrows():
        lines.append(
            f"- `{row['metric']}`: p={row['p_value']:.3g}, q={row['q_value_bh']:.3g}, eta²={row['eta_squared']:.3f}; "
            f"CLIENT={row['client_mean']:.2f}, PARTNER={row['partner_mean']:.2f}"
        )
    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for group in GROUPS:
        for path in sorted((BASE_DIR / group).glob("*.csv")):
            print(f"Processing {group}/{path.name}")
            rows.append(subject_metrics(path, group))

    subject_df = pd.DataFrame(rows)
    results = analyze_metrics(subject_df)
    subject_df.to_csv(OUT_DIR / "subject_metrics.csv", index=False)
    results.to_csv(OUT_DIR / "metric_test_results.csv", index=False)
    write_report(results)
    print(f"Wrote {OUT_DIR / 'subject_metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'metric_test_results.csv'}")
    print(f"Wrote {OUT_DIR / 'report.md'}")
    print(results.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
