from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway


BASE_DIR = Path(r"C:\shared\acc\OBF-Psychiatric Dataset\OBF-Psychiatric Dataset")
OUT_DIR = Path(r"C:\shared\acc\obf_metric_analysis")
COHORTS = ["adhd", "clinical", "control", "depression", "schizophrenia"]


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


def subject_metrics(path: Path, cohort: str) -> dict[str, float | str]:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["hour"] = df["timestamp"].dt.hour
    df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df["active_binary"] = (df["activity"] > 0).astype(int)

    hourly_profile = df.groupby("hour")["activity"].mean().reindex(range(24))
    minute_profile = df.groupby("minute_of_day")["activity"].mean().reindex(range(1440))
    daily = df.groupby("date").agg(
        activity_total=("activity", "sum"),
        activity_mean=("activity", "mean"),
        minute_count=("activity", "size"),
        pct_zero=("active_binary", lambda x: 1 - float(np.mean(x))),
    )
    valid_daily = daily[daily["minute_count"] >= 720].copy()

    daily_hourly = (
        df.groupby(["date", "hour"])["activity"].mean().reset_index().pivot(index="date", columns="hour", values="activity")
    )
    valid_dates = valid_daily.index.intersection(daily_hourly.index)
    daily_hourly = daily_hourly.loc[valid_dates]

    hourly_series = (
        df.set_index("timestamp")["activity"].resample("1h").mean()
    )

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
    hourly_entropy = float(
        -np.sum(hourly_distribution * np.log(hourly_distribution + 1e-12)) / np.log(24)
    )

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

    daytime_mean = float(hourly_profile.loc[8:19].mean())
    nighttime_mean = float(pd.concat([hourly_profile.loc[0:5], hourly_profile.loc[22:23]]).mean())
    morning_mean = float(hourly_profile.loc[6:11].mean())
    evening_mean = float(hourly_profile.loc[18:23].mean())
    total_activity = float(df["activity"].sum())
    nocturnal_fraction = float(df.loc[df["hour"].isin([0, 1, 2, 3, 4, 5]), "activity"].sum() / total_activity)

    metrics = {
        "cohort": cohort,
        "subject": path.stem,
        "n_rows": int(len(df)),
        "n_dates": int(df["date"].nunique()),
        "mean_activity": float(df["activity"].mean()),
        "sd_activity": float(df["activity"].std(ddof=1)),
        "pct_zero": float((df["activity"] == 0).mean() * 100),
        "median_activity": float(df["activity"].median()),
        "iqr_activity": float(df["activity"].quantile(0.75) - df["activity"].quantile(0.25)),
        "daytime_mean": daytime_mean,
        "nighttime_mean": nighttime_mean,
        "nocturnal_fraction": nocturnal_fraction,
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
    excluded = {"cohort", "subject", "n_rows", "n_dates"}
    return [c for c in df.columns if c not in excluded]


def analyze_metrics(subject_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for metric in metric_catalog(subject_df):
        groups = [subject_df.loc[subject_df["cohort"] == cohort, metric].dropna() for cohort in COHORTS]
        min_group_n = min(len(g) for g in groups)
        if min_group_n < 2:
            continue

        f_stat, p_value = f_oneway(*groups)
        summary = (
            subject_df.groupby("cohort")[metric]
            .agg(mean="mean", sd="std", n="count")
            .reindex(COHORTS)
        )
        summary["sem"] = subject_df.groupby("cohort")[metric].apply(sem).reindex(COHORTS)
        means = summary["mean"].to_dict()

        results.append(
            {
                "metric": metric,
                "f_stat": float(f_stat),
                "p_value": float(p_value),
                "eta_squared": eta_squared(groups),
                "min_group_n": int(min_group_n),
                "lowest_group": min(means, key=means.get),
                "lowest_mean": float(min(means.values())),
                "highest_group": max(means, key=means.get),
                "highest_mean": float(max(means.values())),
                **{f"{cohort}_mean": float(summary.loc[cohort, "mean"]) for cohort in COHORTS},
                **{f"{cohort}_sem": float(summary.loc[cohort, "sem"]) for cohort in COHORTS},
            }
        )

    result_df = pd.DataFrame(results).sort_values("p_value").reset_index(drop=True)
    result_df["q_value_bh"] = bh_fdr(result_df["p_value"].tolist())
    result_df["significant_fdr_0_05"] = result_df["q_value_bh"] < 0.05
    return result_df.sort_values(["q_value_bh", "p_value", "eta_squared"], ascending=[True, True, False]).reset_index(drop=True)


def write_report(results: pd.DataFrame) -> None:
    significant = results[results["significant_fdr_0_05"]].copy()
    top10 = results.head(10).copy()

    lines = []
    lines.append("# OBF Actigraphy Metric Sweep")
    lines.append("")
    lines.append(f"- Cohorts: {', '.join(COHORTS)}")
    lines.append(f"- Subject-level metrics tested: {len(results)}")
    lines.append(f"- FDR-significant metrics (q < 0.05): {len(significant)}")
    lines.append("")
    lines.append("## Top Metrics")
    lines.append("")
    for _, row in top10.iterrows():
        lines.append(
            f"- `{row['metric']}`: p={row['p_value']:.3g}, q={row['q_value_bh']:.3g}, eta²={row['eta_squared']:.3f}; "
            f"lowest={row['lowest_group']} ({row['lowest_mean']:.2f}), highest={row['highest_group']} ({row['highest_mean']:.2f})"
        )
    lines.append("")
    lines.append("## Significant Metrics")
    lines.append("")
    for _, row in significant.iterrows():
        lines.append(
            f"- `{row['metric']}`: p={row['p_value']:.3g}, q={row['q_value_bh']:.3g}, eta²={row['eta_squared']:.3f}; "
            f"lowest={row['lowest_group']} ({row['lowest_mean']:.2f}), highest={row['highest_group']} ({row['highest_mean']:.2f})"
        )

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort in COHORTS:
        for path in sorted((BASE_DIR / cohort).glob("*.csv")):
            print(f"Processing {cohort}/{path.name}")
            rows.append(subject_metrics(path, cohort))

    subject_df = pd.DataFrame(rows)
    results = analyze_metrics(subject_df)

    subject_df.to_csv(OUT_DIR / "subject_metrics.csv", index=False)
    results.to_csv(OUT_DIR / "metric_test_results.csv", index=False)
    write_report(results)

    print(f"Wrote {OUT_DIR / 'subject_metrics.csv'}")
    print(f"Wrote {OUT_DIR / 'metric_test_results.csv'}")
    print(f"Wrote {OUT_DIR / 'report.md'}")
    print(results.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
