from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway


BASE_DIR = Path(r"C:\shared\acc\doi_10_5061_dryad_0k6djhb1f__v20220124")
OUT_DIR = Path(r"C:\shared\acc\dryad_acute_metric_analysis")
GROUPS = {"CTRL": "control", "INSM": "insomnia"}
MINUTES_PER_DAY = 1440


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
    if len(arrays) < 2:
        return float("nan")
    grand = np.concatenate(arrays)
    grand_mean = float(np.mean(grand))
    ss_between = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in arrays)
    ss_total = float(np.sum((grand - grand_mean) ** 2))
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    x = a.dropna().to_numpy(dtype=float)
    y = b.dropna().to_numpy(dtype=float)
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    sx = np.var(x, ddof=1)
    sy = np.var(y, ddof=1)
    pooled = ((len(x) - 1) * sx + (len(y) - 1) * sy) / (len(x) + len(y) - 2)
    if pooled <= 0:
        return float("nan")
    return float((np.mean(y) - np.mean(x)) / math.sqrt(pooled))


def circular_rolling_mean(values: np.ndarray, window: int, mode: str) -> tuple[float, int]:
    doubled = np.concatenate([values, values])
    means = []
    for start in range(24):
        means.append(float(np.mean(doubled[start : start + window])))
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


def read_subject_from_zip(zip_path: Path, member_name: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        text = z.read(member_name).decode("utf-8", errors="replace")
    values = pd.to_numeric(pd.Series(text.splitlines()).str.strip().str.rstrip("."), errors="coerce").dropna().to_numpy(dtype=float)
    n_days = len(values) // MINUTES_PER_DAY
    trimmed = values[: n_days * MINUTES_PER_DAY]
    if len(trimmed) == 0:
        raise ValueError(f"No full days found in {member_name}")
    minute_index = np.arange(len(trimmed))
    df = pd.DataFrame(
        {
            "activity": trimmed,
            "day_index": (minute_index // MINUTES_PER_DAY).astype(int),
            "minute_of_day": (minute_index % MINUTES_PER_DAY).astype(int),
        }
    )
    df["hour"] = (df["minute_of_day"] // 60).astype(int)
    df["active_binary"] = (df["activity"] > 0).astype(int)
    return df


def subject_metrics(zip_path: Path, member_name: str, group_name: str) -> dict[str, float | str]:
    df = read_subject_from_zip(zip_path, member_name)

    hourly_profile = df.groupby("hour")["activity"].mean().reindex(range(24))
    daily = df.groupby("day_index").agg(
        activity_total=("activity", "sum"),
        activity_mean=("activity", "mean"),
        pct_zero=("active_binary", lambda x: 1 - float(np.mean(x))),
    )
    daily_hourly = (
        df.groupby(["day_index", "hour"])["activity"].mean().reset_index().pivot(index="day_index", columns="hour", values="activity")
    )

    timestamps = pd.date_range("2000-01-01", periods=len(df), freq="min")
    hourly_series = pd.Series(df["activity"].to_numpy(dtype=float), index=timestamps).resample("1h").mean()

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

    daily_quiet_hour = daily_hourly.idxmin(axis=1)
    daily_active_hour = daily_hourly.idxmax(axis=1)
    daily_quiet_value = daily_hourly.min(axis=1)
    daily_active_value = daily_hourly.max(axis=1)
    quiet_hour_consistency = float(daily_quiet_hour.std(ddof=1)) if len(daily_quiet_hour) > 1 else float("nan")
    active_hour_consistency = float(daily_active_hour.std(ddof=1)) if len(daily_active_hour) > 1 else float("nan")
    quiet_value_consistency = float(daily_quiet_value.std(ddof=1)) if len(daily_quiet_value) > 1 else float("nan")
    active_value_consistency = float(daily_active_value.std(ddof=1)) if len(daily_active_value) > 1 else float("nan")

    nighttime_mask = df["hour"].isin([0, 1, 2, 3, 4, 5])
    daytime_mean = float(hourly_profile.loc[8:19].mean())
    nighttime_mean = float(pd.concat([hourly_profile.loc[0:5], hourly_profile.loc[22:23]]).mean())
    morning_mean = float(hourly_profile.loc[6:11].mean())
    evening_mean = float(hourly_profile.loc[18:23].mean())
    total_activity = float(df["activity"].sum())

    return {
        "group": group_name,
        "subject": Path(member_name).stem,
        "source_member": member_name,
        "n_minutes": int(len(df)),
        "n_days_full": int(df["day_index"].nunique()),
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
        "daily_total_cv": float(daily["activity_total"].std(ddof=1) / daily["activity_total"].mean())
        if len(daily) > 1 and daily["activity_total"].mean() > 0
        else float("nan"),
        "daily_mean_cv": float(daily["activity_mean"].std(ddof=1) / daily["activity_mean"].mean())
        if len(daily) > 1 and daily["activity_mean"].mean() > 0
        else float("nan"),
        "daily_pct_zero_cv": float(daily["pct_zero"].std(ddof=1) / daily["pct_zero"].mean())
        if len(daily) > 1 and daily["pct_zero"].mean() > 0
        else float("nan"),
        "quiet_hour_consistency": quiet_hour_consistency,
        "active_hour_consistency": active_hour_consistency,
        "quiet_value_consistency": quiet_value_consistency,
        "active_value_consistency": active_value_consistency,
        "mean_active_bout_min": float(np.mean(active_runs)) if len(active_runs) else float("nan"),
        "mean_inactive_bout_min": float(np.mean(inactive_runs)) if len(inactive_runs) else float("nan"),
        "longest_inactive_bout_hours": float(np.max(inactive_runs) / 60) if len(inactive_runs) else float("nan"),
        "transition_rate": float(np.mean(np.abs(np.diff(df["active_binary"].to_numpy(dtype=int))))) if len(df) > 1 else float("nan"),
    }


def list_members(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        return [name for name in z.namelist() if name.lower().endswith(".txt")]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, float | str]] = []
    group_counts: dict[str, int] = {}
    for folder_name, group_name in GROUPS.items():
        zip_path = BASE_DIR / f"{folder_name}.zip"
        members = list_members(zip_path)
        group_counts[group_name] = len(members)
        for member in members:
            records.append(subject_metrics(zip_path, member, group_name))

    subject_df = pd.DataFrame(records).sort_values(["group", "subject"]).reset_index(drop=True)
    subject_path = OUT_DIR / "subject_metrics.csv"
    subject_df.to_csv(subject_path, index=False)

    metric_cols = [c for c in subject_df.columns if c not in {"group", "subject", "source_member"}]
    metric_cols = [c for c in metric_cols if c not in {"n_minutes", "n_days_full"}]

    results = []
    ctrl = subject_df[subject_df["group"] == "control"]
    insm = subject_df[subject_df["group"] == "insomnia"]
    for metric in metric_cols:
        a = ctrl[metric].dropna()
        b = insm[metric].dropna()
        if len(a) < 2 or len(b) < 2:
            continue
        stat, p = f_oneway(a, b)
        results.append(
            {
                "metric": metric,
                "n_control": int(len(a)),
                "n_insomnia": int(len(b)),
                "control_mean": float(a.mean()),
                "control_sem": sem(a),
                "insomnia_mean": float(b.mean()),
                "insomnia_sem": sem(b),
                "anova_f": float(stat),
                "p_value": float(p),
                "eta_squared": eta_squared([a, b]),
                "cohens_d_insomnia_minus_control": cohens_d(a, b),
            }
        )

    results_df = pd.DataFrame(results).sort_values("p_value").reset_index(drop=True)
    results_df["q_value"] = bh_fdr(results_df["p_value"].tolist())
    results_df = results_df.sort_values(["q_value", "p_value", "metric"]).reset_index(drop=True)
    results_path = OUT_DIR / "metric_test_results.csv"
    results_df.to_csv(results_path, index=False)

    sig = results_df[results_df["q_value"] < 0.05].copy()
    nominal = results_df[(results_df["p_value"] < 0.05) & (results_df["q_value"] >= 0.05)].copy()

    top_lines = []
    for _, row in results_df.head(12).iterrows():
        direction = "higher in insomnia" if row["insomnia_mean"] > row["control_mean"] else "lower in insomnia"
        top_lines.append(
            f"- `{row['metric']}`: p={row['p_value']:.3g}, q={row['q_value']:.3g}, eta^2={row['eta_squared']:.3f}, {direction}"
        )

    report = [
        "# Dryad Acute Insomnia Metric Analysis",
        "",
        "## Dataset",
        "",
        f"- Source: `{BASE_DIR}`",
        f"- Controls: `{group_counts.get('control', 0)}` subjects",
        f"- Insomnia: `{group_counts.get('insomnia', 0)}` subjects",
        "- Format: minute-level activity counts in plain-text series, pre-aligned to midnight",
        "",
        "## Method",
        "",
        "- Split each subject series into full 1440-minute days",
        "- Computed the same actigraphy-style subject metrics used previously: activity level, rhythm amplitude, timing, fragmentation, variability, and regularity metrics",
        "- Compared `control` versus `insomnia` at the subject level with one-way ANOVA",
        "- Adjusted for multiple testing with Benjamini-Hochberg FDR",
        "",
        "## Main Result",
        "",
        f"- Metrics tested: `{len(results_df)}`",
        f"- FDR-significant metrics (`q < 0.05`): `{len(sig)}`",
        f"- Nominal-only metrics (`p < 0.05` but `q >= 0.05`): `{len(nominal)}`",
        "",
        "## Top Metrics",
        "",
        *top_lines,
        "",
    ]

    if len(sig):
        report.extend(
            [
                "## FDR-Significant Metrics",
                "",
                *[
                    f"- `{row.metric}`: control={row.control_mean:.2f} +/- {row.control_sem:.2f}, insomnia={row.insomnia_mean:.2f} +/- {row.insomnia_sem:.2f}, p={row.p_value:.3g}, q={row.q_value:.3g}, eta^2={row.eta_squared:.3f}"
                    for row in sig.itertuples()
                ],
                "",
            ]
        )
    if len(nominal):
        report.extend(
            [
                "## Nominal But Not FDR-Significant",
                "",
                *[
                    f"- `{row.metric}`: control={row.control_mean:.2f} +/- {row.control_sem:.2f}, insomnia={row.insomnia_mean:.2f} +/- {row.insomnia_sem:.2f}, p={row.p_value:.3g}, q={row.q_value:.3g}"
                    for row in nominal.head(12).itertuples()
                ],
                "",
            ]
        )

    report.extend(
        [
            "## Files",
            "",
            f"- Subject metrics: `{subject_path}`",
            f"- Test results: `{results_path}`",
        ]
    )

    report_path = OUT_DIR / "report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print(f"Saved {subject_path}")
    print(f"Saved {results_path}")
    print(f"Saved {report_path}")
    print(results_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
