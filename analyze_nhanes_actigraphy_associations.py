from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, spearmanr


PAX_DIR = Path(r"C:\shared\acc\nhanes_pax_extracted")
META_DIR = Path(r"C:\shared\acc\nhanes_metadata_extracted")
OUT_DIR = Path(r"C:\shared\acc\nhanes_actigraphy_associations")
CYCLES = ["G", "H"]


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


def tiny_to_zero(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        s = df[col]
        df[col] = np.where(np.abs(s) < 1e-70, 0.0, s)
    return df


def circular_rolling_mean(values: np.ndarray, window: int, mode: str) -> tuple[float, int]:
    doubled = np.concatenate([values, values])
    means = np.array([float(np.mean(doubled[i : i + window])) for i in range(24)])
    if mode == "min":
        idx = int(np.argmin(means))
        return float(means[idx]), idx
    idx = int(np.argmax(means))
    return float(means[idx]), idx


def entropy_norm(values: np.ndarray) -> float:
    total = float(np.sum(values))
    if total <= 0:
        return float("nan")
    p = values / total
    return float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(values)))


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


def load_pax() -> pd.DataFrame:
    day_frames = []
    hr_frames = []
    hd_frames = []
    for cycle in CYCLES:
        day = tiny_to_zero(pd.read_parquet(PAX_DIR / f"PAXDAY_{cycle}.parquet"))
        hr = tiny_to_zero(pd.read_parquet(PAX_DIR / f"PAXHR_{cycle}.parquet"))
        hd = tiny_to_zero(pd.read_parquet(PAX_DIR / f"PAXHD_{cycle}.parquet"))
        day["cycle"] = cycle
        hr["cycle"] = cycle
        hd["cycle"] = cycle
        day_frames.append(day)
        hr_frames.append(hr)
        hd_frames.append(hd)

    day = pd.concat(day_frames, ignore_index=True)
    hr = pd.concat(hr_frames, ignore_index=True)
    hd = pd.concat(hd_frames, ignore_index=True)
    hd = hd[hd["PAXSTS"] == 1].copy()

    # Keep participants with usable PAM data and adequate wear time.
    day = day[day["PAXVMD"] >= 600].copy()
    hr = hr[hr["PAXVMH"] > 0].copy()

    day["SEQN"] = day["SEQN"].astype(int)
    hr["SEQN"] = hr["SEQN"].astype(int)
    hd["SEQN"] = hd["SEQN"].astype(int)

    subject_rows = []
    for seqn, sub_day in day.groupby("SEQN"):
        sub_hr = hr[hr["SEQN"] == seqn].copy()
        if sub_hr.empty:
            continue

        sub_hr = sub_hr.sort_values(["PAXDAYH", "PAXSSNHP"]).copy()
        sub_hr["clock_hour"] = sub_hr.groupby("PAXDAYH").cumcount()
        hour_profile = sub_hr.groupby("clock_hour")["PAXMTSH"].mean().reindex(range(24), fill_value=np.nan)
        if hour_profile.notna().sum() < 12:
            continue

        quiet_val = float(hour_profile.min())
        active_val = float(hour_profile.max())
        quiet_hour = int(hour_profile.idxmin())
        active_hour = int(hour_profile.idxmax())
        l5_mean, l5_start = circular_rolling_mean(hour_profile.fillna(hour_profile.mean()).to_numpy(dtype=float), 5, "min")
        m10_mean, m10_start = circular_rolling_mean(hour_profile.fillna(hour_profile.mean()).to_numpy(dtype=float), 10, "max")
        ra = float((m10_mean - l5_mean) / (m10_mean + l5_mean)) if (m10_mean + l5_mean) > 0 else float("nan")

        daytime_mean = float(hour_profile.loc[8:19].mean())
        nighttime_mean = float(pd.concat([hour_profile.loc[0:5], hour_profile.loc[22:23]]).mean())

        subject_rows.append(
            {
                "SEQN": seqn,
                "cycle": sub_day["cycle"].iloc[0],
                "n_valid_days": int(len(sub_day)),
                "mean_daily_activity": float(sub_day["PAXAISMD"].mean()),
                "sd_daily_activity": float(sub_day["PAXAISMD"].std(ddof=1)),
                "cv_daily_activity": float(sub_day["PAXAISMD"].std(ddof=1) / sub_day["PAXAISMD"].mean()) if len(sub_day) > 1 and sub_day["PAXAISMD"].mean() > 0 else float("nan"),
                "mean_movement_score": float(sub_day["PAXMTSD"].mean()),
                "mean_valid_minutes": float(sub_day["PAXVMD"].mean()),
                "mean_sleep_minutes": float(sub_day["PAXSWMD"].mean()),
                "mean_wake_minutes": float(sub_day["PAXWWMD"].mean()),
                "quietest_hour_value": quiet_val,
                "quietest_hour_clock": quiet_hour,
                "active_hour_value": active_val,
                "active_hour_clock": active_hour,
                "active_quiet_amplitude": float(active_val - quiet_val),
                "l5_mean": l5_mean,
                "m10_mean": m10_mean,
                "relative_amplitude": ra,
                "daytime_mean": daytime_mean,
                "nighttime_mean": nighttime_mean,
                "day_night_ratio": float(daytime_mean / (nighttime_mean + 1e-9)),
                "hourly_entropy": entropy_norm(hour_profile.fillna(0).to_numpy(dtype=float)),
            }
        )

    out = pd.DataFrame(subject_rows)
    # Filter to subjects present in header file with valid status.
    out = out[out["SEQN"].isin(hd["SEQN"])].copy()
    return out


def recode_nhanes() -> pd.DataFrame:
    demo = []
    dpq = []
    slq = []
    bmx = []
    bpx = []
    diq = []

    for cycle in CYCLES:
        demo_df = tiny_to_zero(pd.read_parquet(META_DIR / f"DEMO_{cycle}.parquet"))
        demo_df["cycle"] = cycle
        demo.append(demo_df)

        dpq_df = tiny_to_zero(pd.read_parquet(META_DIR / f"DPQ_{cycle}.parquet"))
        for col in [c for c in dpq_df.columns if c.startswith("DPQ0") and c != "DPQ100"]:
            dpq_df[col] = dpq_df[col].replace({7: np.nan, 9: np.nan})
        dpq_df["phq9_total"] = dpq_df[[c for c in dpq_df.columns if c.startswith("DPQ0") and c != "DPQ100"]].sum(axis=1, min_count=9)
        dpq_df["depression_positive"] = np.where(dpq_df["phq9_total"].notna(), (dpq_df["phq9_total"] >= 10).astype(float), np.nan)
        dpq_df["cycle"] = cycle
        dpq.append(dpq_df[["SEQN", "phq9_total", "depression_positive", "cycle"]])

        slq_df = tiny_to_zero(pd.read_parquet(META_DIR / f"SLQ_{cycle}.parquet"))
        slq_df["SLD010H"] = slq_df["SLD010H"].replace({77: np.nan, 99: np.nan})
        slq_df["SLQ050"] = slq_df["SLQ050"].replace({7: np.nan, 9: np.nan})
        slq_df["SLQ060"] = slq_df["SLQ060"].replace({7: np.nan, 9: np.nan})
        slq_df["sleep_hours"] = slq_df["SLD010H"]
        slq_df["sleep_trouble"] = slq_df["SLQ050"].map({1.0: 1.0, 2.0: 0.0})
        slq_df["sleep_disorder"] = slq_df["SLQ060"].map({1.0: 1.0, 2.0: 0.0})
        slq_df["cycle"] = cycle
        slq.append(slq_df[["SEQN", "sleep_hours", "sleep_trouble", "sleep_disorder", "cycle"]])

        bmx_df = tiny_to_zero(pd.read_parquet(META_DIR / f"BMX_{cycle}.parquet"))
        bmx_df["obesity"] = np.where(bmx_df["BMXBMI"].notna(), (bmx_df["BMXBMI"] >= 30).astype(float), np.nan)
        bmx_df["cycle"] = cycle
        bmx.append(bmx_df[["SEQN", "BMXBMI", "BMXWAIST", "obesity", "cycle"]])

        bpx_df = tiny_to_zero(pd.read_parquet(META_DIR / f"BPX_{cycle}.parquet"))
        sys_cols = [c for c in bpx_df.columns if c.startswith("BPXSY")]
        dia_cols = [c for c in bpx_df.columns if c.startswith("BPXDI")]
        bpx_df["systolic_avg"] = bpx_df[sys_cols].mean(axis=1)
        bpx_df["diastolic_avg"] = bpx_df[dia_cols].mean(axis=1)
        bpx_df["hypertension"] = np.where(
            bpx_df["systolic_avg"].notna() & bpx_df["diastolic_avg"].notna(),
            ((bpx_df["systolic_avg"] >= 130) | (bpx_df["diastolic_avg"] >= 80)).astype(float),
            np.nan,
        )
        bpx_df["cycle"] = cycle
        bpx.append(bpx_df[["SEQN", "systolic_avg", "diastolic_avg", "hypertension", "cycle"]])

        diq_df = tiny_to_zero(pd.read_parquet(META_DIR / f"DIQ_{cycle}.parquet"))
        diq_df["DIQ010"] = diq_df["DIQ010"].replace({7: np.nan, 9: np.nan})
        diq_df["diabetes_yes"] = diq_df["DIQ010"].map({1.0: 1.0, 2.0: 0.0})
        diq_df["cycle"] = cycle
        diq.append(diq_df[["SEQN", "DIQ010", "diabetes_yes", "cycle"]])

    demo = pd.concat(demo, ignore_index=True)
    demo["female"] = demo["RIAGENDR"].map({1.0: 0.0, 2.0: 1.0})
    demo["race_ethnicity"] = demo["RIDRETH1"].map({
        1.0: "MexicanAmerican",
        2.0: "OtherHispanic",
        3.0: "NonHispanicWhite",
        4.0: "NonHispanicBlack",
        5.0: "OtherRace",
    })
    demo = demo[["SEQN", "cycle", "RIDAGEYR", "female", "race_ethnicity", "INDFMPIR"]].rename(
        columns={"RIDAGEYR": "age_years", "INDFMPIR": "income_pir"}
    )

    merged = demo
    for df in [pd.concat(dpq), pd.concat(slq), pd.concat(bmx), pd.concat(bpx), pd.concat(diq)]:
        merged = merged.merge(df, on=["SEQN", "cycle"], how="left")
    merged["SEQN"] = merged["SEQN"].astype(int)
    return merged


def build_analysis() -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    pax = load_pax()
    meta = recode_nhanes()
    df = pax.merge(meta, on=["SEQN", "cycle"], how="left")

    actigraphy_metrics = [
        "mean_daily_activity",
        "sd_daily_activity",
        "cv_daily_activity",
        "mean_movement_score",
        "quietest_hour_value",
        "active_hour_value",
        "active_quiet_amplitude",
        "l5_mean",
        "m10_mean",
        "relative_amplitude",
        "daytime_mean",
        "nighttime_mean",
        "day_night_ratio",
        "hourly_entropy",
    ]
    continuous_vars = [
        "age_years",
        "income_pir",
        "phq9_total",
        "sleep_hours",
        "BMXBMI",
        "BMXWAIST",
        "systolic_avg",
        "diastolic_avg",
    ]
    binary_vars = [
        "female",
        "depression_positive",
        "sleep_trouble",
        "sleep_disorder",
        "obesity",
        "hypertension",
        "diabetes_yes",
    ]
    categorical_vars = ["race_ethnicity"]
    return df, actigraphy_metrics, continuous_vars + binary_vars + categorical_vars, continuous_vars


def test_associations(
    df: pd.DataFrame, actigraphy_metrics: list[str], all_vars: list[str], continuous_vars: list[str]
) -> pd.DataFrame:
    results = []
    continuous_set = set(continuous_vars)

    for var in all_vars:
        for metric in actigraphy_metrics:
            sub = df[[var, metric]].dropna().copy()
            if len(sub) < 80:
                continue

            if var in continuous_set:
                rho, p = spearmanr(sub[var], sub[metric], nan_policy="omit")
                results.append(
                    {
                        "variable": var,
                        "metric": metric,
                        "test_type": "spearman",
                        "n": int(len(sub)),
                        "statistic": float(rho),
                        "p_value": float(p),
                        "effect_label": "rho",
                        "effect_value": float(rho),
                    }
                )
            elif var == "race_ethnicity":
                counts = sub[var].value_counts()
                keep = counts[counts >= 30].index
                sub = sub[sub[var].isin(keep)]
                groups = [g[metric] for _, g in sub.groupby(var)]
                if len(groups) < 3 or min(len(g) for g in groups) < 30:
                    continue
                f, p = f_oneway(*groups)
                results.append(
                    {
                        "variable": var,
                        "metric": metric,
                        "test_type": "anova",
                        "n": int(len(sub)),
                        "statistic": float(f),
                        "p_value": float(p),
                        "effect_label": "eta_squared",
                        "effect_value": eta_squared(groups),
                    }
                )
            else:
                counts = sub[var].value_counts()
                sub = sub[sub[var].isin([0.0, 1.0])]
                counts = sub[var].value_counts()
                if set(counts.index.tolist()) != {0.0, 1.0} or counts.min() < 30:
                    continue
                groups = [sub.loc[sub[var] == 0.0, metric], sub.loc[sub[var] == 1.0, metric]]
                f, p = f_oneway(*groups)
                results.append(
                    {
                        "variable": var,
                        "metric": metric,
                        "test_type": "binary_anova",
                        "n": int(len(sub)),
                        "statistic": float(f),
                        "p_value": float(p),
                        "effect_label": "eta_squared",
                        "effect_value": eta_squared(groups),
                    }
                )

    out = pd.DataFrame(results).sort_values("p_value").reset_index(drop=True)
    out["q_value_bh"] = bh_fdr(out["p_value"].tolist())
    out["significant_fdr_0_05"] = out["q_value_bh"] < 0.05
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, metrics, all_vars, continuous_vars = build_analysis()
    results = test_associations(df, metrics, all_vars, continuous_vars)
    df.to_csv(OUT_DIR / "nhanes_pam_merged_subject_table.csv", index=False)
    results.to_csv(OUT_DIR / "association_results.csv", index=False)

    summary_lines = []
    summary_lines.append("# NHANES PAM Associations")
    summary_lines.append("")
    summary_lines.append(f"- Subject rows: {len(df)}")
    summary_lines.append(f"- Actigraphy metrics tested: {len(metrics)}")
    summary_lines.append(f"- Variables tested: {len(all_vars)}")
    summary_lines.append(f"- Total association tests: {len(results)}")
    summary_lines.append(f"- FDR-significant associations: {int(results['significant_fdr_0_05'].sum())}")
    summary_lines.append("")
    summary_lines.append("## Top Associations")
    summary_lines.append("")
    for _, row in results.head(25).iterrows():
        summary_lines.append(
            f"- `{row['variable']}` vs `{row['metric']}`: p={row['p_value']:.3g}, q={row['q_value_bh']:.3g}, "
            f"{row['effect_label']}={row['effect_value']:.3f}, n={int(row['n'])}, test={row['test_type']}"
        )
    (OUT_DIR / "report.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"Wrote {OUT_DIR / 'nhanes_pam_merged_subject_table.csv'}")
    print(f"Wrote {OUT_DIR / 'association_results.csv'}")
    print(f"Wrote {OUT_DIR / 'report.md'}")
    print(results.head(25).to_string(index=False))


if __name__ == "__main__":
    main()
