from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import f_oneway


BASE_DIR = Path(r"C:\shared\acc\OBF-Psychiatric Dataset\OBF-Psychiatric Dataset")
OUTPUT_PATH = Path(r"C:\shared\acc\extreme_hour_activity_bars.png")
SUMMARY_PATH = Path(r"C:\shared\acc\extreme_hour_activity_summary.csv")
COHORTS = ["adhd", "clinical", "control", "depression", "schizophrenia"]
COLORS = {
    "adhd": "#c0392b",
    "clinical": "#8e44ad",
    "control": "#1f4e79",
    "depression": "#d68910",
    "schizophrenia": "#148f77",
}


def subject_hour_profile(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    profile = df.groupby("hour", as_index=False)["activity"].mean().sort_values("hour")
    return profile


def collect_subject_extrema() -> pd.DataFrame:
    rows = []
    for cohort in COHORTS:
        for path in sorted((BASE_DIR / cohort).glob("*.csv")):
            profile = subject_hour_profile(path)
            quiet_idx = profile["activity"].idxmin()
            active_idx = profile["activity"].idxmax()
            quiet_row = profile.loc[quiet_idx]
            active_row = profile.loc[active_idx]
            rows.append(
                {
                    "cohort": cohort,
                    "subject": path.stem,
                    "quietest_hour": int(quiet_row["hour"]),
                    "quietest_value": float(quiet_row["activity"]),
                    "active_hour": int(active_row["hour"]),
                    "active_value": float(active_row["activity"]),
                }
            )
    return pd.DataFrame(rows)


def sem(series: pd.Series) -> float:
    return float(series.std(ddof=1) / (len(series) ** 0.5))


def add_bar_panel(ax, summary: pd.DataFrame, value_col: str, title: str, p_value: float) -> None:
    x = range(len(summary))
    ax.bar(
        list(x),
        summary["mean_value"],
        yerr=summary["sem_value"],
        capsize=4,
        color=[COLORS[c] for c in summary["cohort"]],
        alpha=0.9,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["cohort"], rotation=20)
    ax.set_ylabel("Mean activity")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.98,
        0.96,
        f"ANOVA p = {p_value:.3g}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )


def summarize(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    grouped = df.groupby("cohort")[value_col]
    summary = (
        grouped.agg(mean_value="mean", n="count")
        .reset_index()
        .sort_values("cohort", key=lambda s: s.map({c: i for i, c in enumerate(COHORTS)}))
    )
    summary["sem_value"] = summary["cohort"].map(grouped.apply(sem).to_dict())
    return summary


def main() -> None:
    extrema = collect_subject_extrema()
    extrema.to_csv(SUMMARY_PATH, index=False)

    quiet_groups = [extrema.loc[extrema["cohort"] == cohort, "quietest_value"] for cohort in COHORTS]
    active_groups = [extrema.loc[extrema["cohort"] == cohort, "active_value"] for cohort in COHORTS]
    quiet_p = float(f_oneway(*quiet_groups).pvalue)
    active_p = float(f_oneway(*active_groups).pvalue)

    quiet_summary = summarize(extrema, "quietest_value")
    active_summary = summarize(extrema, "active_value")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    add_bar_panel(axes[0], quiet_summary, "quietest_value", "Quietest Hour by Cohort", quiet_p)
    add_bar_panel(axes[1], active_summary, "active_value", "Most Active Hour by Cohort", active_p)
    axes[0].set_xlabel("Cohort")
    axes[1].set_xlabel("Cohort")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")

    print(f"Saved {OUTPUT_PATH}")
    print(f"Saved {SUMMARY_PATH}")
    print("quiet_p", quiet_p)
    print("active_p", active_p)
    print(quiet_summary.to_string(index=False))
    print(active_summary.to_string(index=False))


if __name__ == "__main__":
    main()
