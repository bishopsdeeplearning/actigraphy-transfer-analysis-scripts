from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUBJECT = "sub-20188"
BASE = Path(r"C:\shared\acc")
PAGE_PARQUET = BASE / "ds006131_results" / f"{SUBJECT}_page_level_accstd.parquet"
GGIR_DAY = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "derivatives" / "ggir" / SUBJECT / "actigraphy" / f"{SUBJECT}_level-day_desc-deviceinfo_actigraphy.tsv"
OUT_DIR = BASE / "ds006131_results"
ABS_THRESHOLD = 0.03


def main() -> None:
    page = pd.read_parquet(PAGE_PARQUET)
    wear = pd.read_csv(GGIR_DAY, sep="\t")
    valid_days = wear.loc[pd.to_numeric(wear["n_valid_hours"], errors="coerce") > 0, "calendar_date"].astype(str).tolist()

    clean = page[(page["local_date"].isin(valid_days)) & (page["mean_acc_xyz_std"] <= ABS_THRESHOLD)].copy()

    trials = (
        clean.groupby(["local_date", "bin15", "hour"], as_index=False)["mean_acc_xyz_std"]
        .mean()
        .sort_values(["local_date", "bin15"])
        .reset_index(drop=True)
    )

    trials_csv = OUT_DIR / f"{SUBJECT}_validwear_daily_15min_accstd_trials.csv"
    summary_csv = OUT_DIR / f"{SUBJECT}_validwear_daily_15min_accstd_trials_summary.csv"
    figure_path = OUT_DIR / f"{SUBJECT}_validwear_daily_15min_accstd_trials.png"

    trials.to_csv(trials_csv, index=False)

    summary = (
        clean.groupby("local_date", as_index=False)
        .agg(
            page_rows=("page_index", "size"),
            mean_acc_xyz_std=("mean_acc_xyz_std", "mean"),
            min_time=("timestamp_local", "min"),
            max_time=("timestamp_local", "max"),
        )
        .sort_values("local_date")
        .reset_index(drop=True)
    )
    summary["recording_hours"] = (
        pd.to_datetime(summary["max_time"]) - pd.to_datetime(summary["min_time"])
    ).dt.total_seconds() / 3600.0
    summary.to_csv(summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    days = trials["local_date"].drop_duplicates().tolist()
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(days)))
    for color, day in zip(colors, days):
        sub = trials[trials["local_date"] == day]
        ax.plot(sub["hour"], sub["mean_acc_xyz_std"], color=color, linewidth=1.6, alpha=0.9, label=day)

    ax.set_xlim(0, 23.75)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (hours)")
    ax.set_ylabel("Mean ACC xyz std")
    ax.set_title(f"{SUBJECT}: Valid-Wear Daily 24-Hour ACC std Trials")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Date", fontsize=8, title_fontsize=9, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {trials_csv}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {figure_path}")
    print("Valid wear days:", valid_days)


if __name__ == "__main__":
    main()
