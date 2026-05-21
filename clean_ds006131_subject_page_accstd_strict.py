from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUBJECT = "sub-20188"
BASE = Path(r"C:\shared\acc")
IN_PATH = BASE / "ds006131_results" / f"{SUBJECT}_page_level_accstd.parquet"
OUT_DIR = BASE / "ds006131_results"
ABS_THRESHOLD = 0.03


def main() -> None:
    df = pd.read_parquet(IN_PATH)
    clean = df[df["mean_acc_xyz_std"] <= ABS_THRESHOLD].copy()

    clean_parquet = OUT_DIR / f"{SUBJECT}_page_level_accstd_clean_abs003.parquet"
    clean_csv = OUT_DIR / f"{SUBJECT}_page_level_accstd_clean_abs003.csv"
    trials_csv = OUT_DIR / f"{SUBJECT}_daily_15min_accstd_trials_clean_abs003.csv"
    summary_csv = OUT_DIR / f"{SUBJECT}_page_level_accstd_clean_abs003_summary.csv"
    figure_path = OUT_DIR / f"{SUBJECT}_daily_15min_accstd_trials_clean_abs003.png"

    clean.to_parquet(clean_parquet, index=False)
    clean.to_csv(clean_csv, index=False)

    trials = (
        clean.groupby(["local_date", "bin15", "hour"], as_index=False)["mean_acc_xyz_std"]
        .mean()
        .sort_values(["local_date", "bin15"])
        .reset_index(drop=True)
    )
    trials.to_csv(trials_csv, index=False)

    summary = pd.DataFrame(
        [
            {
                "subject": SUBJECT,
                "raw_rows": int(len(df)),
                "clean_rows": int(len(clean)),
                "removed_rows": int(len(df) - len(clean)),
                "removed_fraction": float((len(df) - len(clean)) / len(df)),
                "absolute_threshold": ABS_THRESHOLD,
                "raw_median": float(df["mean_acc_xyz_std"].median()),
                "raw_p95": float(df["mean_acc_xyz_std"].quantile(0.95)),
                "raw_p99": float(df["mean_acc_xyz_std"].quantile(0.99)),
                "clean_max": float(clean["mean_acc_xyz_std"].max()),
                "clean_trial_max": float(trials["mean_acc_xyz_std"].max()) if len(trials) else float("nan"),
            }
        ]
    )
    summary.to_csv(summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    unique_days = trials["local_date"].drop_duplicates().tolist()
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(unique_days)))
    for color, day in zip(colors, unique_days):
        sub = trials[trials["local_date"] == day]
        ax.plot(sub["hour"], sub["mean_acc_xyz_std"], color=color, alpha=0.8, linewidth=1.1)

    ax.set_xlim(0, 23.75)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (hours)")
    ax.set_ylabel("Mean ACC xyz std")
    ax.set_title(f"{SUBJECT}: Daily 24-Hour ACC std Trials (Pages > 0.03 Removed)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {clean_parquet}")
    print(f"Saved: {clean_csv}")
    print(f"Saved: {trials_csv}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {figure_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
