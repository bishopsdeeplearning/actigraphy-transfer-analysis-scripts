from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(r"C:\shared\acc\OBF-Psychiatric Dataset\OBF-Psychiatric Dataset")
OUTPUT_PATH = Path(r"C:\shared\acc\cohort_24h_activity_overlay.png")
COHORTS = ["adhd", "clinical", "control", "depression", "schizophrenia"]
COLORS = {
    "adhd": "#c0392b",
    "clinical": "#8e44ad",
    "control": "#1f4e79",
    "depression": "#d68910",
    "schizophrenia": "#148f77",
}


def subject_curve(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    curve = df.groupby("minute_of_day", as_index=False)["activity"].mean()
    return curve


def cohort_curve(cohort: str) -> tuple[pd.DataFrame, int]:
    subject_frames = []
    cohort_dir = BASE_DIR / cohort

    for path in sorted(cohort_dir.glob("*.csv")):
        curve = subject_curve(path).rename(columns={"activity": path.stem})
        subject_frames.append(curve)

    merged = subject_frames[0]
    for frame in subject_frames[1:]:
        merged = merged.merge(frame, on="minute_of_day", how="outer")

    merged = merged.sort_values("minute_of_day")
    value_cols = [col for col in merged.columns if col != "minute_of_day"]
    merged["mean_activity"] = merged[value_cols].mean(axis=1, skipna=True)
    return merged[["minute_of_day", "mean_activity"]], len(value_cols)


def main() -> None:
    plt.figure(figsize=(12, 7))

    summary = []
    for cohort in COHORTS:
        curve, n_subjects = cohort_curve(cohort)
        plt.plot(
            curve["minute_of_day"],
            curve["mean_activity"],
            label=f"{cohort} (n={n_subjects})",
            linewidth=2.2,
            color=COLORS[cohort],
        )
        summary.append((cohort, n_subjects, float(curve["mean_activity"].mean())))

    plt.title("Average 24-Hour Activity Curves by Cohort")
    plt.xlabel("Clock time")
    plt.ylabel("Mean activity")
    plt.xlim(0, 1439)
    plt.xticks([0, 360, 720, 1080, 1439], ["00:00", "06:00", "12:00", "18:00", "23:59"])
    plt.grid(True, alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")

    print(f"Saved {OUTPUT_PATH}")
    for cohort, n_subjects, mean_activity in summary:
        print(cohort, n_subjects, round(mean_activity, 2))


if __name__ == "__main__":
    main()
