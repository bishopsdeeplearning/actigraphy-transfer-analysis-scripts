from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(r"C:\shared\acc\OBF-Psychiatric Dataset\OBF-Psychiatric Dataset")
CONTROL_DIR = BASE_DIR / "control"
OUTPUT_PATH = Path(r"C:\shared\acc\control_24h_activity_panel.png")
SUBJECTS = [f"control_{i}" for i in range(1, 7)]


def subject_curve(subject: str) -> tuple[pd.DataFrame, int]:
    path = CONTROL_DIR / f"{subject}.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df["time_label"] = df["timestamp"].dt.strftime("%H:%M")

    curve = (
        df.groupby(["minute_of_day", "time_label"], as_index=False)["activity"]
        .mean()
        .sort_values("minute_of_day")
    )
    return curve, df["date"].nunique()


def main() -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, subject in zip(axes, SUBJECTS):
        curve, n_days = subject_curve(subject)
        ax.plot(curve["minute_of_day"], curve["activity"], color="#1f4e79", linewidth=1.5)
        ax.set_title(f"{subject} ({n_days} dates)")
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, 1439)
        ax.set_xticks([0, 360, 720, 1080, 1439])
        ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:59"], rotation=20)

    for ax in axes[::2]:
        ax.set_ylabel("Mean activity")
    for ax in axes[-2:]:
        ax.set_xlabel("Clock time")

    fig.suptitle("Control Subjects: Mean 24-Hour Activity Curves", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
