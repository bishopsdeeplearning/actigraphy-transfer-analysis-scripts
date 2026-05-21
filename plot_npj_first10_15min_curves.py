from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd


BASE = Path(r"C:\shared\acc")
CURVES = BASE / "npj_dataset" / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv"
OUT_DIR = BASE / "npj_results"
OUT_DIR.mkdir(exist_ok=True)


def natural_key(subject: str):
    m = re.match(r"s(\d+)$", subject)
    return int(m.group(1)) if m else subject


def main() -> None:
    df = pd.read_csv(CURVES)
    subjects = sorted(df["subject"].unique(), key=natural_key)[:10]
    sub = df[df["subject"].isin(subjects)].copy()
    sub["clock_hour"] = sub["bin15"] / 4.0
    sub.to_csv(OUT_DIR / "npj_first10_15min_curves.csv", index=False)

    fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, subject in zip(axes, subjects):
        cur = sub[sub["subject"] == subject].sort_values("bin15")
        ax.plot(cur["clock_hour"], cur["mean_acc_xyz_std"], color="#0b3954", linewidth=1.8)
        ax.set_title(subject)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, 23.75)
        ax.set_xticks([0, 6, 12, 18, 24])

    for ax in axes[10:]:
        ax.axis("off")

    for ax in axes[:]:
        ax.label_outer()
    axes[0].set_ylabel("Mean acc xyz std")
    axes[5].set_ylabel("Mean acc xyz std")
    for ax in axes[5:10]:
        ax.set_xlabel("Clock hour")

    fig.suptitle("NPJ First 10 Subjects: 15-Minute Mean Activity Curves")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "npj_first10_15min_curves.png", dpi=180)
    plt.close(fig)

    print(f"Saved: {OUT_DIR / 'npj_first10_15min_curves.csv'}")
    print(f"Saved: {OUT_DIR / 'npj_first10_15min_curves.png'}")


if __name__ == "__main__":
    main()
