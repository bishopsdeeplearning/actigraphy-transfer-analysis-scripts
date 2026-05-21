from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE = Path(r"C:\shared\acc")
PARQUET_DIR = BASE / "ds006131_parquet"
OUT_DIR = BASE / "ds006131_results"
SUBJECTS = ["sub-23931", "sub-20966"]


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    curves = []
    for subject in SUBJECTS:
        path = PARQUET_DIR / f"{subject}_page_summary.parquet"
        df = pd.read_parquet(path)
        if "n_valid_hours" in df.columns:
            df = df[pd.to_numeric(df["n_valid_hours"], errors="coerce").fillna(0) > 0].copy()
        curve = (
            df.groupby(["bin15", "hour"], as_index=False)["mean_acc_xyz_std"]
            .mean()
            .sort_values("bin15")
            .reset_index(drop=True)
        )
        curve["subject"] = subject
        curves.append(curve)

    curve_df = pd.concat(curves, ignore_index=True)
    out_csv = OUT_DIR / "ds006131_parquet_subject_mean_24h_curves.csv"
    out_png = OUT_DIR / "ds006131_parquet_subject_mean_24h_curves.png"
    curve_df.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    colors = {
        "sub-23931": "#0b3954",
        "sub-20966": "#c1121f",
    }
    for subject in SUBJECTS:
        sub = curve_df[curve_df["subject"] == subject]
        ax.plot(sub["hour"], sub["mean_acc_xyz_std"], label=subject, color=colors.get(subject), linewidth=2.2)

    ax.set_xlim(0, 23.75)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (hours)")
    ax.set_ylabel("Mean ACC xyz std")
    ax.set_title("ds006131: Mean 24-Hour Curves from Cached Parquet Subjects")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_csv}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
