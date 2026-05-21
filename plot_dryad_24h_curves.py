from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(
    r"C:\shared\acc\doi_10_5061_dryad_b8gtht7bh__v20210615\Supplementary_Material_Final\Supplementary Material_Final\Data"
)
OUT_DIR = Path(r"C:\shared\acc\dryad_actigraphy_extracted")
PLOT_PATH = Path(r"C:\shared\acc\dryad_24h_activity_panel.png")
SUBJECTS = {
    "CLIENT": [
        "C1014_Acit_1_week_1_15_05_2017_11_36_00_AM_New_Analysis.csv",
        "C1015_Acti1_Week_1_20_09_2016_4_25_00_PM_New_Analysis.csv",
        "C1022_Acti_1_Week_1_20_09_2016_1_18_00_PM_New_Analysis.csv",
    ],
    "PARTNER": [
        "P1014_Acti_1_week_1_15_05_2017_11_31_00_AM_New_Analysis.csv",
        "P1015_Acti1_Week1_20_09_2016_4_27_00_PM_New_Analysis.csv",
        "P1022_Acti1_Week1_20_09_2016_1_21_00_PM_New_Analysis.csv",
    ],
}
COLORS = {"CLIENT": "#c0392b", "PARTNER": "#1f4e79"}


def parse_actiware_file(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        lines = f.read().splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith('"Line","Date","Time","Off-Wrist Status","Activity"'):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Epoch header not found in {path}")

    rows = []
    for line in lines[header_idx + 2 :]:
        if not line.strip():
            continue
        parsed = next(csv.reader([line]))
        if len(parsed) < 12:
            continue
        rows.append(parsed[:12])

    cols = [
        "line",
        "date",
        "time",
        "off_wrist",
        "activity",
        "marker",
        "white_light",
        "red_light",
        "green_light",
        "blue_light",
        "sleep_wake",
        "interval_status",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
    for col in ["off_wrist", "activity", "marker", "white_light", "red_light", "green_light", "blue_light", "sleep_wake"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["timestamp"]).copy()
    df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    return df


def clean_epochs(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df[
        df["activity"].notna()
        & (df["off_wrist"] == 0)
        & (~df["interval_status"].isin(["EXCLUDED"]))
    ].copy()
    cleaned["date_only"] = cleaned["timestamp"].dt.date.astype(str)
    return cleaned


def mean_24h_curve(df: pd.DataFrame) -> pd.DataFrame:
    curve = df.groupby("minute_of_day", as_index=False)["activity"].mean().sort_values("minute_of_day")
    return curve


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    summaries = []
    panel_items = []
    for cohort, files in SUBJECTS.items():
        for filename in files:
            panel_items.append((cohort, BASE_DIR / cohort / filename))

    for ax, (cohort, path) in zip(axes, panel_items):
        raw = parse_actiware_file(path)
        cleaned = clean_epochs(raw)
        out_csv = OUT_DIR / f"{path.stem}_epochs.csv"
        cleaned.to_csv(out_csv, index=False)

        curve = mean_24h_curve(cleaned)
        ax.plot(curve["minute_of_day"], curve["activity"], color=COLORS[cohort], linewidth=1.5)
        ax.set_title(f"{path.stem[:18]}... [{cohort}]")
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, 1439)
        ax.set_xticks([0, 360, 720, 1080, 1439])
        ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:59"], rotation=20)

        summaries.append(
            {
                "cohort": cohort,
                "source_file": path.name,
                "raw_rows": int(len(raw)),
                "clean_rows": int(len(cleaned)),
                "dates": int(cleaned["date_only"].nunique()),
                "mean_activity": float(cleaned["activity"].mean()),
            }
        )

    for ax in axes[::2]:
        ax.set_ylabel("Mean activity")
    for ax in axes[-2:]:
        ax.set_xlabel("Clock time")

    fig.suptitle("Dryad Insomnia Dataset: Example 24-Hour Activity Curves", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(PLOT_PATH, dpi=220, bbox_inches="tight")

    summary_df = pd.DataFrame(summaries)
    summary_path = OUT_DIR / "example_subject_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"Saved {PLOT_PATH}")
    print(f"Saved {summary_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
