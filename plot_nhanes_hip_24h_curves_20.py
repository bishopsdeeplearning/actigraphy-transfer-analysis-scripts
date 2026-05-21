from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE = Path(r"C:\shared\acc")
DATA_DIR = BASE / "nhanes_hip_accel_2003_2006"
OUT_DIR = BASE / "nhanes_hip_curves_extracted_20"
OUT_DIR.mkdir(exist_ok=True)

ZIPS = {
    "2003-2004": DATA_DIR / "PAXRAW_C.zip",
    "2005-2006": DATA_DIR / "PAXRAW_D.zip",
}

SUBJECTS = {
    "2003-2004": [21005.0, 21006.0, 21007.0, 21008.0, 21009.0, 21010.0, 21012.0, 21013.0, 21015.0, 21016.0],
    "2005-2006": [31128.0, 31129.0, 31131.0, 31132.0, 31133.0, 31134.0, 31137.0, 31139.0, 31140.0, 31141.0],
}


def clean_numeric(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    return out.where(out.abs() > 1e-20)


def extract_subject_rows(zip_path: Path, subject_ids: list[float]) -> pd.DataFrame:
    cols = ["SEQN", "PAXDAY", "PAXHOUR", "PAXMINUT", "PAXINTEN"]
    pieces: list[pd.DataFrame] = []
    wanted = set(subject_ids)
    reader = pd.read_sas(zip_path, format="xport", encoding="utf-8", chunksize=2_000_000)
    for chunk in reader:
        chunk = chunk[chunk["SEQN"].isin(wanted)][cols].copy()
        if chunk.empty:
            continue
        for col in cols:
            chunk[col] = clean_numeric(chunk[col])
        chunk = chunk.dropna()
        chunk = chunk[
            chunk["PAXHOUR"].between(0, 23)
            & chunk["PAXMINUT"].between(0, 59)
            & chunk["PAXDAY"].between(1, 7)
            & (chunk["PAXINTEN"] >= 0)
        ]
        if not chunk.empty:
            pieces.append(chunk)
    if not pieces:
        raise RuntimeError(f"No rows extracted from {zip_path}")
    out = pd.concat(pieces, ignore_index=True)
    out["minute_of_day"] = (out["PAXHOUR"].astype(int) * 60) + out["PAXMINUT"].astype(int)
    return out


def build_profiles(df: pd.DataFrame, cycle: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    curve_rows = []
    for seqn, sub in df.groupby("SEQN", sort=True):
        minute_curve = (
            sub.groupby("minute_of_day", as_index=False)["PAXINTEN"]
            .mean()
            .rename(columns={"PAXINTEN": "mean_intensity"})
        )
        minute_curve["SEQN"] = int(seqn)
        minute_curve["cycle"] = cycle
        curve_rows.append(minute_curve)
        summary_rows.append(
            {
                "cycle": cycle,
                "SEQN": int(seqn),
                "rows": len(sub),
                "days": int(sub["PAXDAY"].nunique()),
                "mean_intensity": float(sub["PAXINTEN"].mean()),
                "max_minute_mean": float(minute_curve["mean_intensity"].max()),
            }
        )
    return pd.DataFrame(summary_rows), pd.concat(curve_rows, ignore_index=True)


def plot_panel(curves: pd.DataFrame, summary: pd.DataFrame, out_path: Path) -> None:
    subjects = summary.sort_values(["cycle", "SEQN"])[["cycle", "SEQN"]].to_dict("records")
    fig, axes = plt.subplots(4, 5, figsize=(18, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, meta in zip(axes, subjects):
        seqn = meta["SEQN"]
        cycle = meta["cycle"]
        sub = curves[(curves["SEQN"] == seqn) & (curves["cycle"] == cycle)].sort_values("minute_of_day")
        color = "#1f77b4" if cycle == "2003-2004" else "#d62728"
        ax.plot(sub["minute_of_day"] / 60.0, sub["mean_intensity"], linewidth=1.4, color=color)
        ax.set_title(f"{seqn} ({cycle})", fontsize=9)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.grid(alpha=0.25, linewidth=0.6)

    for ax in axes[-5:]:
        ax.set_xlabel("Hour")
    for idx in [0, 5, 10, 15]:
        axes[idx].set_ylabel("Mean intensity")

    fig.suptitle("NHANES 2003–2006 Hip Accelerometry\nMean 24-hour activity profiles for 20 example subjects")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    all_summary = []
    all_curves = []
    for cycle, zip_path in ZIPS.items():
        raw = extract_subject_rows(zip_path, SUBJECTS[cycle])
        summary, curves = build_profiles(raw, cycle)
        all_summary.append(summary)
        all_curves.append(curves)

    summary_df = pd.concat(all_summary, ignore_index=True)
    curves_df = pd.concat(all_curves, ignore_index=True)

    summary_path = OUT_DIR / "example_subject_summary.csv"
    curves_path = OUT_DIR / "example_subject_minute_curves.csv"
    fig_path = BASE / "nhanes_hip_24h_activity_panel_20subjects.png"

    summary_df.to_csv(summary_path, index=False)
    curves_df.to_csv(curves_path, index=False)
    plot_panel(curves_df, summary_df, fig_path)

    print(f"Saved figure: {fig_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved curves: {curves_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
