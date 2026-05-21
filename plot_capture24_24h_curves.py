from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
DATA = BASE / "capture24"
OUT_DIR = BASE / "capture24_24h_curves"
OUT_DIR.mkdir(exist_ok=True)

CHUNKSIZE = 1_000_000


def minute_of_day_from_series(s: pd.Series) -> np.ndarray:
    hour = s.str.slice(11, 13).astype(np.int16).to_numpy()
    minute = s.str.slice(14, 16).astype(np.int16).to_numpy()
    return hour * 60 + minute


def subject_curve(path: Path) -> pd.DataFrame:
    sums_vm = np.zeros(1440, dtype=np.float64)
    sums_enmo = np.zeros(1440, dtype=np.float64)
    counts = np.zeros(1440, dtype=np.int64)

    usecols = ["time", "x", "y", "z"]
    dtypes = {"time": "string", "x": "float32", "y": "float32", "z": "float32"}

    for chunk in pd.read_csv(path, usecols=usecols, dtype=dtypes, chunksize=CHUNKSIZE):
        mod = minute_of_day_from_series(chunk["time"])
        x = chunk["x"].to_numpy(dtype=np.float32, copy=False)
        y = chunk["y"].to_numpy(dtype=np.float32, copy=False)
        z = chunk["z"].to_numpy(dtype=np.float32, copy=False)
        vm = np.sqrt(x * x + y * y + z * z, dtype=np.float32)
        enmo = np.maximum(vm - 1.0, 0.0)
        np.add.at(sums_vm, mod, vm)
        np.add.at(sums_enmo, mod, enmo)
        np.add.at(counts, mod, 1)

    mean_vm = np.divide(sums_vm, counts, out=np.full(1440, np.nan), where=counts > 0)
    mean_enmo = np.divide(sums_enmo, counts, out=np.full(1440, np.nan), where=counts > 0)
    return pd.DataFrame(
        {
            "pid": path.stem,
            "minute_of_day": np.arange(1440, dtype=np.int32),
            "clock_time": [f"{m // 60:02d}:{m % 60:02d}" for m in range(1440)],
            "mean_vm": mean_vm,
            "mean_enmo": mean_enmo,
            "n_samples": counts,
        }
    )


def main() -> None:
    meta = pd.read_csv(DATA / "metadata.csv")
    subject_paths = sorted(DATA.glob("P*/P*.csv"))
    curves = []

    for idx, path in enumerate(subject_paths, start=1):
        print(f"[{idx}/{len(subject_paths)}] {path.stem}")
        curves.append(subject_curve(path))

    curves_df = pd.concat(curves, ignore_index=True)
    curves_df = curves_df.merge(meta, on="pid", how="left")
    curves_df.to_csv(OUT_DIR / "capture24_subject_24h_curves.csv", index=False)

    summary = (
        curves_df.groupby("minute_of_day", as_index=False)
        .agg(mean_enmo=("mean_enmo", "mean"), sd_enmo=("mean_enmo", "std"))
    )
    summary["clock_time"] = [f"{m // 60:02d}:{m % 60:02d}" for m in summary["minute_of_day"]]
    summary.to_csv(OUT_DIR / "capture24_group_24h_curve.csv", index=False)

    x = summary["minute_of_day"].to_numpy()
    fig, ax = plt.subplots(figsize=(14, 7))
    for _, sub in curves_df.groupby("pid"):
        ax.plot(sub["minute_of_day"], sub["mean_enmo"], color="#9fb3c8", alpha=0.15, linewidth=0.8)
    ax.plot(x, summary["mean_enmo"], color="#0b3954", linewidth=3, label="Cohort mean")
    if summary["sd_enmo"].notna().any():
        low = summary["mean_enmo"] - summary["sd_enmo"].fillna(0)
        high = summary["mean_enmo"] + summary["sd_enmo"].fillna(0)
        ax.fill_between(x, low, high, color="#0b3954", alpha=0.15, label="±1 SD")
    ticks = np.arange(0, 1441, 180)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 60:02d}:00" for t in ticks[:-1]] + ["24:00"])
    ax.set_xlim(0, 1439)
    ax.set_xlabel("Clock time")
    ax.set_ylabel("Mean ENMO-like magnitude")
    ax.set_title("CAPTURE-24 Subject 24-Hour Curves")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "capture24_24h_curves_overlay.png", dpi=180)
    plt.close(fig)

    print(f"Saved: {OUT_DIR / 'capture24_subject_24h_curves.csv'}")
    print(f"Saved: {OUT_DIR / 'capture24_group_24h_curve.csv'}")
    print(f"Saved: {OUT_DIR / 'capture24_24h_curves_overlay.png'}")


if __name__ == "__main__":
    main()
