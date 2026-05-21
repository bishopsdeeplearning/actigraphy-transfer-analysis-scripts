from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
SUBJECT = BASE / "capture24" / "P001" / "P001.csv"
OUT_DIR = BASE / "capture24_single_subject_test"
OUT_DIR.mkdir(exist_ok=True)

CHUNKSIZE = 1_000_000


def minute_of_day_from_series(s: pd.Series) -> np.ndarray:
    hour = s.str.slice(11, 13).astype(np.int16).to_numpy()
    minute = s.str.slice(14, 16).astype(np.int16).to_numpy()
    return hour * 60 + minute


def main() -> None:
    sums_vm = np.zeros(1440, dtype=np.float64)
    sums_enmo = np.zeros(1440, dtype=np.float64)
    counts = np.zeros(1440, dtype=np.int64)

    usecols = ["time", "x", "y", "z", "annotation"]
    dtypes = {
        "time": "string",
        "x": "float32",
        "y": "float32",
        "z": "float32",
        "annotation": "string",
    }

    first_rows = None
    for chunk in pd.read_csv(SUBJECT, usecols=usecols, dtype=dtypes, chunksize=CHUNKSIZE):
        if first_rows is None:
            first_rows = chunk.head(5).copy()
        mod = minute_of_day_from_series(chunk["time"])
        x = chunk["x"].to_numpy(dtype=np.float32, copy=False)
        y = chunk["y"].to_numpy(dtype=np.float32, copy=False)
        z = chunk["z"].to_numpy(dtype=np.float32, copy=False)
        vm = np.sqrt(x * x + y * y + z * z, dtype=np.float32)
        enmo = np.maximum(vm - 1.0, 0.0)
        np.add.at(sums_vm, mod, vm)
        np.add.at(sums_enmo, mod, enmo)
        np.add.at(counts, mod, 1)

    out = pd.DataFrame(
        {
            "pid": "P001",
            "minute_of_day": np.arange(1440, dtype=np.int32),
            "clock_time": [f"{m // 60:02d}:{m % 60:02d}" for m in range(1440)],
            "mean_vm": np.divide(sums_vm, counts, out=np.full(1440, np.nan), where=counts > 0),
            "mean_enmo": np.divide(sums_enmo, counts, out=np.full(1440, np.nan), where=counts > 0),
            "n_samples": counts,
        }
    )
    out.to_csv(OUT_DIR / "P001_24h_curve.csv", index=False)
    if first_rows is not None:
        first_rows.to_csv(OUT_DIR / "P001_example_rows.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(out["minute_of_day"], out["mean_enmo"], color="#0b3954", linewidth=2)
    ticks = np.arange(0, 1441, 180)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 60:02d}:00" for t in ticks[:-1]] + ["24:00"])
    ax.set_xlim(0, 1439)
    ax.set_xlabel("Clock time")
    ax.set_ylabel("Mean ENMO-like magnitude")
    ax.set_title("CAPTURE-24 P001 Mean 24-Hour Curve")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "P001_24h_curve.png", dpi=180)
    plt.close(fig)

    print(f"Saved: {OUT_DIR / 'P001_24h_curve.csv'}")
    print(f"Saved: {OUT_DIR / 'P001_24h_curve.png'}")
    print(f"Saved: {OUT_DIR / 'P001_example_rows.csv'}")


if __name__ == "__main__":
    main()
