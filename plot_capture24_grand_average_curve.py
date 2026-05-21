from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
DATA = BASE / "capture24_parquet"
OUT_DIR = BASE / "capture24_grand_average"
OUT_DIR.mkdir(exist_ok=True)


def aggregate_subject(path: Path, sums_vm: np.ndarray, sums_enmo: np.ndarray, counts: np.ndarray) -> None:
    df = pd.read_parquet(path, columns=["time", "x", "y", "z"])
    minute = (df["time"].dt.hour * 60 + df["time"].dt.minute).to_numpy(dtype=np.int32, copy=False)
    x = df["x"].to_numpy(dtype=np.float32, copy=False)
    y = df["y"].to_numpy(dtype=np.float32, copy=False)
    z = df["z"].to_numpy(dtype=np.float32, copy=False)
    vm = np.sqrt(x * x + y * y + z * z, dtype=np.float32)
    enmo = np.maximum(vm - 1.0, 0.0)
    np.add.at(sums_vm, minute, vm)
    np.add.at(sums_enmo, minute, enmo)
    np.add.at(counts, minute, 1)


def main() -> None:
    parquet_files = sorted(DATA.glob("P*.parquet"))
    sums_vm = np.zeros(1440, dtype=np.float64)
    sums_enmo = np.zeros(1440, dtype=np.float64)
    counts = np.zeros(1440, dtype=np.int64)

    for idx, path in enumerate(parquet_files, start=1):
        print(f"[{idx}/{len(parquet_files)}] {path.name}")
        aggregate_subject(path, sums_vm, sums_enmo, counts)

    curve = pd.DataFrame(
        {
            "minute_of_day": np.arange(1440, dtype=np.int32),
            "clock_time": [f"{m // 60:02d}:{m % 60:02d}" for m in range(1440)],
            "grand_mean_vm": np.divide(sums_vm, counts, out=np.full(1440, np.nan), where=counts > 0),
            "grand_mean_enmo": np.divide(sums_enmo, counts, out=np.full(1440, np.nan), where=counts > 0),
            "n_samples": counts,
        }
    )
    curve.to_csv(OUT_DIR / "capture24_grand_average_24h_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(curve["minute_of_day"], curve["grand_mean_enmo"], color="#0b3954", linewidth=2.5)
    ticks = np.arange(0, 1441, 180)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 60:02d}:00" for t in ticks[:-1]] + ["24:00"])
    ax.set_xlim(0, 1439)
    ax.set_xlabel("Clock time")
    ax.set_ylabel("Grand mean ENMO-like magnitude")
    ax.set_title("CAPTURE-24 Grand Average 24-Hour Curve")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "capture24_grand_average_24h_curve.png", dpi=180)
    plt.close(fig)

    print(f"Saved: {OUT_DIR / 'capture24_grand_average_24h_curve.csv'}")
    print(f"Saved: {OUT_DIR / 'capture24_grand_average_24h_curve.png'}")


if __name__ == "__main__":
    main()
