from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUBJECT = "sub-20188"
BASE = Path(r"C:\shared\acc")
BIN_PATH = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "sourcedata" / "actigraphy" / SUBJECT / "actigraphy" / "20188.bin"
OUT_DIR = BASE / "ds006131_results"


def parse_header(text: str) -> dict[str, str]:
    keys = {
        "serial": r"Device Unique Serial Code:(.+)",
        "frequency": r"Measurement Frequency:(.+)",
        "start_time": r"Start Time:(.+)",
        "time_zone": r"Time Zone:(.+)",
        "n_pages": r"Number of Pages:(.+)",
        "x_gain": r"x gain:(.+)",
        "x_offset": r"x offset:(.+)",
        "y_gain": r"y gain:(.+)",
        "y_offset": r"y offset:(.+)",
        "z_gain": r"z gain:(.+)",
        "z_offset": r"z offset:(.+)",
    }
    out: dict[str, str] = {}
    for key, pat in keys.items():
        m = re.search(pat, text)
        if not m:
            raise ValueError(f"Header pattern not found: {pat}")
        out[key] = m.group(1).strip()
    return out


def hex_ascii_to_nibbles(payload: str) -> np.ndarray:
    b = np.frombuffer(payload.encode("ascii"), dtype=np.uint8)
    lut = np.full(256, 255, dtype=np.uint8)
    lut[ord("0") : ord("9") + 1] = np.arange(10, dtype=np.uint8)
    lut[ord("A") : ord("F") + 1] = np.arange(10, 16, dtype=np.uint8)
    lut[ord("a") : ord("f") + 1] = np.arange(10, 16, dtype=np.uint8)
    vals = lut[b]
    if np.any(vals == 255):
        raise ValueError("Invalid hex payload encountered")
    return vals


def decode_payload_xyz(payload: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vals = hex_ascii_to_nibbles(payload)
    n = len(vals) // 12
    vals = vals[: n * 12].reshape(n, 12)
    x = vals[:, 0].astype(np.int32) * 256 + vals[:, 1].astype(np.int32) * 16 + vals[:, 2].astype(np.int32)
    y = vals[:, 3].astype(np.int32) * 256 + vals[:, 4].astype(np.int32) * 16 + vals[:, 5].astype(np.int32)
    z = vals[:, 6].astype(np.int32) * 256 + vals[:, 7].astype(np.int32) * 16 + vals[:, 8].astype(np.int32)
    x = np.where(x >= 2048, x - 4096, x)
    y = np.where(y >= 2048, y - 4096, y)
    z = np.where(z >= 2048, z - 4096, z)
    return x, y, z


def calibrate(raw_axis: np.ndarray, gain: float, offset: float) -> np.ndarray:
    return ((raw_axis.astype(np.float32) * 100.0) - offset) / gain


def extract_page_table(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    raw = path.read_bytes()
    text = raw.decode("latin1", errors="replace")
    first_idx = text.find("Recorded Data")
    if first_idx < 0:
        raise ValueError("Recorded Data section not found")
    second_idx = text.find("Recorded Data", first_idx + 1)
    if second_idx < 0:
        raise ValueError("Could not infer page size")

    header = parse_header(text[:first_idx])
    page_size = second_idx - first_idx
    available_pages = min((len(text) - first_idx) // page_size, int(header["n_pages"]))

    x_gain = float(header["x_gain"])
    x_offset = float(header["x_offset"])
    y_gain = float(header["y_gain"])
    y_offset = float(header["y_offset"])
    z_gain = float(header["z_gain"])
    z_offset = float(header["z_offset"])

    rows: list[dict[str, object]] = []
    for i in range(available_pages):
        segment = text[first_idx + i * page_size : first_idx + (i + 1) * page_size]
        lines = segment.splitlines()
        page_time = None
        payload = None
        for j, line in enumerate(lines):
            if line.startswith("Page Time:"):
                page_time = line.split("Page Time:", 1)[1].strip()
                if j + 6 < len(lines):
                    payload = lines[j + 6].strip()
                break
        if page_time is None or payload is None or len(payload) < 12:
            continue

        ts = pd.to_datetime(page_time, format="%Y-%m-%d %H:%M:%S:%f", errors="coerce")
        if pd.isna(ts):
            continue

        x_raw, y_raw, z_raw = decode_payload_xyz(payload)
        x = calibrate(x_raw, x_gain, x_offset)
        y = calibrate(y_raw, y_gain, y_offset)
        z = calibrate(z_raw, z_gain, z_offset)
        rows.append(
            {
                "timestamp_local": ts,
                "page_index": i,
                "n_samples": int(len(x)),
                "std_x": float(np.std(x, ddof=0)),
                "std_y": float(np.std(y, ddof=0)),
                "std_z": float(np.std(z, ddof=0)),
                "mean_acc_xyz_std": float((np.std(x, ddof=0) + np.std(y, ddof=0) + np.std(z, ddof=0)) / 3.0),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No page rows extracted")
    df["local_date"] = df["timestamp_local"].dt.date.astype(str)
    df["bin15"] = (df["timestamp_local"].dt.hour * 4 + (df["timestamp_local"].dt.minute // 15)).astype(int)
    df["hour"] = df["bin15"] / 4.0
    return df, header


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    page_df, header = extract_page_table(BIN_PATH)
    page_parquet = OUT_DIR / f"{SUBJECT}_page_level_accstd.parquet"
    page_csv = OUT_DIR / f"{SUBJECT}_page_level_accstd.csv"
    trial_csv = OUT_DIR / f"{SUBJECT}_daily_15min_accstd_trials.csv"
    figure_path = OUT_DIR / f"{SUBJECT}_daily_15min_accstd_trials.png"
    summary_csv = OUT_DIR / f"{SUBJECT}_page_level_accstd_summary.csv"

    page_df.to_parquet(page_parquet, index=False)
    page_df.to_csv(page_csv, index=False)

    trials = (
        page_df.groupby(["local_date", "bin15", "hour"], as_index=False)["mean_acc_xyz_std"]
        .mean()
        .sort_values(["local_date", "bin15"])
        .reset_index(drop=True)
    )
    trials.to_csv(trial_csv, index=False)

    day_summary = (
        page_df.groupby("local_date", as_index=False)
        .agg(
            page_rows=("page_index", "size"),
            mean_acc_xyz_std=("mean_acc_xyz_std", "mean"),
            min_time=("timestamp_local", "min"),
            max_time=("timestamp_local", "max"),
        )
        .sort_values("local_date")
        .reset_index(drop=True)
    )
    day_summary["recording_hours"] = (
        pd.to_datetime(day_summary["max_time"]) - pd.to_datetime(day_summary["min_time"])
    ).dt.total_seconds() / 3600.0
    day_summary.to_csv(summary_csv, index=False)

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
    ax.set_title(f"{SUBJECT}: Daily 24-Hour ACC std Trials")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {page_parquet}")
    print(f"Saved: {page_csv}")
    print(f"Saved: {trial_csv}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {figure_path}")
    print(f"Rows: {len(page_df)} pages across {trials['local_date'].nunique()} days")
    print(
        pd.DataFrame(
            [
                {
                    "subject": SUBJECT,
                    "device_serial": header["serial"],
                    "frequency": header["frequency"],
                    "time_zone": header["time_zone"],
                    "first_time": page_df["timestamp_local"].min(),
                    "last_time": page_df["timestamp_local"].max(),
                    "n_pages": len(page_df),
                    "n_days": trials["local_date"].nunique(),
                }
            ]
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
