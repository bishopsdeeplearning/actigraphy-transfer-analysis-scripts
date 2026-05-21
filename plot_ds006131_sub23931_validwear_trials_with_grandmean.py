from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUBJECT = "sub-23931"
FILE_ID = "23931"
BASE = Path(r"C:\shared\acc")
BIN_PATH = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "sourcedata" / "actigraphy" / SUBJECT / "actigraphy" / f"{FILE_ID}.bin"
GGIR_DAY = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "derivatives" / "ggir" / SUBJECT / "actigraphy" / f"{SUBJECT}_level-day_desc-deviceinfo_actigraphy.tsv"
OUT_DIR = BASE / "ds006131_results"


def parse_header(text: str) -> dict[str, str]:
    pats = {
        "frequency": r"Measurement Frequency:(.+)",
        "time_zone": r"Time Zone:(.+)",
        "n_pages": r"Number of Pages:(.+)",
        "x_gain": r"x gain:(.+)",
        "x_offset": r"x offset:(.+)",
        "y_gain": r"y gain:(.+)",
        "y_offset": r"y offset:(.+)",
        "z_gain": r"z gain:(.+)",
        "z_offset": r"z offset:(.+)",
    }
    out = {}
    for k, p in pats.items():
        m = re.search(p, text)
        if not m:
            raise ValueError(f"Header pattern not found: {p}")
        out[k] = m.group(1).strip()
    return out


def hex_ascii_to_nibbles(payload: str) -> np.ndarray:
    b = np.frombuffer(payload.encode("ascii"), dtype=np.uint8)
    lut = np.full(256, 255, dtype=np.uint8)
    lut[48:58] = np.arange(10, dtype=np.uint8)
    lut[65:71] = np.arange(10, 16, dtype=np.uint8)
    lut[97:103] = np.arange(10, 16, dtype=np.uint8)
    vals = lut[b]
    if np.any(vals == 255):
        raise ValueError("Invalid hex payload")
    return vals


def decode_page_level_accstd(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    raw = path.read_bytes()
    text = raw.decode("latin1", errors="replace")
    first_idx = text.find("Recorded Data")
    second_idx = text.find("Recorded Data", first_idx + 1)
    if first_idx < 0 or second_idx < 0:
        raise ValueError("Could not find page boundaries")
    header = parse_header(text[:first_idx])
    page_size = second_idx - first_idx
    available_pages = min((len(text) - first_idx) // page_size, int(header["n_pages"]))

    x_gain = float(header["x_gain"])
    x_offset = float(header["x_offset"])
    y_gain = float(header["y_gain"])
    y_offset = float(header["y_offset"])
    z_gain = float(header["z_gain"])
    z_offset = float(header["z_offset"])

    rows = []
    for i in range(available_pages):
        segment = text[first_idx + i * page_size : first_idx + (i + 1) * page_size]
        lines = segment.splitlines()
        page_time = None
        payload = None
        for j, line in enumerate(lines):
            if line.startswith("Page Time:"):
                page_time = line.split("Page Time:", 1)[1].strip()
                payload = lines[j + 6].strip() if j + 6 < len(lines) else None
                break
        if page_time is None or payload is None or len(payload) < 12:
            continue
        ts = pd.to_datetime(page_time, format="%Y-%m-%d %H:%M:%S:%f", errors="coerce")
        if pd.isna(ts):
            continue

        vals = hex_ascii_to_nibbles(payload)
        n = len(vals) // 12
        vals = vals[: n * 12].reshape(n, 12)
        x = vals[:, 0].astype(np.int32) * 256 + vals[:, 1].astype(np.int32) * 16 + vals[:, 2].astype(np.int32)
        y = vals[:, 3].astype(np.int32) * 256 + vals[:, 4].astype(np.int32) * 16 + vals[:, 5].astype(np.int32)
        z = vals[:, 6].astype(np.int32) * 256 + vals[:, 7].astype(np.int32) * 16 + vals[:, 8].astype(np.int32)
        x = np.where(x >= 2048, x - 4096, x)
        y = np.where(y >= 2048, y - 4096, y)
        z = np.where(z >= 2048, z - 4096, z)

        xf = ((x.astype(np.float32) * 100.0) - x_offset) / x_gain
        yf = ((y.astype(np.float32) * 100.0) - y_offset) / y_gain
        zf = ((z.astype(np.float32) * 100.0) - z_offset) / z_gain
        rows.append(
            {
                "timestamp_local": ts,
                "mean_acc_xyz_std": float((np.std(xf, ddof=0) + np.std(yf, ddof=0) + np.std(zf, ddof=0)) / 3.0),
            }
        )

    df = pd.DataFrame(rows)
    df["local_date"] = df["timestamp_local"].dt.date.astype(str)
    df["bin15"] = (df["timestamp_local"].dt.hour * 4 + (df["timestamp_local"].dt.minute // 15)).astype(int)
    df["hour"] = df["bin15"] / 4.0
    return df, header


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    wear = pd.read_csv(GGIR_DAY, sep="\t")
    valid_days = wear.loc[pd.to_numeric(wear["n_valid_hours"], errors="coerce") >= 20, "calendar_date"].astype(str).tolist()

    page_df, header = decode_page_level_accstd(BIN_PATH)
    page_df = page_df[page_df["local_date"].isin(valid_days)].copy()

    trials = (
        page_df.groupby(["local_date", "bin15", "hour"], as_index=False)["mean_acc_xyz_std"]
        .mean()
        .sort_values(["local_date", "bin15"])
        .reset_index(drop=True)
    )
    grand = (
        trials.groupby(["bin15", "hour"], as_index=False)["mean_acc_xyz_std"]
        .mean()
        .sort_values("bin15")
        .reset_index(drop=True)
    )

    trials_csv = OUT_DIR / f"{SUBJECT}_validwear_ge20h_daily_15min_accstd_trials.csv"
    grand_csv = OUT_DIR / f"{SUBJECT}_validwear_ge20h_grand_average_15min_accstd.csv"
    summary_csv = OUT_DIR / f"{SUBJECT}_validwear_ge20h_summary.csv"
    figure_path = OUT_DIR / f"{SUBJECT}_validwear_ge20h_daily_trials_with_grandmean.png"

    trials.to_csv(trials_csv, index=False)
    grand.to_csv(grand_csv, index=False)

    summary = pd.DataFrame(
        [
            {
                "subject": SUBJECT,
                "frequency": header["frequency"],
                "time_zone": header["time_zone"],
                "n_valid_days_ge20h": len(valid_days),
                "first_valid_day": valid_days[0] if valid_days else None,
                "last_valid_day": valid_days[-1] if valid_days else None,
                "page_rows_used": int(len(page_df)),
                "trial_rows": int(len(trials)),
            }
        ]
    )
    summary.to_csv(summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    days = trials["local_date"].drop_duplicates().tolist()
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(days)))
    for color, day in zip(colors, days):
        sub = trials[trials["local_date"] == day]
        ax.plot(sub["hour"], sub["mean_acc_xyz_std"], color=color, linewidth=1.0, alpha=0.55)
    ax.plot(grand["hour"], grand["mean_acc_xyz_std"], color="black", linewidth=3.0)

    ax.set_xlim(0, 23.75)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Clock time (hours)")
    ax.set_ylabel("Mean ACC xyz std")
    ax.set_title(f"{SUBJECT}: Daily 24-Hour ACC std Trials\nValid-wear days only (>=20 valid hours), grand mean in black")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {trials_csv}")
    print(f"Saved: {grand_csv}")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {figure_path}")


if __name__ == "__main__":
    main()
