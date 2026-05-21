from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
RAW_DIR = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "sourcedata" / "actigraphy"
GGIR_DIR = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "derivatives" / "ggir"
OUT_DIR = BASE / "ds006131_parquet"


def natural_key(text: str) -> list[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def parse_header(text: str) -> dict[str, str]:
    pats = {
        "serial": r"Device Unique Serial Code:(.+)",
        "frequency": r"Measurement Frequency:(.+)",
        "time_zone": r"Time Zone:(.+)",
        "start_time": r"Start Time:(.+)",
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


def decode_page_payload(payload: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def subject_bin_path(subject: str) -> Path:
    file_id = subject.replace("sub-", "")
    path = RAW_DIR / subject / "actigraphy" / f"{file_id}.bin"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def subject_valid_day_table(subject: str) -> pd.DataFrame | None:
    path = GGIR_DIR / subject / "actigraphy" / f"{subject}_level-day_desc-deviceinfo_actigraphy.tsv"
    if not path.exists():
        return None
    df = pd.read_csv(path, sep="\t")
    if "calendar_date" not in df.columns:
        return None
    keep = [c for c in ["calendar_date", "n_valid_hours", "n_hours", "mean_enmo_mg_0_24hr"] if c in df.columns]
    out = df[keep].copy()
    out["calendar_date"] = out["calendar_date"].astype(str)
    return out


def decode_subject_to_page_df(subject: str) -> tuple[pd.DataFrame, dict[str, str]]:
    path = subject_bin_path(subject)
    raw = path.read_bytes()
    text = raw.decode("latin1", errors="replace")
    first_idx = text.find("Recorded Data")
    second_idx = text.find("Recorded Data", first_idx + 1)
    if first_idx < 0 or second_idx < 0:
        raise ValueError(f"Could not find page boundaries in {path}")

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
        temperature = np.nan
        battery_voltage = np.nan
        for j, line in enumerate(lines):
            if line.startswith("Page Time:"):
                page_time = line.split("Page Time:", 1)[1].strip()
                payload = lines[j + 6].strip() if j + 6 < len(lines) else None
            elif line.startswith("Temperature:"):
                try:
                    temperature = float(line.split(":", 1)[1].strip())
                except ValueError:
                    temperature = np.nan
            elif line.startswith("Battery voltage:"):
                try:
                    battery_voltage = float(line.split(":", 1)[1].strip())
                except ValueError:
                    battery_voltage = np.nan
        if page_time is None or payload is None or len(payload) < 12:
            continue

        ts = pd.to_datetime(page_time, format="%Y-%m-%d %H:%M:%S:%f", errors="coerce")
        if pd.isna(ts):
            continue

        x_raw, y_raw, z_raw = decode_page_payload(payload)
        x = calibrate(x_raw, x_gain, x_offset)
        y = calibrate(y_raw, y_gain, y_offset)
        z = calibrate(z_raw, z_gain, z_offset)

        vm = np.sqrt(x * x + y * y + z * z)
        enmo_mg = np.maximum(vm - 1.0, 0.0) * 1000.0

        std_x = float(np.std(x, ddof=0))
        std_y = float(np.std(y, ddof=0))
        std_z = float(np.std(z, ddof=0))

        rows.append(
            {
                "subject": subject,
                "timestamp_local": ts,
                "page_index": i,
                "n_samples": int(len(x)),
                "std_x": std_x,
                "std_y": std_y,
                "std_z": std_z,
                "mean_acc_xyz_std": float((std_x + std_y + std_z) / 3.0),
                "mean_enmo_mg": float(np.mean(enmo_mg)),
                "temperature_c": temperature,
                "battery_voltage_v": battery_voltage,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No page rows decoded for {subject}")
    df["local_date"] = df["timestamp_local"].dt.date.astype(str)
    df["clock_hour"] = df["timestamp_local"].dt.hour.astype(int)
    df["clock_minute"] = df["timestamp_local"].dt.minute.astype(int)
    df["bin15"] = (df["clock_hour"] * 4 + (df["clock_minute"] // 15)).astype(int)
    df["hour"] = df["bin15"] / 4.0

    day_df = subject_valid_day_table(subject)
    if day_df is not None:
        df = df.merge(day_df, left_on="local_date", right_on="calendar_date", how="left")
        if "calendar_date" in df.columns:
            df = df.drop(columns=["calendar_date"])
    return df, header


def pick_subjects(limit: int | None = None) -> list[str]:
    subjects = sorted([p.name for p in RAW_DIR.iterdir() if p.is_dir() and p.name.startswith("sub-")], key=natural_key)
    if limit is not None:
        return subjects[:limit]
    return subjects


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ds006131 GeneActiv raw bins to page-level Parquet summaries.")
    parser.add_argument("subjects", nargs="*", help="Subject IDs like sub-23931. If omitted, uses --limit or all subjects.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N subjects by natural sort.")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    subjects = args.subjects if args.subjects else pick_subjects(args.limit)
    if not subjects:
        raise SystemExit("No subjects selected")

    manifest_rows = []
    for subject in subjects:
        out_path = OUT_DIR / f"{subject}_page_summary.parquet"
        if out_path.exists():
            print(f"Skipping existing {subject}")
            df = pd.read_parquet(out_path)
            header = {
                "serial": str(df["subject"].iloc[0]) if "subject" in df.columns and len(df) else "",
                "frequency": "",
                "time_zone": "",
            }
        else:
            print(f"Processing {subject}")
            df, header = decode_subject_to_page_df(subject)
            df.to_parquet(out_path, index=False)
        manifest_rows.append(
            {
                "subject": subject,
                "parquet_path": str(out_path),
                "rows": int(len(df)),
                "first_time": df["timestamp_local"].min(),
                "last_time": df["timestamp_local"].max(),
                "n_days": int(df["local_date"].nunique()),
                "n_valid_days_gt0h": int((pd.to_numeric(df["n_valid_hours"], errors="coerce").fillna(0).groupby(df["local_date"]).max() > 0).sum()) if "n_valid_hours" in df.columns else np.nan,
                "device_serial": header.get("serial", ""),
                "frequency": header.get("frequency", ""),
                "time_zone": header.get("time_zone", ""),
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = OUT_DIR / "ds006131_page_parquet_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Saved manifest: {manifest_path}")
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()
