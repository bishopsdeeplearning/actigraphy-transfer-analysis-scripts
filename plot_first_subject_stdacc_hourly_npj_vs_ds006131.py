from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
NPJ_FILE = BASE / "npj_dataset" / "smartwatch_parquets" / "s10_raw_watch.parquet"
DS_BIN = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "sourcedata" / "actigraphy" / "sub-20188" / "actigraphy" / "20188.bin"
OUT_DIR = BASE / "stdacc_npj_vs_ds006131"
OUT_DIR.mkdir(exist_ok=True)


def parse_header(text: str) -> dict[str, float | int]:
    def grab(pattern: str) -> str:
        match = re.search(pattern, text)
        if not match:
            raise ValueError(f"pattern not found: {pattern}")
        return match.group(1).strip()

    return {
        "x_gain": float(grab(r"x gain:(.+)")),
        "x_offset": float(grab(r"x offset:(.+)")),
        "y_gain": float(grab(r"y gain:(.+)")),
        "y_offset": float(grab(r"y offset:(.+)")),
        "z_gain": float(grab(r"z gain:(.+)")),
        "z_offset": float(grab(r"z offset:(.+)")),
        "n_pages": int(grab(r"Number of Pages:(.+)")),
    }


def twos_comp_12bit(value: int) -> int:
    return value - 4096 if value >= 2048 else value


def convert_axis(raw12: np.ndarray, gain: float, offset: float) -> np.ndarray:
    return ((raw12.astype(float) * 100.0) - offset) / gain


def parse_geneactiv_page_stats(path: Path, page_stride: int = 12) -> pd.DataFrame:
    raw = path.read_bytes()
    text = raw.decode("latin1", errors="replace")
    first_idx = text.find("Recorded Data")
    second_idx = text.find("Recorded Data", first_idx + 1)
    header = parse_header(text[:first_idx])
    page_size = second_idx - first_idx
    n_pages = int(header["n_pages"])
    available_pages = min((len(text) - first_idx) // page_size, n_pages)

    rows = []
    for i in range(0, available_pages, page_stride):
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
        n = len(payload) // 12
        samples = np.array([payload[k * 12 : (k + 1) * 12] for k in range(n)], dtype=object)
        x = np.array([twos_comp_12bit(int(s[:3], 16)) for s in samples], dtype=np.int16)
        y = np.array([twos_comp_12bit(int(s[3:6], 16)) for s in samples], dtype=np.int16)
        z = np.array([twos_comp_12bit(int(s[6:9], 16)) for s in samples], dtype=np.int16)
        xg = convert_axis(x, float(header["x_gain"]), float(header["x_offset"]))
        yg = convert_axis(y, float(header["y_gain"]), float(header["y_offset"]))
        zg = convert_axis(z, float(header["z_gain"]), float(header["z_offset"]))
        vm = np.sqrt(xg * xg + yg * yg + zg * zg)
        enmo_mg = np.maximum(vm - 1.0, 0.0) * 1000.0
        rows.append({"timestamp": ts, "enmo_mean_mg": float(np.mean(enmo_mg))})
    return pd.DataFrame(rows)


def hourly_std_npj() -> pd.DataFrame:
    df = pd.read_parquet(NPJ_FILE, columns=["file_epoch_s", "acc_x", "acc_y", "acc_z"])
    ts = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(None)
    vm = np.sqrt(df["acc_x"].to_numpy() ** 2 + df["acc_y"].to_numpy() ** 2 + df["acc_z"].to_numpy() ** 2)
    hour = ts.dt.hour.to_numpy()
    out = pd.DataFrame({"hour": np.arange(24, dtype=int)})
    stds = []
    for h in range(24):
        vals = vm[hour == h]
        stds.append(float(np.std(vals, ddof=0)) if len(vals) else np.nan)
    out["std_acc"] = stds
    out["dataset"] = "npj (s10)"
    return out


def hourly_std_ds() -> pd.DataFrame:
    pages = parse_geneactiv_page_stats(DS_BIN, page_stride=12)
    hour = pages["timestamp"].dt.hour.to_numpy()
    vals = pages["enmo_mean_mg"].to_numpy()
    out = pd.DataFrame({"hour": np.arange(24, dtype=int)})
    stds = []
    for h in range(24):
        x = vals[hour == h]
        stds.append(float(np.std(x, ddof=0)) if len(x) else np.nan)
    out["std_acc"] = stds
    out["dataset"] = "ds006131 (sub-20188)"
    return out


def main() -> None:
    npj = hourly_std_npj()
    ds = hourly_std_ds()
    both = pd.concat([npj, ds], ignore_index=True)
    both.to_csv(OUT_DIR / "hourly_stdacc_npj_vs_ds006131.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    specs = [
        (npj, "#0b3954", "NPJ first subject: s10"),
        (ds, "#c1121f", "OpenNeuro first subject: sub-20188"),
    ]
    for ax, (df, color, title) in zip(axes, specs):
        ax.plot(df["hour"], df["std_acc"], marker="o", linewidth=2, color=color)
        ax.set_title(title)
        ax.set_xlabel("Clock hour")
        ax.set_ylabel("std(acc)")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(True, alpha=0.25)
    fig.suptitle("Hourly std(acc), 24 clock-hour bins")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "hourly_stdacc_npj_vs_ds006131.png", dpi=180)
    plt.close(fig)

    print(f"Saved: {OUT_DIR / 'hourly_stdacc_npj_vs_ds006131.csv'}")
    print(f"Saved: {OUT_DIR / 'hourly_stdacc_npj_vs_ds006131.png'}")


if __name__ == "__main__":
    main()
