from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
NPJ_DIR = BASE / "npj_dataset" / "smartwatch_parquets"
DS_DIR = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "sourcedata" / "actigraphy"
OUT_DIR = BASE / "stdacc_2x10_npj_vs_ds006131"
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
        rows.append({"timestamp": ts, "acc_measure": float(np.mean(enmo_mg))})
    return pd.DataFrame(rows)


def hourly_std_from_values(hours: np.ndarray, vals: np.ndarray, subject: str, dataset: str) -> pd.DataFrame:
    stds = []
    for h in range(24):
        x = vals[hours == h]
        stds.append(float(np.std(x, ddof=0)) if len(x) else np.nan)
    return pd.DataFrame(
        {
            "dataset": dataset,
            "subject": subject,
            "hour": np.arange(24, dtype=int),
            "std_acc": stds,
        }
    )


def npj_subject_curve(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["file_epoch_s", "acc_x", "acc_y", "acc_z"])
    ts = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert(None)
    vm = np.sqrt(df["acc_x"].to_numpy() ** 2 + df["acc_y"].to_numpy() ** 2 + df["acc_z"].to_numpy() ** 2)
    return hourly_std_from_values(ts.dt.hour.to_numpy(), vm, path.stem.replace("_raw_watch", ""), "npj")


def ds_subject_curve(bin_path: Path, subject: str) -> pd.DataFrame:
    pages = parse_geneactiv_page_stats(bin_path, page_stride=12)
    return hourly_std_from_values(pages["timestamp"].dt.hour.to_numpy(), pages["acc_measure"].to_numpy(), subject, "ds006131")


def first_10_npj() -> list[Path]:
    return sorted(NPJ_DIR.glob("*_raw_watch.parquet"))[:10]


def first_10_ds() -> list[tuple[str, Path]]:
    subs = sorted([p for p in DS_DIR.iterdir() if p.is_dir() and p.name.startswith("sub-")])[:10]
    out = []
    for sub in subs:
        num = sub.name.replace("sub-", "")
        out.append((sub.name, sub / "actigraphy" / f"{num}.bin"))
    return out


def main() -> None:
    npj_paths = first_10_npj()
    ds_paths = first_10_ds()

    curves = []
    for p in npj_paths:
        print("NPJ", p.name)
        curves.append(npj_subject_curve(p))
    for subject, p in ds_paths:
        print("DS", subject)
        curves.append(ds_subject_curve(p, subject))

    curves_df = pd.concat(curves, ignore_index=True)
    curves_df.to_csv(OUT_DIR / "stdacc_2x10_curves.csv", index=False)

    fig, axes = plt.subplots(2, 10, figsize=(24, 6), sharex=True, sharey=False)

    for col, p in enumerate(npj_paths):
        sub = p.stem.replace("_raw_watch", "")
        df = curves_df[(curves_df["dataset"] == "npj") & (curves_df["subject"] == sub)]
        ax = axes[0, col]
        ax.plot(df["hour"], df["std_acc"], color="#0b3954", linewidth=1.6)
        ax.set_title(sub, fontsize=9)
        ax.grid(True, alpha=0.25)

    for col, (sub, _) in enumerate(ds_paths):
        df = curves_df[(curves_df["dataset"] == "ds006131") & (curves_df["subject"] == sub)]
        ax = axes[1, col]
        ax.plot(df["hour"], df["std_acc"], color="#c1121f", linewidth=1.6)
        ax.set_title(sub, fontsize=9)
        ax.grid(True, alpha=0.25)

    for ax in axes[1, :]:
        ax.set_xticks(range(0, 24, 6))
        ax.set_xlabel("Hour")
    axes[0, 0].set_ylabel("NPJ std(acc)")
    axes[1, 0].set_ylabel("OpenNeuro std(acc)")
    fig.suptitle("Hourly std(acc) for First 10 Subjects: NPJ vs ds006131")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "stdacc_2x10_npj_vs_ds006131.png", dpi=180)
    plt.close(fig)

    print(f"Saved: {OUT_DIR / 'stdacc_2x10_curves.csv'}")
    print(f"Saved: {OUT_DIR / 'stdacc_2x10_npj_vs_ds006131.png'}")


if __name__ == "__main__":
    main()
