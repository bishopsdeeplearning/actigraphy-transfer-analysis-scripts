from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(r"C:\shared\acc\ds006131_T1_DWI_metadata\ds006131")
ACTI_DIR = BASE_DIR / "sourcedata" / "actigraphy"
GGIR_DIR = BASE_DIR / "derivatives" / "ggir"
OUT_DIR = Path(r"C:\shared\acc\ds006131_actigraphy_extracted")
PLOT_PATH = Path(r"C:\shared\acc\ds006131_24h_activity_panel.png")


def parse_header(text: str) -> dict[str, float | int | str]:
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


def page_enmo_mg(payload: str, header: dict[str, float | int | str]) -> float:
    if len(payload) < 12:
        return float("nan")
    n = len(payload) // 12
    samples = np.array([payload[i * 12 : (i + 1) * 12] for i in range(n)], dtype=object)
    x = np.array([twos_comp_12bit(int(s[:3], 16)) for s in samples], dtype=np.int16)
    y = np.array([twos_comp_12bit(int(s[3:6], 16)) for s in samples], dtype=np.int16)
    z = np.array([twos_comp_12bit(int(s[6:9], 16)) for s in samples], dtype=np.int16)
    xg = convert_axis(x, float(header["x_gain"]), float(header["x_offset"]))
    yg = convert_axis(y, float(header["y_gain"]), float(header["y_offset"]))
    zg = convert_axis(z, float(header["z_gain"]), float(header["z_offset"]))
    vm = np.sqrt(xg * xg + yg * yg + zg * zg)
    enmo_mg = np.maximum(vm - 1.0, 0.0) * 1000.0
    return float(np.mean(enmo_mg))


def parse_geneactiv_page_means(path: Path, max_pages: int | None = None, page_stride: int = 12) -> pd.DataFrame:
    raw = path.read_bytes()
    text = raw.decode("latin1", errors="replace")
    first_idx = text.find("Recorded Data")
    if first_idx < 0:
        raise ValueError(f"Recorded Data section not found in {path}")
    second_idx = text.find("Recorded Data", first_idx + 1)
    if second_idx < 0:
        raise ValueError(f"Could not infer page size in {path}")

    header = parse_header(text[:first_idx])
    page_size = second_idx - first_idx
    n_pages = int(header["n_pages"])
    available_pages = min((len(text) - first_idx) // page_size, n_pages)
    if max_pages is not None:
        available_pages = min(available_pages, max_pages)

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
        if page_time is None or payload is None:
            continue
        timestamp = pd.to_datetime(page_time, format="%Y-%m-%d %H:%M:%S:%f", errors="coerce")
        if pd.isna(timestamp):
            continue
        rows.append({"timestamp": timestamp, "enmo_mg": page_enmo_mg(payload, header)})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No pages parsed from {path}")
    df["date_only"] = df["timestamp"].dt.date.astype(str)
    df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    return df


def choose_subjects(n: int = 4) -> list[str]:
    rows = []
    for subdir in sorted(GGIR_DIR.glob("sub-*")):
        person = subdir / "actigraphy" / f"{subdir.name}_level-person_desc-deviceinfo_actigraphy.tsv"
        if not person.exists():
            continue
        df = pd.read_csv(person, sep="\t")
        rows.append(
            {
                "participant_id": df.loc[0, "participant_id"],
                "n_valid_w_kdays": float(df.loc[0, "n_valid_w_kdays"]),
                "meas_dur_dys": float(df.loc[0, "meas_dur_dys"]),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["n_valid_w_kdays", "meas_dur_dys", "participant_id"], ascending=[False, False, True])
    return summary["participant_id"].head(n).tolist()


def mean_24h_curve(df: pd.DataFrame) -> pd.DataFrame:
    curve = df.groupby("minute_of_day", as_index=False)["enmo_mg"].mean().sort_values("minute_of_day")
    return curve


def find_bin(subject: str) -> Path:
    num = subject.replace("sub-", "")
    path = ACTI_DIR / subject / "actigraphy" / f"{num}.bin"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subjects = choose_subjects(4)

    ncols = 2
    nrows = math.ceil(len(subjects) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.6 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).flatten()
    summaries = []
    color = "#1f4e79"

    for ax, subject in zip(axes, subjects):
        bin_path = find_bin(subject)
        pages = parse_geneactiv_page_means(bin_path)
        curve = mean_24h_curve(pages)

        out_csv = OUT_DIR / f"{subject}_page_means.csv"
        pages.to_csv(out_csv, index=False)

        ax.plot(curve["minute_of_day"], curve["enmo_mg"], color=color, linewidth=1.5)
        ax.set_title(subject)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, 1439)
        ax.set_xticks([0, 360, 720, 1080, 1439])
        ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:59"], rotation=20)

        summaries.append(
            {
                "subject": subject,
                "source_file": str(bin_path.name),
                "page_rows": int(len(pages)),
                "dates": int(pages["date_only"].nunique()),
                "mean_enmo_mg": float(pages["enmo_mg"].mean()),
            }
        )

    for ax in axes[len(subjects) :]:
        ax.axis("off")

    for ax in axes[::2]:
        ax.set_ylabel("Mean ENMO (mg)")
    for ax in axes[max(0, len(axes) - 2) :]:
        ax.set_xlabel("Clock time")

    fig.suptitle("ds006131 Actigraphy: Example Mean 24-Hour Curves", fontsize=16)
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
