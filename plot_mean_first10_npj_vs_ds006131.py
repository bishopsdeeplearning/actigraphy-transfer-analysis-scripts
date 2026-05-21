from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
NPJ_CURVES = BASE / "npj_dataset" / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv"
DS_ACTI = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "sourcedata" / "actigraphy"

NPJ_RESULTS = BASE / "npj_results"
DS_RESULTS = BASE / "ds006131_results"
CROSS_RESULTS = BASE / "cross_dataset_results"


def natural_key(text: str) -> list[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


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


def parse_geneactiv_page_means(path: Path) -> pd.DataFrame:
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
        timestamp = pd.to_datetime(page_time, format="%Y-%m-%d %H:%M:%S:%f", errors="coerce")
        if pd.isna(timestamp):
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

        rows.append(
            {
                "timestamp": timestamp,
                "enmo_mg": float(np.mean(enmo_mg)),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No page means parsed from {path}")
    df["bin15"] = (df["timestamp"].dt.hour * 4 + (df["timestamp"].dt.minute // 15)).astype(int)
    df["hour"] = df["bin15"] / 4.0
    return df


def first_10_npj_mean() -> tuple[pd.DataFrame, list[str]]:
    curves = pd.read_csv(NPJ_CURVES)
    curves["subject"] = curves["subject"].astype(str)
    subjects = sorted(curves["subject"].unique(), key=natural_key)[:10]
    sub = curves[curves["subject"].isin(subjects)].copy()
    summary = (
        sub.groupby(["bin15", "hour"], as_index=False)["mean_acc_xyz_std"]
        .mean()
        .sort_values("bin15")
        .reset_index(drop=True)
    )
    summary["dataset"] = "npj"
    summary["subject_count"] = len(subjects)
    return summary, subjects


def first_10_ds_mean() -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    subject_dirs = sorted([p for p in DS_ACTI.iterdir() if p.is_dir() and p.name.startswith("sub-")], key=lambda p: natural_key(p.name))[:10]
    curves = []
    details = []
    subjects = []
    for subdir in subject_dirs:
        subject = subdir.name
        num = subject.replace("sub-", "")
        bin_path = subdir / "actigraphy" / f"{num}.bin"
        page_df = parse_geneactiv_page_means(bin_path)
        curve = (
            page_df.groupby(["bin15", "hour"], as_index=False)["enmo_mg"]
            .mean()
            .sort_values("bin15")
            .reset_index(drop=True)
        )
        curve["subject"] = subject
        curves.append(curve)
        details.append(
            {
                "subject": subject,
                "page_rows": int(len(page_df)),
                "mean_enmo_mg": float(page_df["enmo_mg"].mean()),
            }
        )
        subjects.append(subject)
    combined = pd.concat(curves, ignore_index=True)
    summary = (
        combined.groupby(["bin15", "hour"], as_index=False)["enmo_mg"]
        .mean()
        .sort_values("bin15")
        .reset_index(drop=True)
    )
    summary["dataset"] = "ds006131"
    summary["subject_count"] = len(subjects)
    detail_df = pd.DataFrame(details)
    return summary, subjects, detail_df


def main() -> None:
    NPJ_RESULTS.mkdir(exist_ok=True)
    DS_RESULTS.mkdir(exist_ok=True)
    CROSS_RESULTS.mkdir(exist_ok=True)

    npj_mean, npj_subjects = first_10_npj_mean()
    ds_mean, ds_subjects, ds_details = first_10_ds_mean()

    npj_mean.to_csv(NPJ_RESULTS / "npj_first10_mean_15min_curve.csv", index=False)
    ds_mean.to_csv(DS_RESULTS / "ds006131_first10_mean_15min_curve.csv", index=False)
    ds_details.to_csv(DS_RESULTS / "ds006131_first10_mean_15min_subject_summary.csv", index=False)

    merged = npj_mean[["bin15", "hour", "mean_acc_xyz_std"]].merge(
        ds_mean[["bin15", "hour", "enmo_mg"]],
        on=["bin15", "hour"],
        how="outer",
    ).sort_values("bin15")
    merged["npj_subject_count"] = len(npj_subjects)
    merged["ds006131_subject_count"] = len(ds_subjects)
    merged.to_csv(CROSS_RESULTS / "npj_vs_ds006131_first10_mean_15min_curves.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharex=True)

    axes[0].plot(npj_mean["hour"], npj_mean["mean_acc_xyz_std"], color="#0b3954", linewidth=2.0)
    axes[0].set_title("NPJ: Mean 24h Curve\nFirst 10 Subjects")
    axes[0].set_ylabel("Mean ACC xyz std")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(ds_mean["hour"], ds_mean["enmo_mg"], color="#c1121f", linewidth=2.0)
    axes[1].set_title("OpenNeuro ds006131: Mean 24h Curve\nFirst 10 Subjects")
    axes[1].set_ylabel("Mean ENMO (mg)")
    axes[1].grid(True, alpha=0.25)

    for ax in axes:
        ax.set_xlim(0, 23.75)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("Clock time (hours)")

    fig.suptitle("Mean 24-Hour Curves for First 10 Subjects", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(CROSS_RESULTS / "npj_vs_ds006131_first10_mean_15min_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {NPJ_RESULTS / 'npj_first10_mean_15min_curve.csv'}")
    print(f"Saved: {DS_RESULTS / 'ds006131_first10_mean_15min_curve.csv'}")
    print(f"Saved: {DS_RESULTS / 'ds006131_first10_mean_15min_subject_summary.csv'}")
    print(f"Saved: {CROSS_RESULTS / 'npj_vs_ds006131_first10_mean_15min_curves.csv'}")
    print(f"Saved: {CROSS_RESULTS / 'npj_vs_ds006131_first10_mean_15min_curves.png'}")


if __name__ == "__main__":
    main()
