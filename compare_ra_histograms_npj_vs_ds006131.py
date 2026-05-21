from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
NPJ_CURVES = BASE / "npj_dataset" / "derived_metrics" / "all_subjects_15min_meanxyz_curves_6x10.csv"
DS_MANIFEST = BASE / "ds006131_parquet" / "ds006131_page_parquet_manifest.csv"
DS_PARQUET_DIR = BASE / "ds006131_parquet"
OUT_DIR = BASE / "cross_dataset_results"
P_BINS = 96
MIN_DS_VALID_DAYS = 10


def natural_key(text: str) -> list[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def compute_ra_from_curve(arr: np.ndarray) -> tuple[float, float, float]:
    if len(arr) != P_BINS or not np.isfinite(arr).all():
        return np.nan, np.nan, np.nan
    ext = np.concatenate([arr, arr])
    l5_bins = 20
    m10_bins = 40
    l5_vals = np.array([ext[i : i + l5_bins].mean() for i in range(P_BINS)], dtype=float)
    m10_vals = np.array([ext[i : i + m10_bins].mean() for i in range(P_BINS)], dtype=float)
    l5 = float(l5_vals.min())
    m10 = float(m10_vals.max())
    ra = float((m10 - l5) / (m10 + l5)) if (m10 + l5) > 0 else np.nan
    return ra, l5, m10


def compute_npj_ra() -> pd.DataFrame:
    curves = pd.read_csv(NPJ_CURVES)
    rows = []
    for subject in sorted(curves["subject"].astype(str).unique(), key=natural_key):
        sub = curves[curves["subject"].astype(str) == subject].copy()
        sub = sub.sort_values("bin15")
        arr = sub["mean_acc_xyz_std"].to_numpy(dtype=float)
        ra, l5, m10 = compute_ra_from_curve(arr)
        rows.append(
            {
                "dataset": "npj",
                "subject": subject,
                "relative_amplitude": ra,
                "l5_mean": l5,
                "m10_mean": m10,
            }
        )
    return pd.DataFrame(rows)


def compute_ds_ra() -> pd.DataFrame:
    manifest = pd.read_csv(DS_MANIFEST)
    manifest["n_valid_days_gt0h"] = pd.to_numeric(manifest["n_valid_days_gt0h"], errors="coerce")
    eligible = manifest.loc[manifest["n_valid_days_gt0h"] >= MIN_DS_VALID_DAYS, "subject"].astype(str).tolist()

    rows = []
    for subject in sorted(eligible, key=natural_key):
        path = DS_PARQUET_DIR / f"{subject}_page_summary.parquet"
        df = pd.read_parquet(path, columns=["bin15", "mean_acc_xyz_std", "n_valid_hours"])
        df["n_valid_hours"] = pd.to_numeric(df["n_valid_hours"], errors="coerce")
        df = df[df["n_valid_hours"] > 0].copy()
        curve = (
            df.groupby("bin15", as_index=False)["mean_acc_xyz_std"]
            .mean()
            .sort_values("bin15")
            .reset_index(drop=True)
        )
        if len(curve) != P_BINS:
            curve = curve.set_index("bin15").reindex(range(P_BINS))
        arr = curve["mean_acc_xyz_std"].to_numpy(dtype=float)
        ra, l5, m10 = compute_ra_from_curve(arr)
        rows.append(
            {
                "dataset": "ds006131",
                "subject": subject,
                "relative_amplitude": ra,
                "l5_mean": l5,
                "m10_mean": m10,
                "n_valid_days_gt0h": float(manifest.loc[manifest["subject"] == subject, "n_valid_days_gt0h"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    npj = compute_npj_ra()
    ds = compute_ds_ra()
    combined = pd.concat([npj, ds], ignore_index=True)

    combined_csv = OUT_DIR / "ra_npj_vs_ds006131_by_subject.csv"
    plot_path = OUT_DIR / "ra_histograms_npj_vs_ds006131.png"
    combined.to_csv(combined_csv, index=False)

    npj_vals = pd.to_numeric(npj["relative_amplitude"], errors="coerce").dropna().to_numpy()
    ds_vals = pd.to_numeric(ds["relative_amplitude"], errors="coerce").dropna().to_numpy()
    bins = np.linspace(
        float(np.nanmin(np.concatenate([npj_vals, ds_vals]))),
        float(np.nanmax(np.concatenate([npj_vals, ds_vals]))),
        16,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)

    axes[0].hist(npj_vals, bins=bins, color="#0b3954", alpha=0.9, edgecolor="white")
    axes[0].set_title(f"NPJ RA\nn={len(npj_vals)}")
    axes[0].set_xlabel("Relative amplitude")
    axes[0].set_ylabel("Subject count")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].hist(ds_vals, bins=bins, color="#c1121f", alpha=0.9, edgecolor="white")
    axes[1].set_title(f"ds006131 RA\nn={len(ds_vals)} (>= {MIN_DS_VALID_DAYS} valid days)")
    axes[1].set_xlabel("Relative amplitude")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Conventional 24-Hour ACC Relative Amplitude Distributions", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {combined_csv}")
    print(f"Saved: {plot_path}")
    print(f"NPJ subjects: {len(npj_vals)}")
    print(f"ds006131 subjects: {len(ds_vals)}")


if __name__ == "__main__":
    main()
