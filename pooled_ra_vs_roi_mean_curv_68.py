from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

MERGED_GLOBAL = OUT_DIR / "circadian_metrics_vs_global_brain_merged.csv"
NPJ_NUMERIC = BASE / "npj_dataset" / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv"
DS_FS_DIR = BASE / "ds006131_T1_DWI_metadata" / "freesurfer_cbrain"


def zscore_within_dataset(df: pd.DataFrame, col: str) -> pd.Series:
    s = pd.to_numeric(df[col], errors="coerce")
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, idx in df.groupby("dataset").groups.items():
        vals = s.loc[idx]
        sd = vals.std(ddof=0)
        if np.isfinite(sd) and sd > 0:
            out.loc[idx] = (vals - vals.mean()) / sd
    return out


def ds_base_subject(folder_name: str) -> str:
    m = re.match(r"^(sub-[A-Za-z0-9]+)-\d+$", folder_name)
    return m.group(1) if m else folder_name


def parse_pial_meancurv_stats(path: Path, hemi_prefix: str) -> dict[str, float]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("# ColHeaders"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not find ROI table in {path}")

    out: dict[str, float] = {}
    for line in lines[header_idx + 1 :]:
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        roi = parts[0].strip()
        mean_curv = float(parts[6])
        out[f"{hemi_prefix}_aparc_pial__{roi}__MeanCurv"] = mean_curv
    return out


def load_npj_roi_curv() -> pd.DataFrame:
    sample = pd.read_csv(NPJ_NUMERIC, nrows=1)
    roi_cols = sorted(
        [c for c in sample.columns if ("lh_aparc_pial__" in c or "rh_aparc_pial__" in c) and c.endswith("__MeanCurv")]
    )
    df = pd.read_csv(NPJ_NUMERIC, usecols=["subject", *roi_cols])
    df["dataset"] = "npj"
    return df


def load_ds_roi_curv(expected_cols: list[str]) -> pd.DataFrame:
    rows = []
    for subdir in sorted([p for p in DS_FS_DIR.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        subject = ds_base_subject(subdir.name)
        lh = parse_pial_meancurv_stats(subdir / "stats" / "lh.aparc.pial.stats", "lh")
        rh = parse_pial_meancurv_stats(subdir / "stats" / "rh.aparc.pial.stats", "rh")
        row = {"dataset": "ds006131", "subject": subject}
        row.update(lh)
        row.update(rh)
        rows.append(row)
    df = pd.DataFrame(rows)
    keep_cols = ["dataset", "subject", *expected_cols]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing ds ROI columns: {missing}")
    return df[keep_cols]


def fit_roi_model(df: pd.DataFrame, roi_col: str) -> dict[str, object]:
    work = df[["dataset", "age", "male", "relative_amplitude", roi_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(work)
    if n < 20 or work[roi_col].nunique() < 2 or work["relative_amplitude"].nunique() < 2:
        return {"roi": roi_col, "n": n}

    work["ra_z_within_dataset"] = zscore_within_dataset(work, "relative_amplitude")
    work["roi_z_within_dataset"] = zscore_within_dataset(work, roi_col)
    work["age_z_within_dataset"] = zscore_within_dataset(work, "age")
    work = work.dropna(subset=["ra_z_within_dataset", "roi_z_within_dataset", "age_z_within_dataset", "male"]).copy()
    n = len(work)
    if n < 20:
        return {"roi": roi_col, "n": n}

    X = pd.DataFrame(
        {
            "age_z": work["age_z_within_dataset"].astype(float),
            "male": pd.to_numeric(work["male"], errors="coerce").astype(float),
            "dataset_ds006131": (work["dataset"] == "ds006131").astype(float),
            "ra_z": work["ra_z_within_dataset"].astype(float),
        }
    )
    X = sm.add_constant(X, has_constant="add")
    y = work["roi_z_within_dataset"].astype(float)
    fit = sm.OLS(y, X).fit()

    return {
        "roi": roi_col,
        "n": n,
        "beta_ra_z": float(fit.params["ra_z"]),
        "p_ra": float(fit.pvalues["ra_z"]),
        "t_ra": float(fit.tvalues["ra_z"]),
        "beta_age_z": float(fit.params["age_z"]),
        "p_age": float(fit.pvalues["age_z"]),
        "t_age": float(fit.tvalues["age_z"]),
        "beta_male": float(fit.params["male"]),
        "p_male": float(fit.pvalues["male"]),
        "t_male": float(fit.tvalues["male"]),
        "beta_dataset_ds006131": float(fit.params["dataset_ds006131"]),
        "p_dataset_ds006131": float(fit.pvalues["dataset_ds006131"]),
        "t_dataset_ds006131": float(fit.tvalues["dataset_ds006131"]),
        "r2": float(fit.rsquared),
        "ra_stronger_than_age": abs(float(fit.tvalues["ra_z"])) > abs(float(fit.tvalues["age_z"])),
        "ra_stronger_than_sex": abs(float(fit.tvalues["ra_z"])) > abs(float(fit.tvalues["male"])),
        "ra_stronger_than_both": abs(float(fit.tvalues["ra_z"])) > abs(float(fit.tvalues["age_z"])) and abs(float(fit.tvalues["ra_z"])) > abs(float(fit.tvalues["male"])),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    merged = pd.read_csv(MERGED_GLOBAL)
    merged = merged[["dataset", "subject", "age", "male", "relative_amplitude"]].copy()

    npj_roi = load_npj_roi_curv()
    roi_cols = [c for c in npj_roi.columns if c not in {"dataset", "subject"}]
    if len(roi_cols) != 68:
        raise ValueError(f"Expected 68 NPJ ROI columns, found {len(roi_cols)}")
    ds_roi = load_ds_roi_curv(roi_cols)
    roi_df = pd.concat([npj_roi, ds_roi], ignore_index=True)

    pooled = merged.merge(roi_df, on=["dataset", "subject"], how="inner")
    pooled.to_csv(OUT_DIR / "pooled_ra_vs_roi_meancurv_68_merged.csv", index=False)

    rows = [fit_roi_model(pooled, roi_col) for roi_col in roi_cols]
    results = pd.DataFrame(rows)
    valid = results["p_ra"].notna()
    results.loc[valid, "q_ra"] = multipletests(results.loc[valid, "p_ra"], method="fdr_bh")[1]
    results = results.sort_values(["p_ra", "roi"], na_position="last").reset_index(drop=True)
    results.to_csv(OUT_DIR / "pooled_ra_vs_roi_meancurv_68_results.csv", index=False)
    results[results["q_ra"] < 0.05].to_csv(OUT_DIR / "pooled_ra_vs_roi_meancurv_68_fdr_sig.csv", index=False)

    lines = []
    lines.append("Pooled RA vs 68 ROI pial MeanCurv")
    lines.append("Within-dataset z-scoring before pooling")
    lines.append(f"ROI tests: {len(results)}")
    lines.append(f"FDR-significant (q < 0.05): {int((results['q_ra'] < 0.05).sum())}")
    lines.append("")
    lines.append("Top hits:")
    for _, row in results.head(15).iterrows():
        lines.append(
            f"  {row['roi']} | beta_ra_z={row['beta_ra_z']:.3f} | p={row['p_ra']:.4g} | q={row['q_ra']:.4g} | "
            f"t_ra={row['t_ra']:.3f} | t_age={row['t_age']:.3f} | t_male={row['t_male']:.3f} | stronger_than_both={row['ra_stronger_than_both']}"
        )
    report_path = OUT_DIR / "pooled_ra_vs_roi_meancurv_68_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
