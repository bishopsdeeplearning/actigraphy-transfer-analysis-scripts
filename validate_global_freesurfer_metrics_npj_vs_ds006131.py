from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


BASE = Path(r"C:\shared\acc")
OUT_DIR = BASE / "cross_dataset_results"

NPJ_DIR = BASE / "npj_dataset"
NPJ_GLOBAL = NPJ_DIR / "freesurfer" / "global_aparc_pial_cortical_metrics_by_subject.csv"
NPJ_NUMERIC = NPJ_DIR / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv"
NPJ_META = NPJ_DIR / "metadata" / "subject_phase_mesor_lag.csv"

DS_FS = BASE / "ds006131_T1_DWI_metadata" / "freesurfer_cbrain"
DS_PARTICIPANTS = BASE / "ds006131_T1_DWI_metadata" / "ds006131" / "participants.tsv"


def parse_measure_line(text: str, key: str) -> float:
    pat = re.compile(rf"# Measure [^,]+, {re.escape(key)}, [^,]+, ([^,]+),")
    m = pat.search(text)
    if not m:
        raise ValueError(f"Measure {key} not found")
    return float(m.group(1).strip())


def parse_pial_stats(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    hemi_mean_thickness = parse_measure_line(text, "MeanThickness")
    hemi_surface_area = parse_measure_line(text, "PialSurfArea")

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("# ColHeaders"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not find ROI table in {path}")

    surf_areas = []
    mean_curvs = []
    for line in lines[header_idx + 1 :]:
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        surf_areas.append(float(parts[2]))
        mean_curvs.append(float(parts[6]))

    surf_areas_arr = np.asarray(surf_areas, dtype=float)
    mean_curvs_arr = np.asarray(mean_curvs, dtype=float)
    hemi_mean_curv = float(np.average(mean_curvs_arr, weights=surf_areas_arr))
    return {
        "surface_area": hemi_surface_area,
        "thickness": hemi_mean_thickness,
        "mean_curv": hemi_mean_curv,
    }


def parse_brainvol_stats(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "lh_cortex_vol": parse_measure_line(text, "lhCortexVol"),
        "rh_cortex_vol": parse_measure_line(text, "rhCortexVol"),
        "cortex_vol": parse_measure_line(text, "CortexVol"),
        "brainsegvol": parse_measure_line(text, "BrainSegVol"),
    }


def ds_base_subject(folder_name: str) -> str:
    m = re.match(r"^(sub-[A-Za-z0-9]+)-\d+$", folder_name)
    return m.group(1) if m else folder_name


def load_ds_metrics() -> pd.DataFrame:
    rows = []
    for subdir in sorted([p for p in DS_FS.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        base_subject = ds_base_subject(subdir.name)
        lh = parse_pial_stats(subdir / "stats" / "lh.aparc.pial.stats")
        rh = parse_pial_stats(subdir / "stats" / "rh.aparc.pial.stats")
        bv = parse_brainvol_stats(subdir / "stats" / "brainvol.stats")
        total_area = lh["surface_area"] + rh["surface_area"]
        rows.append(
            {
                "dataset": "ds006131",
                "subject": base_subject,
                "subject_dir": subdir.name,
                "lh_GrayVol": bv["lh_cortex_vol"],
                "rh_GrayVol": bv["rh_cortex_vol"],
                "global_GrayVol": bv["cortex_vol"],
                "BrainSegVol": bv["brainsegvol"],
                "gray_fraction": bv["cortex_vol"] / bv["brainsegvol"] if bv["brainsegvol"] > 0 else np.nan,
                "lh_ThickAvg": lh["thickness"],
                "rh_ThickAvg": rh["thickness"],
                "global_ThickAvg": (lh["surface_area"] * lh["thickness"] + rh["surface_area"] * rh["thickness"]) / total_area,
                "lh_MeanCurv": lh["mean_curv"],
                "rh_MeanCurv": rh["mean_curv"],
                "global_MeanCurv": (lh["surface_area"] * lh["mean_curv"] + rh["surface_area"] * rh["mean_curv"]) / total_area,
            }
        )

    metrics = pd.DataFrame(rows).drop_duplicates(subset=["subject"], keep="first")
    participants = pd.read_csv(DS_PARTICIPANTS, sep="\t")
    participants["subject"] = participants["participant_id"].astype(str)
    participants["age"] = pd.to_numeric(participants["age"], errors="coerce")
    participants["male"] = participants["sex"].astype(str).str.upper().map({"M": 1, "F": 0})
    return metrics.merge(participants[["subject", "age", "male", "sex"]], on="subject", how="left")


def load_npj_metrics() -> pd.DataFrame:
    global_df = pd.read_csv(NPJ_GLOBAL)
    numeric_df = pd.read_csv(
        NPJ_NUMERIC,
        usecols=[
            "subject",
            "aseg__measure__lhCortexVol",
            "aseg__measure__rhCortexVol",
            "aseg__measure__CortexVol",
            "aseg__measure__BrainSegVol",
        ],
    )
    meta = pd.read_csv(NPJ_META, usecols=["age", "male", "iran"])
    # subject_phase_mesor_lag.csv has no subject column; rows are aligned to the full s1..s52 sequence
    sorted_subjects = [f"s{i}" for i in range(1, len(meta) + 1)]
    meta = meta.copy()
    meta["subject"] = sorted_subjects

    merged = global_df.merge(numeric_df, on="subject", how="inner").merge(meta, on="subject", how="left")
    out = pd.DataFrame(
        {
            "dataset": "npj",
            "subject": merged["subject"],
            "lh_GrayVol": merged["aseg__measure__lhCortexVol"],
            "rh_GrayVol": merged["aseg__measure__rhCortexVol"],
            "global_GrayVol": merged["aseg__measure__CortexVol"],
            "BrainSegVol": merged["aseg__measure__BrainSegVol"],
            "gray_fraction": merged["aseg__measure__CortexVol"] / merged["aseg__measure__BrainSegVol"],
            "lh_ThickAvg": merged["lh_ThickAvg"],
            "rh_ThickAvg": merged["rh_ThickAvg"],
            "global_ThickAvg": merged["global_ThickAvg"],
            "lh_MeanCurv": merged["lh_MeanCurv"],
            "rh_MeanCurv": merged["rh_MeanCurv"],
            "global_MeanCurv": merged["global_MeanCurv"],
            "age": merged["age"],
            "male": merged["male"],
            "iran": merged["iran"],
        }
    )
    return out


def fit_age_sex_model(df: pd.DataFrame, metric: str) -> dict[str, object]:
    sub = df[["age", "male", metric]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    if n < 10 or sub[metric].nunique() < 2 or sub["age"].nunique() < 2 or sub["male"].nunique() < 2:
        return {
            "metric": metric,
            "n": n,
            "beta_age": np.nan,
            "p_age": np.nan,
            "beta_male": np.nan,
            "p_male": np.nan,
            "mean_female": sub.loc[sub["male"] == 0, metric].mean() if n else np.nan,
            "mean_male": sub.loc[sub["male"] == 1, metric].mean() if n else np.nan,
        }
    X = sub[["age", "male"]].copy()
    X["age_z"] = (X["age"] - X["age"].mean()) / X["age"].std(ddof=0)
    X = sm.add_constant(X[["age_z", "male"]])
    y = sub[metric].astype(float)
    fit = sm.OLS(y, X).fit()
    return {
        "metric": metric,
        "n": n,
        "beta_age": float(fit.params["age_z"]),
        "p_age": float(fit.pvalues["age_z"]),
        "beta_male": float(fit.params["male"]),
        "p_male": float(fit.pvalues["male"]),
        "mean_female": float(sub.loc[sub["male"] == 0, metric].mean()),
        "mean_male": float(sub.loc[sub["male"] == 1, metric].mean()),
    }


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    npj = load_npj_metrics()
    ds = load_ds_metrics()
    combined = pd.concat([npj, ds], ignore_index=True)

    metrics = ["global_ThickAvg", "gray_fraction", "global_MeanCurv"]

    combined.to_csv(OUT_DIR / "global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv", index=False)

    summary_rows = []
    regression_rows = []
    for dataset_name, df in [("npj", npj), ("ds006131", ds)]:
        for metric in metrics:
            vals = pd.to_numeric(df[metric], errors="coerce").dropna()
            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "metric": metric,
                    "n": int(len(vals)),
                    "mean": float(vals.mean()),
                    "sd": float(vals.std(ddof=1)),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                }
            )
            row = fit_age_sex_model(df, metric)
            row["dataset"] = dataset_name
            regression_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    reg_df = pd.DataFrame(regression_rows)
    summary_df.to_csv(OUT_DIR / "global_freesurfer_metric_distribution_summary.csv", index=False)
    reg_df.to_csv(OUT_DIR / "global_freesurfer_metric_age_sex_models.csv", index=False)

    lines = []
    lines.append("Global FreeSurfer validity check: NPJ vs ds006131")
    lines.append("")
    lines.append("Metrics: global_ThickAvg, gray_fraction (= CortexVol / BrainSegVol), global_MeanCurv")
    lines.append("")
    for metric in metrics:
        lines.append(metric)
        sub = summary_df[summary_df["metric"] == metric]
        for _, row in sub.iterrows():
            lines.append(
                f"  {row['dataset']}: n={int(row['n'])}, mean={row['mean']:.6f}, sd={row['sd']:.6f}, range=[{row['min']:.6f}, {row['max']:.6f}]"
            )
        regsub = reg_df[reg_df["metric"] == metric]
        for _, row in regsub.iterrows():
            lines.append(
                f"  {row['dataset']} age+sex: beta_age={row['beta_age']:.6f}, p_age={row['p_age']:.4g}, beta_male={row['beta_male']:.6f}, p_male={row['p_male']:.4g}, female_mean={row['mean_female']:.6f}, male_mean={row['mean_male']:.6f}"
            )
        lines.append("")

    report_path = OUT_DIR / "global_freesurfer_validity_check_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {OUT_DIR / 'global_freesurfer_metrics_npj_vs_ds006131_by_subject.csv'}")
    print(f"Saved: {OUT_DIR / 'global_freesurfer_metric_distribution_summary.csv'}")
    print(f"Saved: {OUT_DIR / 'global_freesurfer_metric_age_sex_models.csv'}")
    print(f"Saved: {report_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
