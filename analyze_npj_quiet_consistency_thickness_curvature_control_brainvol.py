from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
QVC = BASE / "npj_quiet_value_consistency_brain" / "subject_quiet_value_consistency_scores.csv"
OUT_DIR = BASE / "npj_quiet_consistency_thickness_curvature_control_brainvol"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(float("nan"), index=series.index)
    return (series - series.mean()) / sd


def fit_screen(merged: pd.DataFrame, predictor: str, metrics: list[str], family: str, brainvol_col: str) -> pd.DataFrame:
    rows = []
    for metric in metrics:
        df = merged[[metric, predictor, "age", "male", brainvol_col]].copy()
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        df["pred_z"] = zscore(df[predictor])
        df["age_z"] = zscore(df["age"])
        df["brainvol_z"] = zscore(df[brainvol_col])
        df["male"] = pd.to_numeric(df["male"], errors="coerce")
        df = df.dropna()
        if len(df) < 15:
            continue
        X = sm.add_constant(df[["pred_z", "age_z", "male", "brainvol_z"]], has_constant="add")
        fit = sm.OLS(df[metric], X).fit()
        beta = float(fit.params["pred_z"])
        rows.append(
            {
                "family": family,
                "metric": metric,
                "n": int(len(df)),
                "beta_adj_age_sex_brainvol": beta,
                "se": float(fit.bse["pred_z"]),
                "t": float(fit.tvalues["pred_z"]),
                "p_value": float(fit.pvalues["pred_z"]),
                "direction": "higher_consistency_higher_metric" if beta > 0 else "higher_consistency_lower_metric",
                "beta_brainvol": float(fit.params["brainvol_z"]),
                "p_brainvol": float(fit.pvalues["brainvol_z"]),
            }
        )
    out = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    out["q_value_bh_within_family"] = multipletests(out["p_value"], method="fdr_bh")[1]
    out["significant_fdr_0_05"] = out["q_value_bh_within_family"] < 0.05
    return out


def main() -> None:
    qvc = pd.read_csv(QVC)
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]
    fs = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv")

    brainvol_col = "aseg__measure__BrainSegVol"
    thickavg = [
        c for c in fs.columns
        if c.startswith(("lh_", "rh_")) and c.endswith("__ThickAvg") and "__measure__" not in c and any(tag in c for tag in ["aparc", "DKTatlas", "pial", "a2009s"])
    ]
    meancurv = [
        c for c in fs.columns
        if c.startswith(("lh_", "rh_")) and c.endswith("__MeanCurv") and "__measure__" not in c and any(tag in c for tag in ["aparc", "DKTatlas", "pial", "a2009s"])
    ]
    gauscurv = [
        c for c in fs.columns
        if c.startswith(("lh_", "rh_")) and c.endswith("__GausCurv") and "__measure__" not in c and any(tag in c for tag in ["aparc", "DKTatlas", "pial", "a2009s"])
    ]
    foldind = [
        c for c in fs.columns
        if c.startswith(("lh_", "rh_")) and c.endswith("__FoldInd") and "__measure__" not in c and any(tag in c for tag in ["aparc", "DKTatlas", "pial", "a2009s"])
    ]
    curvind = [
        c for c in fs.columns
        if c.startswith(("lh_", "rh_")) and c.endswith("__CurvInd") and "__measure__" not in c and any(tag in c for tag in ["aparc", "DKTatlas", "pial", "a2009s"])
    ]

    keep = ["subject", brainvol_col] + thickavg + meancurv + gauscurv + foldind + curvind
    merged = qvc.merge(meta[["subject", "age", "male"]], on="subject", how="left").merge(fs[keep], on="subject", how="inner")
    predictor = "quiet_value_consistency_composite"

    family_defs = {
        "thickavg": thickavg,
        "meancurv": meancurv,
        "gauscurv": gauscurv,
        "foldind": foldind,
        "curvind": curvind,
    }

    results = {}
    for family, metrics in family_defs.items():
        results[family] = fit_screen(merged, predictor, metrics, family, brainvol_col)
        results[family].to_csv(OUT_DIR / f"{family}_results.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ quiet-hour consistency vs thickness/curvature controlling for overall brain volume\n\n")
        f.write(f"Brain-volume covariate: `{brainvol_col}`\n")
        f.write("Predictor: `quiet_value_consistency_composite`\n")
        f.write("Model: `regional_metric ~ predictor_z + age_z + male + brain_volume_z`\n\n")
        for family, df in results.items():
            f.write(f"## {family}\n\n")
            f.write(f"- tests: {len(df)}\n")
            f.write(f"- FDR significant: {int(df['significant_fdr_0_05'].sum())}\n\n")
            f.write(df.head(25).to_csv(index=False))
            f.write("\n")

    print(f"Saved: {OUT_DIR / 'report.md'}")
    for family, df in results.items():
        print(f"\nFAMILY {family} tests={len(df)} fdr_sig={int(df['significant_fdr_0_05'].sum())}")
        print(df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
