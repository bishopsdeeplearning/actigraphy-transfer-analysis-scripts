from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
QVC = BASE / "npj_quiet_value_consistency_brain" / "subject_quiet_value_consistency_scores.csv"
OUT_DIR = BASE / "npj_quiet_consistency_grayvol_subcortical_control_brainvol"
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
                "direction": "higher_consistency_higher_volume" if beta > 0 else "higher_consistency_lower_volume",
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
    regional_gray = [
        c
        for c in fs.columns
        if c.startswith(("lh_", "rh_"))
        and "__GrayVol" in c
        and "__measure__" not in c
        and any(tag in c for tag in ["aparc", "DKTatlas", "pial", "a2009s"])
    ]
    aseg_vol = [c for c in fs.columns if c.startswith("aseg__") and c.endswith("__Volume_mm3")]
    classic_subcortical = [
        c for c in aseg_vol
        if not any(bad in c for bad in ["Ventricle", "CSF", "vessel", "choroid_plexus", "5th_Ventricle", "WM_hypointensities", "non_WM_hypointensities"])
    ]

    keep = ["subject", brainvol_col] + regional_gray + aseg_vol
    merged = qvc.merge(meta[["subject", "age", "male"]], on="subject", how="left").merge(fs[keep], on="subject", how="inner")
    predictor = "quiet_value_consistency_composite"

    reg_res = fit_screen(merged, predictor, regional_gray, "regional_grayvol", brainvol_col)
    aseg_res = fit_screen(merged, predictor, aseg_vol, "aseg_all_volume", brainvol_col)
    classic_res = fit_screen(merged, predictor, classic_subcortical, "aseg_classic_subcortical", brainvol_col)

    reg_res.to_csv(OUT_DIR / "regional_grayvol_results.csv", index=False)
    aseg_res.to_csv(OUT_DIR / "aseg_all_volume_results.csv", index=False)
    classic_res.to_csv(OUT_DIR / "aseg_classic_subcortical_results.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ quiet-hour consistency vs regional volume metrics controlling for overall brain volume\n\n")
        f.write(f"Brain-volume covariate: `{brainvol_col}`\n")
        f.write("Model: `regional_volume ~ quiet_value_consistency_z + age_z + male + brain_volume_z`\n\n")
        f.write(f"- regional_grayvol tests: {len(reg_res)}; FDR significant: {int(reg_res['significant_fdr_0_05'].sum())}\n")
        f.write(f"- aseg_all_volume tests: {len(aseg_res)}; FDR significant: {int(aseg_res['significant_fdr_0_05'].sum())}\n")
        f.write(f"- aseg_classic_subcortical tests: {len(classic_res)}; FDR significant: {int(classic_res['significant_fdr_0_05'].sum())}\n\n")
        f.write("## Top regional gray volume hits\n\n")
        f.write(reg_res.head(25).to_csv(index=False))
        f.write("\n## Top classic subcortical hits\n\n")
        f.write(classic_res.head(25).to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'regional_grayvol_results.csv'}")
    print(f"Saved: {OUT_DIR / 'aseg_all_volume_results.csv'}")
    print(f"Saved: {OUT_DIR / 'aseg_classic_subcortical_results.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print("\nTop regional gray volume hits")
    print(reg_res.head(15).to_string(index=False))
    print("\nTop classic subcortical hits")
    print(classic_res.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
