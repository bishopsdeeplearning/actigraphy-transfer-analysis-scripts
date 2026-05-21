from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
QVC = BASE / "npj_quiet_value_consistency_brain" / "subject_quiet_value_consistency_scores.csv"
OUT_DIR = BASE / "npj_amygdala_qvc_control_hippocampus"
OUT_DIR.mkdir(exist_ok=True)


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(float("nan"), index=series.index)
    return (series - series.mean()) / sd


def main() -> None:
    qvc = pd.read_csv(QVC)
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]
    fs = pd.read_csv(
        NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv",
        usecols=[
            "subject",
            "aseg__Left_Amygdala__Volume_mm3",
            "aseg__Right_Amygdala__Volume_mm3",
            "aseg__Left_Hippocampus__Volume_mm3",
            "aseg__Right_Hippocampus__Volume_mm3",
        ],
    )

    merged = qvc.merge(meta[["subject", "age", "male"]], on="subject", how="left").merge(fs, on="subject", how="inner")
    merged["pred_z"] = zscore(merged["quiet_value_consistency_composite"])
    merged["age_z"] = zscore(merged["age"])
    merged["male"] = pd.to_numeric(merged["male"], errors="coerce")

    tests = [
        (
            "left",
            "aseg__Left_Amygdala__Volume_mm3",
            "aseg__Left_Hippocampus__Volume_mm3",
        ),
        (
            "right",
            "aseg__Right_Amygdala__Volume_mm3",
            "aseg__Right_Hippocampus__Volume_mm3",
        ),
    ]

    rows = []
    for hemi, amyg, hippo in tests:
        df = merged[[amyg, hippo, "pred_z", "age_z", "male"]].copy()
        df[amyg] = pd.to_numeric(df[amyg], errors="coerce")
        df[hippo] = pd.to_numeric(df[hippo], errors="coerce")
        df["hippo_z"] = zscore(df[hippo])
        df = df.dropna()
        X = sm.add_constant(df[["pred_z", "age_z", "male", "hippo_z"]], has_constant="add")
        fit = sm.OLS(df[amyg], X).fit()
        beta = float(fit.params["pred_z"])
        rows.append(
            {
                "hemisphere": hemi,
                "amygdala_metric": amyg,
                "hippocampus_covariate": hippo,
                "n": int(len(df)),
                "beta_qvc_adj_age_sex_hippo": beta,
                "se": float(fit.bse["pred_z"]),
                "t": float(fit.tvalues["pred_z"]),
                "p_value": float(fit.pvalues["pred_z"]),
                "direction": "higher_consistency_higher_amygdala" if beta > 0 else "higher_consistency_lower_amygdala",
                "beta_hippocampus": float(fit.params["hippo_z"]),
                "p_hippocampus": float(fit.pvalues["hippo_z"]),
            }
        )

    res = pd.DataFrame(rows)
    res["q_value_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh"] < 0.05
    res = res.sort_values("p_value").reset_index(drop=True)
    res.to_csv(OUT_DIR / "amygdala_qvc_control_hippocampus_results.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NPJ amygdala vs quiet-value consistency controlling for hippocampus\n\n")
        f.write("Model: `amygdala_volume ~ quiet_value_consistency_z + age_z + male + ipsilateral_hippocampus_z`\n\n")
        f.write(res.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'amygdala_qvc_control_hippocampus_results.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
