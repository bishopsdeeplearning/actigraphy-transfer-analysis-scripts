from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
NPJ = BASE / "npj_dataset"
OUT_DIR = BASE / "npj_precuneus_curvature_acc_analysis"
OUT_DIR.mkdir(exist_ok=True)

TARGET = "rh_aparc_pial__precuneus__MeanCurv"


def zscore(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / sd


def prefixed_table(path: Path, prefix: str, keep_cols: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if keep_cols is not None:
        df = df[keep_cols].copy()
    rename = {c: f"{prefix}{c}" for c in df.columns if c != "subject"}
    return df.rename(columns=rename)


def main() -> None:
    meta = pd.read_csv(NPJ / "metadata" / "subject_phase_mesor_lag.csv")
    meta["subject"] = [f"s{i}" for i in range(1, len(meta) + 1)]
    meta = meta[["subject", "age", "male"]].copy()

    ra = prefixed_table(
        NPJ / "derived_metrics" / "ra_is_by_subject.csv",
        "ra_",
    )
    active = prefixed_table(
        NPJ / "derived_metrics" / "most_active_hour_acc_defensible_metrics_by_subject.csv",
        "active_",
    )
    quiet = prefixed_table(
        NPJ / "derived_metrics" / "quietest_hour_acc_defensible_metrics_by_subject.csv",
        "quiet_",
    )
    qh_micro = prefixed_table(
        NPJ / "derived_metrics" / "quietest_hour_microstructure_by_subject.csv",
        "qhmicro_",
    )
    inter_night_raw = pd.read_csv(NPJ / "derived_metrics" / "canonical_quiet_hour_10_inter_night_metrics_by_subject.csv")
    inter_keep = ["subject"] + [c for c in inter_night_raw.columns if c.startswith("qh_acc_") or c in {"quietest_hour", "n_nights"}]
    inter_night = prefixed_table(
        NPJ / "derived_metrics" / "canonical_quiet_hour_10_inter_night_metrics_by_subject.csv",
        "inter_",
        keep_cols=inter_keep,
    )

    fs = pd.read_csv(NPJ / "freesurfer" / "all_freesurfer_numeric_features_by_subject.csv", usecols=["subject", TARGET])

    merged = (
        fs.merge(meta, on="subject", how="inner")
        .merge(ra, on="subject", how="left")
        .merge(active, on="subject", how="left")
        .merge(quiet, on="subject", how="left")
        .merge(qh_micro, on="subject", how="left")
        .merge(inter_night, on="subject", how="left")
    )

    feature_cols = [
        c
        for c in merged.columns
        if c not in {"subject", TARGET, "age", "male"}
    ]

    results = []
    for feature in feature_cols:
        series = pd.to_numeric(merged[feature], errors="coerce")
        if series.notna().sum() < 15:
            continue
        if series.nunique(dropna=True) < 3:
            continue
        df = merged[[TARGET, "age", "male"]].copy()
        df["feature_z"] = zscore(series)
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        df["age_z"] = zscore(df["age"])
        df["male"] = pd.to_numeric(df["male"], errors="coerce")
        df = df.dropna()
        if len(df) < 15:
            continue
        X = sm.add_constant(df[["feature_z", "age_z", "male"]], has_constant="add")
        fit = sm.OLS(df[TARGET], X).fit()
        beta = float(fit.params["feature_z"])
        results.append(
            {
                "feature": feature,
                "n": int(len(df)),
                "beta_adj_age_sex": beta,
                "se": float(fit.bse["feature_z"]),
                "t": float(fit.tvalues["feature_z"]),
                "p_value": float(fit.pvalues["feature_z"]),
                "direction": "higher_feature_higher_precuneus_curvature" if beta > 0 else "higher_feature_lower_precuneus_curvature",
                "beta_age": float(fit.params["age_z"]),
                "p_age": float(fit.pvalues["age_z"]),
                "beta_male": float(fit.params["male"]),
                "p_male": float(fit.pvalues["male"]),
            }
        )

    res = pd.DataFrame(results).sort_values("p_value").reset_index(drop=True)
    res["q_value_bh_all_acc_features"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh_all_acc_features"] < 0.05
    res.to_csv(OUT_DIR / "precuneus_mean_curv_vs_acc_features.csv", index=False)

    sig = res[res["significant_fdr_0_05"]].copy()
    top = res.head(40)
    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# Right precuneus pial mean curvature vs ACC features\n\n")
        f.write(f"- target: `{TARGET}`\n")
        f.write(f"- n_features_tested: {len(res)}\n")
        f.write(f"- n_fdr_significant: {len(sig)}\n\n")
        f.write("Model: `precuneus_meancurv ~ acc_feature_z + age_z + male`\n\n")
        if len(sig):
            f.write("## FDR-significant features\n\n")
            f.write(sig.to_csv(index=False))
            f.write("\n")
        f.write("## Top results\n\n")
        f.write(top.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'precuneus_mean_curv_vs_acc_features.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(f"Features tested: {len(res)}")
    print(f"FDR significant: {len(sig)}")
    if len(sig):
        print("\nFDR significant features")
        print(sig.to_string(index=False))
    print("\nTop results")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
