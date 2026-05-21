from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
META = BASE / "nhanes_metadata_extracted"
PROXY = BASE / "nhanes_sleep_consistency_proxy" / "nhanes_with_sleep_consistency_proxy.csv"
OUT_DIR = BASE / "nhanes_full_cardiometabolic_panel"
OUT_DIR.mkdir(exist_ok=True)


BMX_VARS = [
    "BMXWT",
    "BMXRECUM",
    "BMXHEAD",
    "BMXHT",
    "BMXBMI",
    "BMDBMIC",
    "BMXLEG",
    "BMXARML",
    "BMXARMC",
    "BMXWAIST",
    "BMXSAD1",
    "BMXSAD2",
    "BMXSAD3",
    "BMXSAD4",
    "BMDAVSAD",
    "BMDSADCM",
]

BPX_VARS = [
    "BPXPLS",
    "BPXPULS",
    "BPXSY1",
    "BPXDI1",
    "BPXSY2",
    "BPXDI2",
    "BPXSY3",
    "BPXDI3",
    "BPXSY4",
    "BPXDI4",
]

DIQ_VARS = [
    "DIQ010", "DID040", "DIQ160", "DIQ170", "DIQ172",
    "DIQ175A", "DIQ175B", "DIQ175C", "DIQ175D", "DIQ175E", "DIQ175F", "DIQ175G",
    "DIQ175H", "DIQ175I", "DIQ175J", "DIQ175K", "DIQ175L", "DIQ175M", "DIQ175N",
    "DIQ175O", "DIQ175P", "DIQ175Q", "DIQ175R", "DIQ175S", "DIQ175T", "DIQ175U",
    "DIQ175V", "DIQ175W", "DIQ175X", "DIQ180", "DIQ050", "DID060", "DIQ060U",
    "DIQ070", "DIQ230", "DIQ240", "DID250", "DID260", "DIQ260U", "DIQ275",
    "DIQ280", "DIQ291", "DIQ300S", "DIQ300D", "DID310S", "DID310D", "DID320",
    "DID330", "DID341", "DID350", "DIQ350U", "DIQ360", "DIQ080"
]


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col == "cycle":
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out.loc[out[col].abs() < 1e-20, col] = pd.NA
    return out


def load_cycle_table(prefix: str, vars_: list[str]) -> pd.DataFrame:
    parts = []
    for cycle in ["G", "H"]:
        path = META / f"{prefix}_{cycle}.parquet"
        df = pd.read_parquet(path)
        keep = ["SEQN"] + [v for v in vars_ if v in df.columns]
        df = df[keep].copy()
        df["cycle"] = cycle
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    return clean_df(out)


def assoc_rows(df: pd.DataFrame, vars_: list[str], source: str) -> list[dict]:
    rows = []
    x = pd.to_numeric(df["sleep_consistency_proxy_score"], errors="coerce")
    for var in vars_:
        if var not in df.columns:
            continue
        y = df[var]
        dat = pd.DataFrame({"x": x, "y": y}).dropna()
        if len(dat) < 50:
            continue
        uniq = sorted(pd.unique(dat["y"]))
        if len(uniq) < 2:
            continue
        if pd.api.types.is_numeric_dtype(dat["y"]) and len(uniq) > 10:
            rho, p = stats.spearmanr(dat["x"], dat["y"])
            rows.append(
                {
                    "source": source,
                    "variable": var,
                    "n": int(len(dat)),
                    "test_type": "spearman",
                    "effect_label": "rho",
                    "effect_value": float(rho),
                    "p_value": float(p),
                    "group_means_or_note": "",
                }
            )
        elif len(uniq) == 2:
            g0 = dat.loc[dat["y"] == uniq[0], "x"]
            g1 = dat.loc[dat["y"] == uniq[1], "x"]
            _, p = stats.ttest_ind(g0, g1, equal_var=False, nan_policy="omit")
            rows.append(
                {
                    "source": source,
                    "variable": var,
                    "n": int(len(dat)),
                    "test_type": "ttest",
                    "effect_label": "mean_diff_high_minus_low",
                    "effect_value": float(g1.mean() - g0.mean()),
                    "p_value": float(p),
                    "group_means_or_note": f"{uniq[0]}:{g0.mean():.4f}; {uniq[1]}:{g1.mean():.4f}",
                }
            )
        else:
            groups = [dat.loc[dat["y"] == u, "x"].to_numpy() for u in uniq]
            f, p = stats.f_oneway(*groups)
            note = "; ".join([f"{u}:{dat.loc[dat['y']==u,'x'].mean():.4f}" for u in uniq[:8]])
            rows.append(
                {
                    "source": source,
                    "variable": var,
                    "n": int(len(dat)),
                    "test_type": "anova",
                    "effect_label": "anova_F",
                    "effect_value": float(f),
                    "p_value": float(p),
                    "group_means_or_note": note,
                }
            )
    return rows


def main() -> None:
    proxy = pd.read_csv(PROXY, usecols=["SEQN", "cycle", "sleep_consistency_proxy_score"])

    bmx = load_cycle_table("BMX", BMX_VARS)
    bpx = load_cycle_table("BPX", BPX_VARS)
    diq = load_cycle_table("DIQ", DIQ_VARS)

    bmx_m = proxy.merge(bmx, on=["SEQN", "cycle"], how="left")
    bpx_m = proxy.merge(bpx, on=["SEQN", "cycle"], how="left")
    diq_m = proxy.merge(diq, on=["SEQN", "cycle"], how="left")

    rows = []
    rows += assoc_rows(bmx_m, BMX_VARS, "BMX")
    rows += assoc_rows(bpx_m, BPX_VARS, "BPX")
    rows += assoc_rows(diq_m, DIQ_VARS, "DIQ")

    res = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    res["q_value_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh"] < 0.05
    res.to_csv(OUT_DIR / "cardiometabolic_panel_results.csv", index=False)

    top = res.head(40)
    sig = res[res["significant_fdr_0_05"]]
    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NHANES full cardiometabolic panel vs nighttime-consistency proxy\n\n")
        f.write("Panel includes downloaded BMX body measures, BPX blood-pressure/pulse measures, and DIQ diabetes questionnaire variables.\n\n")
        f.write(f"- n_tests: {len(res)}\n")
        f.write(f"- n_fdr_significant: {len(sig)}\n\n")
        f.write("## Top results\n\n")
        f.write(top.to_csv(index=False))
        f.write("\n## Significant results\n\n")
        f.write(sig.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'cardiometabolic_panel_results.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(f"Tests: {len(res)}")
    print(f"FDR significant: {len(sig)}")
    print("\nTop results")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
