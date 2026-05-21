from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


BASE = Path(r"C:\shared\acc")
META = BASE / "nhanes_metadata_extracted"
PROXY = BASE / "nhanes_sleep_consistency_proxy" / "nhanes_with_sleep_consistency_proxy.csv"
OUT_DIR = BASE / "nhanes_all_metadata_vs_sleep_proxy"
OUT_DIR.mkdir(exist_ok=True)

TABLES = ["DEMO", "DPQ", "SLQ", "BMX", "BPX", "DIQ"]
SKIP_COLS = {"SEQN", "cycle"}


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col in SKIP_COLS:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
            # NHANES XPT special missings sometimes land as absurd tiny floats.
            out.loc[out[col].abs() < 1e-20, col] = pd.NA
    return out


def load_cycle_table(prefix: str) -> pd.DataFrame:
    parts = []
    for cycle in ["G", "H"]:
        path = META / f"{prefix}_{cycle}.parquet"
        df = pd.read_parquet(path).copy()
        df["cycle"] = cycle
        parts.append(df)
    return clean_df(pd.concat(parts, ignore_index=True))


def analyze_variable(df: pd.DataFrame, var: str, source: str) -> dict | None:
    dat = pd.DataFrame(
        {
            "x": pd.to_numeric(df["sleep_consistency_proxy_score"], errors="coerce"),
            "y": df[var],
        }
    ).dropna()
    if len(dat) < 50:
        return None

    uniq = sorted(pd.unique(dat["y"]))
    if len(uniq) < 2:
        return None

    if pd.api.types.is_numeric_dtype(dat["y"]) and len(uniq) > 10:
        rho, p = stats.spearmanr(dat["x"], dat["y"])
        return {
            "source": source,
            "variable": var,
            "n": int(len(dat)),
            "test_type": "spearman",
            "effect_label": "rho",
            "effect_value": float(rho),
            "p_value": float(p),
            "group_means_or_note": "",
        }

    if len(uniq) == 2:
        g0 = dat.loc[dat["y"] == uniq[0], "x"]
        g1 = dat.loc[dat["y"] == uniq[1], "x"]
        _, p = stats.ttest_ind(g0, g1, equal_var=False, nan_policy="omit")
        return {
            "source": source,
            "variable": var,
            "n": int(len(dat)),
            "test_type": "ttest",
            "effect_label": "mean_diff_high_minus_low",
            "effect_value": float(g1.mean() - g0.mean()),
            "p_value": float(p),
            "group_means_or_note": f"{uniq[0]}:{g0.mean():.4f}; {uniq[1]}:{g1.mean():.4f}",
        }

    groups = [dat.loc[dat["y"] == u, "x"].to_numpy() for u in uniq]
    f, p = stats.f_oneway(*groups)
    note = "; ".join([f"{u}:{dat.loc[dat['y'] == u, 'x'].mean():.4f}" for u in uniq[:8]])
    return {
        "source": source,
        "variable": var,
        "n": int(len(dat)),
        "test_type": "anova",
        "effect_label": "anova_F",
        "effect_value": float(f),
        "p_value": float(p),
        "group_means_or_note": note,
    }


def main() -> None:
    proxy = pd.read_csv(PROXY, usecols=["SEQN", "cycle", "sleep_consistency_proxy_score"])
    rows = []

    for source in TABLES:
        table = load_cycle_table(source)
        merged = proxy.merge(table, on=["SEQN", "cycle"], how="left")
        vars_ = [c for c in merged.columns if c not in SKIP_COLS and c != "sleep_consistency_proxy_score"]
        for var in vars_:
            row = analyze_variable(merged, var, source)
            if row is not None:
                rows.append(row)

    res = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    res["q_value_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res["significant_fdr_0_05"] = res["q_value_bh"] < 0.05
    res.to_csv(OUT_DIR / "all_metadata_results.csv", index=False)

    sig = res[res["significant_fdr_0_05"]].copy()
    source_summary = (
        res.groupby("source")
        .agg(
            n_tests=("variable", "size"),
            n_fdr_significant=("significant_fdr_0_05", "sum"),
            best_p=("p_value", "min"),
        )
        .reset_index()
        .sort_values(["n_fdr_significant", "best_p"], ascending=[False, True])
    )
    source_summary.to_csv(OUT_DIR / "source_summary.csv", index=False)

    with (OUT_DIR / "report.md").open("w", encoding="utf-8") as f:
        f.write("# NHANES all downloaded metadata vs nighttime-consistency proxy\n\n")
        f.write("This screens every downloaded variable from DEMO, DPQ, SLQ, BMX, BPX, and DIQ against the transferred sleep-consistency proxy score.\n\n")
        f.write(f"- n_tests: {len(res)}\n")
        f.write(f"- n_fdr_significant: {int(sig.shape[0])}\n\n")
        f.write("## Source summary\n\n")
        f.write(source_summary.to_csv(index=False))
        f.write("\n## Top 100 results\n\n")
        f.write(res.head(100).to_csv(index=False))
        f.write("\n## FDR-significant results\n\n")
        f.write(sig.to_csv(index=False))

    print(f"Saved: {OUT_DIR / 'all_metadata_results.csv'}")
    print(f"Saved: {OUT_DIR / 'source_summary.csv'}")
    print(f"Saved: {OUT_DIR / 'report.md'}")
    print(f"Tests: {len(res)}")
    print(f"FDR significant: {int(sig.shape[0])}")
    print("\nSource summary")
    print(source_summary.to_string(index=False))
    print("\nTop results")
    print(res.head(40).to_string(index=False))


if __name__ == "__main__":
    main()
