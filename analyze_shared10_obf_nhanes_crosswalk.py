from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


ROOT = Path(r"C:\shared\acc")
NHANES_SUBJECT = ROOT / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
PAXHR_FILES = [
    ROOT / "nhanes_pax_extracted" / "PAXHR_G.parquet",
    ROOT / "nhanes_pax_extracted" / "PAXHR_H.parquet",
]
OBF = ROOT / "obf_metric_analysis" / "subject_metrics.csv"
OUTDIR = ROOT / "cross_dataset_results"

FEATURES = [
    "relative_amplitude",
    "interdaily_stability",
    "lag24_autocorr",
    "l5_mean",
    "nighttime_mean",
    "daytime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
    "quietest_hour_value",
]

NHANES_SALIENT = [
    "age_years",
    "BMXBMI",
    "BMXWAIST",
    "obesity",
    "diabetes_yes",
    "sleep_hours",
    "phq9_total",
    "depression_positive",
]

OBF_COHORT_ORDER = ["control", "adhd", "clinical", "depression", "schizophrenia"]
OBF_CONTRASTS = [("adhd", "control"), ("clinical", "control"), ("depression", "control"), ("schizophrenia", "control")]


def winsorize(series: pd.Series, qlo: float = 0.01, qhi: float = 0.99) -> pd.Series:
    lo = float(series.quantile(qlo))
    hi = float(series.quantile(qhi))
    return series.clip(lo, hi)


def zscore(series: pd.Series) -> pd.Series:
    sd = float(series.std(ddof=0))
    return (series - float(series.mean())) / sd if np.isfinite(sd) and sd > 0 else pd.Series(np.nan, index=series.index)


def compute_is_lag24() -> pd.DataFrame:
    parts = []
    for path in PAXHR_FILES:
        df = pd.read_parquet(path, columns=["SEQN", "PAXDAYH", "PAXSSNHP", "PAXMTSH"])
        df = df.rename(columns={"PAXDAYH": "study_day", "PAXSSNHP": "seconds_from_start", "PAXMTSH": "hour_activity"})
        parts.append(df)
    hr = pd.concat(parts, ignore_index=True)
    hr["SEQN"] = hr["SEQN"].astype(float).astype(int)
    hr["study_day"] = pd.to_numeric(hr["study_day"], errors="coerce")
    hr["seconds_from_start"] = pd.to_numeric(hr["seconds_from_start"], errors="coerce")
    hr["hour_activity"] = pd.to_numeric(hr["hour_activity"], errors="coerce")
    hr = hr.dropna(subset=["SEQN", "study_day", "hour_activity"]).copy()
    hr = hr.sort_values(["SEQN", "study_day", "seconds_from_start"]).reset_index(drop=True)
    hr["hour_index"] = hr.groupby(["SEQN", "study_day"]).cumcount()

    rows = []
    for seqn, sub in hr.groupby("SEQN", sort=False):
        series = sub["hour_activity"].to_numpy(dtype=float)
        hour_labels = sub["hour_index"].to_numpy(dtype=int)
        valid = np.isfinite(series) & np.isfinite(hour_labels)
        series = series[valid]
        hour_labels = hour_labels[valid]
        p = len(series)
        is_value = np.nan
        lag24 = np.nan
        if p >= 48:
            grand_mean = float(np.mean(series))
            denom = float(np.sum((series - grand_mean) ** 2))
            if denom > 0 and all(h in set(hour_labels.tolist()) for h in range(24)):
                by_hour = np.array([float(np.mean(series[hour_labels == h])) for h in range(24)], dtype=float)
                is_value = float((p * np.sum((by_hour - grand_mean) ** 2)) / (24 * denom))
            if p > 24:
                x = pd.Series(series)
                lag24 = float(x.autocorr(lag=24))
        rows.append({"SEQN": int(seqn), "interdaily_stability": is_value, "lag24_autocorr": lag24})
    return pd.DataFrame(rows)


def fit_nhanes_clusters(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    use = df[["SEQN"] + FEATURES + NHANES_SALIENT].dropna(subset=FEATURES).copy()
    for feat in FEATURES:
        use[f"{feat}_w"] = winsorize(use[feat].astype(float))
        use[f"{feat}_z"] = zscore(use[f"{feat}_w"])
    X = use[[f"{f}_z" for f in FEATURES]].to_numpy()

    grid = []
    best = None
    for k in range(2, 7):
        for cov in ["diag", "full", "tied"]:
            gm = GaussianMixture(n_components=k, covariance_type=cov, n_init=20, random_state=42, reg_covar=1e-6)
            gm.fit(X)
            labels = gm.predict(X)
            bic = gm.bic(X)
            sil = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else np.nan
            grid.append({"k": k, "covariance_type": cov, "bic": bic, "silhouette": sil})
            if best is None or bic < best[0]:
                best = (bic, k, cov, gm, labels)

    assert best is not None
    _, best_k, best_cov, gm, labels = best
    probs = gm.predict_proba(X)
    use["cluster"] = labels
    use["cluster_prob_max"] = probs.max(axis=1)
    for i in range(best_k):
        use[f"cluster_prob_{i}"] = probs[:, i]

    cent = use.groupby("cluster")[FEATURES + NHANES_SALIENT].mean().reset_index()
    cent["n"] = use["cluster"].value_counts().sort_index().values

    # adverse health composite to identify healthy vs adverse poles
    def colz(c: str) -> pd.Series:
        return zscore(cent[c].astype(float))

    cent["health_adverse_score"] = (
        colz("BMXBMI")
        + colz("BMXWAIST")
        + colz("phq9_total")
        + colz("depression_positive")
        + colz("diabetes_yes")
        - colz("sleep_hours")
    )
    cent["activity_output_score"] = colz("daytime_mean") + colz("active_hour_value") - colz("nighttime_mean")

    # heuristic phenotype labels
    labels_map = {}
    adverse_cluster = int(cent.sort_values("health_adverse_score", ascending=False).iloc[0]["cluster"])
    healthy_cluster = int(cent.sort_values("health_adverse_score", ascending=True).iloc[0]["cluster"])
    for _, row in cent.iterrows():
        cl = int(row["cluster"])
        if cl == adverse_cluster and row["nighttime_mean"] > cent["nighttime_mean"].median():
            labels_map[cl] = "adverse_noisy_night"
        elif cl == healthy_cluster and row["relative_amplitude"] > cent["relative_amplitude"].median():
            labels_map[cl] = "healthy_organized"
        elif row["daytime_mean"] < cent["daytime_mean"].quantile(0.25) and row["nighttime_mean"] < cent["nighttime_mean"].quantile(0.5):
            labels_map[cl] = "compressed_low_output"
        elif row["daytime_mean"] > cent["daytime_mean"].quantile(0.75):
            labels_map[cl] = "daytime_activated"
        else:
            labels_map[cl] = "intermediate"
    cent["cluster_label"] = cent["cluster"].map(labels_map)
    use["cluster_label"] = use["cluster"].map(labels_map)

    info = {
        "best_k": int(best_k),
        "best_covariance_type": best_cov,
        "best_bic": float(best[0]),
        "best_silhouette": float(pd.DataFrame(grid).sort_values("bic").iloc[0]["silhouette"]),
        "healthy_cluster": healthy_cluster,
        "adverse_cluster": adverse_cluster,
    }
    return use, cent, {"grid": pd.DataFrame(grid), "info": info}


def obf_feature_separation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    group_means = df.groupby("cohort")[FEATURES].mean().reindex(OBF_COHORT_ORDER)
    for feat in FEATURES:
        groups = [df.loc[df["cohort"] == c, feat].dropna().to_numpy(dtype=float) for c in OBF_COHORT_ORDER]
        groups = [g for g in groups if len(g) > 1]
        f_stat, p_val = stats.f_oneway(*groups)
        grand = np.concatenate(groups)
        grand_mean = float(np.mean(grand))
        ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups)
        ss_total = float(np.sum((grand - grand_mean) ** 2))
        eta2 = float(ss_between / ss_total) if ss_total > 0 else np.nan
        means = df.groupby("cohort")[feat].mean()
        highest = means.idxmax()
        lowest = means.idxmin()
        rows.append({
            "feature": feat,
            "anova_F": float(f_stat),
            "p_value": float(p_val),
            "eta2": eta2,
            "highest_group": highest,
            "highest_mean": float(means.loc[highest]),
            "lowest_group": lowest,
            "lowest_mean": float(means.loc[lowest]),
        })
    return pd.DataFrame(rows).sort_values("eta2", ascending=False), group_means.reset_index()


def obf_pairwise_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_a, group_b in OBF_CONTRASTS:
        a = df.loc[df["cohort"] == group_a]
        b = df.loc[df["cohort"] == group_b]
        for feat in FEATURES:
            xa = a[feat].dropna().to_numpy(dtype=float)
            xb = b[feat].dropna().to_numpy(dtype=float)
            diff = float(np.mean(xa) - np.mean(xb))
            pooled_sd = np.sqrt(((len(xa)-1)*np.var(xa, ddof=1) + (len(xb)-1)*np.var(xb, ddof=1)) / (len(xa)+len(xb)-2))
            d = diff / pooled_sd if pooled_sd > 0 else np.nan
            rows.append({"contrast": f"{group_a}_minus_{group_b}", "feature": feat, "mean_diff": diff, "cohens_d": float(d)})
    return pd.DataFrame(rows)


def nhanes_feature_cluster_separation(use: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feat in FEATURES:
        groups = [g[feat].dropna().to_numpy(dtype=float) for _, g in use.groupby("cluster")]
        groups = [g for g in groups if len(g) > 1]
        f_stat, p_val = stats.f_oneway(*groups)
        grand = np.concatenate(groups)
        grand_mean = float(np.mean(grand))
        ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups)
        ss_total = float(np.sum((grand - grand_mean) ** 2))
        eta2 = float(ss_between / ss_total) if ss_total > 0 else np.nan
        rows.append({"feature": feat, "anova_F": float(f_stat), "p_value": float(p_val), "eta2": eta2})
    return pd.DataFrame(rows).sort_values("eta2", ascending=False)


def build_crosswalk(obf_contrasts: pd.DataFrame, nh_cent: pd.DataFrame, healthy_cluster: int, adverse_cluster: int) -> pd.DataFrame:
    healthy = nh_cent.loc[nh_cent["cluster"] == healthy_cluster, FEATURES].iloc[0]
    adverse = nh_cent.loc[nh_cent["cluster"] == adverse_cluster, FEATURES].iloc[0]
    nh_diff = adverse - healthy
    rows = []
    for contrast, sub in obf_contrasts.groupby("contrast"):
        for _, row in sub.iterrows():
            feat = row["feature"]
            obf_diff = float(row["mean_diff"])
            nhanes_diff = float(nh_diff[feat])
            same_direction = np.sign(obf_diff) == np.sign(nhanes_diff) and np.sign(obf_diff) != 0
            rows.append({
                "contrast": contrast,
                "feature": feat,
                "obf_mean_diff": obf_diff,
                "obf_cohens_d": float(row["cohens_d"]),
                "nhanes_adverse_minus_healthy": nhanes_diff,
                "same_direction": bool(same_direction),
            })
    return pd.DataFrame(rows)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    nh = pd.read_csv(NHANES_SUBJECT)
    nh["SEQN"] = nh["SEQN"].astype(float).astype(int)
    islag = compute_is_lag24()
    nh = nh.merge(islag, on="SEQN", how="inner")

    nh_use, nh_cent, nh_extra = fit_nhanes_clusters(nh)
    nh_feat_sep = nhanes_feature_cluster_separation(nh_use)

    obf = pd.read_csv(OBF)
    obf_sep, obf_group_means = obf_feature_separation(obf)
    obf_contrasts = obf_pairwise_contrasts(obf)

    crosswalk = build_crosswalk(
        obf_contrasts,
        nh_cent,
        nh_extra["info"]["healthy_cluster"],
        nh_extra["info"]["adverse_cluster"],
    )

    nh_extra["grid"].to_csv(OUTDIR / "shared10_nhanes_gmm_grid.csv", index=False)
    nh_use.to_csv(OUTDIR / "shared10_nhanes_subject_clusters.csv", index=False)
    nh_cent.to_csv(OUTDIR / "shared10_nhanes_cluster_centroids.csv", index=False)
    nh_feat_sep.to_csv(OUTDIR / "shared10_nhanes_feature_cluster_separation.csv", index=False)
    islag.to_csv(OUTDIR / "shared10_nhanes_is_lag24.csv", index=False)

    obf_sep.to_csv(OUTDIR / "shared10_obf_feature_group_separation.csv", index=False)
    obf_group_means.to_csv(OUTDIR / "shared10_obf_group_means.csv", index=False)
    obf_contrasts.to_csv(OUTDIR / "shared10_obf_pairwise_contrasts.csv", index=False)
    crosswalk.to_csv(OUTDIR / "shared10_obf_nhanes_feature_crosswalk.csv", index=False)

    lines = []
    lines.append("Shared 10-feature accelerometry crosswalk: OBF clinical groups and NHANES phenotypes")
    lines.append("")
    lines.append("Shared feature panel")
    lines.append(", ".join(FEATURES))
    lines.append("")
    lines.append("OBF strongest clinical separators (eta^2)")
    lines.append(obf_sep.head(10).round(6).to_string(index=False))
    lines.append("")
    lines.append("NHANES clustering")
    lines.append(f"best_k = {nh_extra['info']['best_k']}")
    lines.append(f"best_covariance_type = {nh_extra['info']['best_covariance_type']}")
    lines.append(f"best_bic = {nh_extra['info']['best_bic']:.3f}")
    lines.append(f"healthy_cluster = {nh_extra['info']['healthy_cluster']}")
    lines.append(f"adverse_cluster = {nh_extra['info']['adverse_cluster']}")
    lines.append("")
    lines.append("NHANES cluster centroids")
    lines.append(nh_cent[["cluster", "cluster_label", "n"] + FEATURES + NHANES_SALIENT].round(4).to_string(index=False))
    lines.append("")
    lines.append("NHANES features most separated across clusters (eta^2)")
    lines.append(nh_feat_sep.head(10).round(6).to_string(index=False))
    lines.append("")
    lines.append("OBF -> NHANES feature crosswalk against NHANES adverse-minus-healthy direction")
    for contrast, sub in crosswalk.groupby("contrast"):
        lines.append(contrast)
        matched = sub[sub["same_direction"]].sort_values("obf_cohens_d", key=lambda s: s.abs(), ascending=False)
        if matched.empty:
            lines.append("  no directionally matched features")
        else:
            for _, row in matched.head(8).iterrows():
                lines.append(
                    f"  {row['feature']}: OBF diff={row['obf_mean_diff']:+.3f}, d={row['obf_cohens_d']:+.3f}, "
                    f"NHANES adverse-healthy={row['nhanes_adverse_minus_healthy']:+.3f}"
                )
        lines.append("")

    report = OUTDIR / "shared10_obf_nhanes_crosswalk_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "features": FEATURES,
        "nhanes_best_k": nh_extra["info"]["best_k"],
        "nhanes_healthy_cluster": nh_extra["info"]["healthy_cluster"],
        "nhanes_adverse_cluster": nh_extra["info"]["adverse_cluster"],
        "top_obf_features": obf_sep.head(5)["feature"].tolist(),
    }
    (OUTDIR / "shared10_obf_nhanes_crosswalk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(report.resolve())


if __name__ == "__main__":
    main()
