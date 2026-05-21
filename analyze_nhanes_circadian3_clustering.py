from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


ROOT = Path(r"C:\shared\acc")
NHANES_SUBJECT = ROOT / "nhanes_actigraphy_associations" / "nhanes_pam_merged_subject_table.csv"
PAXHR_FILES = [
    ROOT / "nhanes_pax_extracted" / "PAXHR_G.parquet",
    ROOT / "nhanes_pax_extracted" / "PAXHR_H.parquet",
]
OUTDIR = ROOT / "cross_dataset_results"

FEATURES = ["relative_amplitude", "interdaily_stability", "l5_mean"]
SALIENT = [
    "age_years",
    "BMXBMI",
    "BMXWAIST",
    "obesity",
    "diabetes_yes",
    "sleep_hours",
    "phq9_total",
    "depression_positive",
    "daytime_mean",
    "nighttime_mean",
    "active_hour_value",
    "day_night_ratio",
    "hourly_entropy",
]


def compute_is_from_hourly(hour_df: pd.DataFrame) -> pd.DataFrame:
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

    rows: list[dict[str, float | int]] = []
    for seqn, sub in hr.groupby("SEQN", sort=False):
        series = sub["hour_activity"].to_numpy(dtype=float)
        hour_labels = sub["hour_index"].to_numpy(dtype=int)
        valid = np.isfinite(series) & np.isfinite(hour_labels)
        series = series[valid]
        hour_labels = hour_labels[valid]
        if len(series) < 48:
            is_value = np.nan
            n_hours = int(len(series))
        else:
            grand_mean = float(np.mean(series))
            denom = float(np.sum((series - grand_mean) ** 2))
            present_hours = set(hour_labels.tolist())
            if denom == 0 or any(h not in present_hours for h in range(24)):
                is_value = np.nan
            else:
                by_hour = np.array([float(np.mean(series[hour_labels == h])) for h in range(24)], dtype=float)
                p = len(series)
                is_value = float((p * np.sum((by_hour - grand_mean) ** 2)) / (24 * denom))
            n_hours = int(len(series))
        rows.append({"SEQN": int(seqn), "interdaily_stability": is_value, "n_hour_rows_for_is": n_hours})
    return pd.DataFrame(rows)


def winsorize(series: pd.Series, qlo: float = 0.01, qhi: float = 0.99) -> pd.Series:
    lo = float(series.quantile(qlo))
    hi = float(series.quantile(qhi))
    return series.clip(lo, hi)


def zscore(series: pd.Series) -> pd.Series:
    sd = float(series.std(ddof=0))
    return (series - float(series.mean())) / sd


def choose_label(row: pd.Series) -> str:
    ra = row["relative_amplitude"]
    isv = row["interdaily_stability"]
    l5 = row["l5_mean"]
    if ra > 0.80 and isv > 0.45 and l5 < 110:
        return "organized_quiet"
    if ra < 0.68 and isv < 0.35 and l5 > 140:
        return "disorganized_noisy_night"
    if l5 < 60 and ra > 0.78:
        return "compressed_quiet_low_output"
    return "intermediate"


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    nh = pd.read_csv(NHANES_SUBJECT)
    nh["SEQN"] = nh["SEQN"].astype(float).astype(int)

    is_df = compute_is_from_hourly(pd.DataFrame())
    df = nh.merge(is_df, on="SEQN", how="left")
    use = df[["SEQN"] + FEATURES + SALIENT].dropna(subset=FEATURES).copy()

    for feat in FEATURES:
        use[f"{feat}_w"] = winsorize(use[feat].astype(float))
        use[f"{feat}_z"] = zscore(use[f"{feat}_w"])

    X = use[[f"{f}_z" for f in FEATURES]].to_numpy()

    grid_rows = []
    best = None
    for k in range(2, 7):
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=20, random_state=42, reg_covar=1e-6)
        gm.fit(X)
        labels = gm.predict(X)
        bic = gm.bic(X)
        sil = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else np.nan
        grid_rows.append({"k": k, "bic": bic, "silhouette": sil})
        if best is None or bic < best[0]:
            best = (bic, k, gm, labels)

    assert best is not None
    _, best_k, best_gm, labels = best
    probs = best_gm.predict_proba(X)
    use["cluster"] = labels
    use["cluster_prob_max"] = probs.max(axis=1)
    for i in range(best_k):
        use[f"cluster_prob_{i}"] = probs[:, i]

    cent = use.groupby("cluster")[FEATURES + SALIENT].mean().reset_index()
    cent["n"] = use["cluster"].value_counts().sort_index().values
    cent["cluster_label"] = cent.apply(choose_label, axis=1)
    label_map = dict(zip(cent["cluster"], cent["cluster_label"]))
    use["cluster_label"] = use["cluster"].map(label_map)

    overall = use[SALIENT].mean(numeric_only=True)
    overall_sd = use[SALIENT].std(ddof=0, numeric_only=True).replace(0, np.nan)
    delta_rows = []
    summary_rows = []
    for _, row in cent.iterrows():
        cl = int(row["cluster"])
        label = row["cluster_label"]
        z_deltas = ((row[SALIENT] - overall) / overall_sd).dropna().sort_values()
        strongest_low = z_deltas.head(4)
        strongest_high = z_deltas.tail(4)
        summary_rows.append({
            "cluster": cl,
            "cluster_label": label,
            "n": int(row["n"]),
            "relative_amplitude": float(row["relative_amplitude"]),
            "interdaily_stability": float(row["interdaily_stability"]),
            "l5_mean": float(row["l5_mean"]),
            "top_high_features": "; ".join([f"{idx}={val:+.2f} SD" for idx, val in strongest_high.items()][::-1]),
            "top_low_features": "; ".join([f"{idx}={val:+.2f} SD" for idx, val in strongest_low.items()]),
        })
        for idx, val in z_deltas.items():
            delta_rows.append({"cluster": cl, "cluster_label": label, "feature": idx, "delta_sd": float(val), "cluster_mean": float(row[idx]), "overall_mean": float(overall[idx])})

    pd.DataFrame(grid_rows).to_csv(OUTDIR / "nhanes_circadian3_gmm_grid.csv", index=False)
    use.to_csv(OUTDIR / "nhanes_circadian3_subject_clusters.csv", index=False)
    cent.to_csv(OUTDIR / "nhanes_circadian3_cluster_centroids.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUTDIR / "nhanes_circadian3_cluster_salient_summary.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(OUTDIR / "nhanes_circadian3_cluster_feature_deltas.csv", index=False)
    is_df.to_csv(OUTDIR / "nhanes_interdaily_stability_from_hourly.csv", index=False)

    report_lines = []
    report_lines.append("NHANES clustering on 3 circadian metrics")
    report_lines.append("Features: relative_amplitude, interdaily_stability, l5_mean")
    report_lines.append(f"n = {len(use)}")
    report_lines.append(f"Best GMM by BIC: k = {best_k}, covariance = full")
    best_grid = pd.DataFrame(grid_rows).sort_values("bic").iloc[0]
    report_lines.append(f"BIC = {best_grid['bic']:.2f}")
    if pd.notna(best_grid["silhouette"]):
        report_lines.append(f"Silhouette = {best_grid['silhouette']:.3f}")
    report_lines.append("")
    for row in summary_rows:
        report_lines.append(f"cluster {row['cluster']} | {row['cluster_label']} | n={row['n']}")
        report_lines.append(f"  RA = {row['relative_amplitude']:.3f}")
        report_lines.append(f"  IS = {row['interdaily_stability']:.3f}")
        report_lines.append(f"  l5_mean = {row['l5_mean']:.3f}")
        report_lines.append(f"  strongest high: {row['top_high_features']}")
        report_lines.append(f"  strongest low: {row['top_low_features']}")
        report_lines.append("")

    report_path = OUTDIR / "nhanes_circadian3_clustering_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    summary = {
        "features": FEATURES,
        "n": int(len(use)),
        "best_k": int(best_k),
        "grid": grid_rows,
    }
    (OUTDIR / "nhanes_circadian3_clustering_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(report_path.resolve())


if __name__ == "__main__":
    main()
