from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OBF_PATH = Path(r"C:\shared\acc\obf_metric_analysis\subject_metrics.csv")
NH_PATH = Path(r"C:\shared\acc\nhanes_actigraphy_associations\nhanes_pam_merged_subject_table.csv")
OUT_DIR = Path(r"C:\shared\acc\obf_nhanes_profile_matches")

SHARED_FEATURES = [
    "quietest_hour_value",
    "quietest_hour_clock",
    "active_hour_value",
    "active_hour_clock",
    "active_quiet_amplitude",
    "l5_mean",
    "m10_mean",
    "relative_amplitude",
    "daytime_mean",
    "nighttime_mean",
    "day_night_ratio",
    "hourly_entropy",
]


def zscore_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    for f in features:
        mu = out[f].mean()
        sd = out[f].std(ddof=1)
        out[f] = (out[f] - mu) / sd if sd and not np.isnan(sd) else 0.0
    return out


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return float("nan")
    return float(np.dot(a, b) / denom)


def build_nhanes_profiles(df: pd.DataFrame) -> list[dict]:
    profiles: list[dict] = []

    def add_profile(name: str, mask, profile_type: str) -> None:
        sub = df.loc[mask].copy()
        if len(sub) < 100:
            return
        centroid = sub[SHARED_FEATURES].mean()
        profiles.append(
            {
                "profile": name,
                "profile_type": profile_type,
                "n": int(len(sub)),
                **centroid.to_dict(),
            }
        )

    # Adult-only NHANES for comparison to OBF clinical cohorts.
    adult = df[df["age_years"] >= 18].copy()

    age_bins = {
        "age_18_34": (adult["age_years"] >= 18) & (adult["age_years"] <= 34),
        "age_35_49": (adult["age_years"] >= 35) & (adult["age_years"] <= 49),
        "age_50_64": (adult["age_years"] >= 50) & (adult["age_years"] <= 64),
        "age_65_plus": adult["age_years"] >= 65,
    }
    for name, mask in age_bins.items():
        add_profile(name, mask, "age")

    add_profile("female", adult["female"] == 1, "sex")
    add_profile("male", adult["female"] == 0, "sex")

    add_profile("bmi_normal", adult["BMXBMI"] < 25, "adiposity")
    add_profile("bmi_overweight", (adult["BMXBMI"] >= 25) & (adult["BMXBMI"] < 30), "adiposity")
    add_profile("bmi_obese", adult["BMXBMI"] >= 30, "adiposity")
    add_profile("obese_yes", adult["obesity"] == 1, "adiposity")
    add_profile("obese_no", adult["obesity"] == 0, "adiposity")

    add_profile("hypertension_yes", adult["hypertension"] == 1, "cardiometabolic")
    add_profile("hypertension_no", adult["hypertension"] == 0, "cardiometabolic")
    add_profile("diabetes_yes", adult["diabetes_yes"] == 1, "cardiometabolic")
    add_profile("diabetes_no", adult["diabetes_yes"] == 0, "cardiometabolic")

    add_profile("depression_positive", adult["depression_positive"] == 1, "mood_sleep")
    add_profile("depression_negative", adult["depression_positive"] == 0, "mood_sleep")
    add_profile("sleep_trouble_yes", adult["sleep_trouble"] == 1, "mood_sleep")
    add_profile("sleep_trouble_no", adult["sleep_trouble"] == 0, "mood_sleep")
    add_profile("sleep_disorder_yes", adult["sleep_disorder"] == 1, "mood_sleep")
    add_profile("sleep_disorder_no", adult["sleep_disorder"] == 0, "mood_sleep")

    add_profile("sleep_short_lt6", adult["sleep_hours"] < 6, "sleep_duration")
    add_profile("sleep_normal_6_8", (adult["sleep_hours"] >= 6) & (adult["sleep_hours"] <= 8), "sleep_duration")
    add_profile("sleep_long_gt8", adult["sleep_hours"] > 8, "sleep_duration")

    # Curated combined profiles.
    add_profile(
        "young_lean_healthy",
        (adult["age_years"] >= 18)
        & (adult["age_years"] <= 34)
        & (adult["BMXBMI"] < 25)
        & (adult["hypertension"] == 0)
        & (adult["diabetes_yes"] == 0)
        & (adult["depression_positive"] == 0),
        "combined",
    )
    add_profile(
        "midlife_obese_hypertensive",
        (adult["age_years"] >= 50)
        & (adult["age_years"] <= 64)
        & (adult["BMXBMI"] >= 30)
        & (adult["hypertension"] == 1),
        "combined",
    )
    add_profile(
        "older_obese_hypertensive",
        (adult["age_years"] >= 65)
        & (adult["BMXBMI"] >= 30)
        & (adult["hypertension"] == 1),
        "combined",
    )
    add_profile(
        "older_obese_hypertensive_diabetic",
        (adult["age_years"] >= 65)
        & (adult["BMXBMI"] >= 30)
        & (adult["hypertension"] == 1)
        & (adult["diabetes_yes"] == 1),
        "combined",
    )
    add_profile(
        "short_sleep_depressed",
        (adult["sleep_hours"] < 6)
        & (adult["depression_positive"] == 1),
        "combined",
    )
    add_profile(
        "short_sleep_trouble",
        (adult["sleep_hours"] < 6)
        & (adult["sleep_trouble"] == 1),
        "combined",
    )
    add_profile(
        "young_obese",
        (adult["age_years"] >= 18)
        & (adult["age_years"] <= 34)
        & (adult["BMXBMI"] >= 30),
        "combined",
    )

    return profiles


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    obf = pd.read_csv(OBF_PATH)
    nh = pd.read_csv(NH_PATH)

    obf_z = zscore_frame(obf[["cohort"] + SHARED_FEATURES].dropna().copy(), SHARED_FEATURES)
    nh_adult = nh[nh["age_years"] >= 18].copy()
    nh_z = zscore_frame(nh_adult[SHARED_FEATURES + list(set(nh_adult.columns) - set(SHARED_FEATURES))].dropna(subset=SHARED_FEATURES, how="all").copy(), SHARED_FEATURES)

    obf_centroids = (
        obf_z.groupby("cohort")[SHARED_FEATURES].mean().reset_index()
    )

    nh_profiles = pd.DataFrame(build_nhanes_profiles(nh_z))

    matches = []
    for _, obf_row in obf_centroids.iterrows():
        obf_vec = obf_row[SHARED_FEATURES].to_numpy(dtype=float)
        for _, nh_row in nh_profiles.iterrows():
            nh_vec = nh_row[SHARED_FEATURES].to_numpy(dtype=float)
            diff = obf_vec - nh_vec
            matches.append(
                {
                    "obf_group": obf_row["cohort"],
                    "nhanes_profile": nh_row["profile"],
                    "profile_type": nh_row["profile_type"],
                    "n_profile": int(nh_row["n"]),
                    "cosine_similarity": cosine_similarity(obf_vec, nh_vec),
                    "euclidean_distance": float(np.linalg.norm(diff)),
                }
            )

    match_df = pd.DataFrame(matches).sort_values(
        ["obf_group", "cosine_similarity", "euclidean_distance"],
        ascending=[True, False, True],
    )

    match_df.to_csv(OUT_DIR / "obf_to_nhanes_profile_matches.csv", index=False)
    obf_centroids.to_csv(OUT_DIR / "obf_group_centroids_z.csv", index=False)
    nh_profiles.to_csv(OUT_DIR / "nhanes_profile_centroids_z.csv", index=False)

    lines = []
    lines.append("# OBF to NHANES Profile Matching")
    lines.append("")
    lines.append("- Comparison basis: shared actigraphy features only")
    lines.append("- Standardization: z-scored within each dataset before centroid comparison")
    lines.append("- Similarity metrics: cosine similarity and Euclidean distance")
    lines.append("- NHANES restricted to adults (18+) for profile matching")
    lines.append("")
    for group in obf_centroids["cohort"]:
        sub = match_df[match_df["obf_group"] == group].head(8)
        lines.append(f"## {group}")
        lines.append("")
        for _, row in sub.iterrows():
            lines.append(
                f"- `{row['nhanes_profile']}` ({row['profile_type']}, n={int(row['n_profile'])}): "
                f"cosine={row['cosine_similarity']:.3f}, distance={row['euclidean_distance']:.3f}"
            )
        lines.append("")

    (OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'obf_to_nhanes_profile_matches.csv'}")
    print(f"Wrote {OUT_DIR / 'report.md'}")
    for group in obf_centroids["cohort"]:
        print("\n" + group)
        print(match_df[match_df["obf_group"] == group].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
