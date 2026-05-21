from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


BASE = Path(r"C:/shared/smartwatch_data")
PROCESSED = BASE / "processed"
RESULTS2 = BASE / "results2"

ACTIVE_HOUR_PATH = RESULTS2 / "most_active_hour_microstructure_by_subject.csv"
QUIET_COMBINED_SUMMARY = RESULTS2 / "nightly_quiet_hour_acc_gravity_rich_identification_summary.csv"

OUT_FEATURES = RESULTS2 / "nightly_active_hour_acc_gravity_rich_features.csv"
OUT_MODEL_SUMMARY = RESULTS2 / "nightly_active_hour_acc_gravity_rich_identification_summary.csv"
OUT_PRED = RESULTS2 / "nightly_active_hour_acc_gravity_rich_identification_predictions.csv"
OUT_TXT = RESULTS2 / "nightly_active_hour_acc_gravity_rich_identification_summary.txt"
OUT_COMPARE = RESULTS2 / "nightly_quiet_vs_active_acc_gravity_identification.csv"

FS = 10.0


def entropy_from_probs(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if len(p) == 0:
        return np.nan
    return float(-(p * np.log2(p)).sum())


def longest_run_fraction(mask):
    if len(mask) == 0:
        return np.nan
    max_run = 1
    run = 1
    for i in range(1, len(mask)):
        if mask[i] == mask[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    return float(max_run / len(mask))


def lag1_autocorr(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return np.nan
    x0 = x[:-1] - np.mean(x[:-1])
    x1 = x[1:] - np.mean(x[1:])
    denom = np.sqrt(np.sum(x0**2) * np.sum(x1**2))
    if denom <= 0:
        return np.nan
    return float(np.sum(x0 * x1) / denom)


def zero_cross_rate(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan
    sx = np.signbit(x)
    return float(np.mean(sx[1:] != sx[:-1]))


def spectral_features(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 16:
        return {
            "dom_freq": np.nan,
            "dom_power_frac": np.nan,
            "spec_entropy": np.nan,
            "lf_power_frac": np.nan,
            "hf_power_frac": np.nan,
            "walk_power_frac": np.nan,
        }
    x = x - np.mean(x)
    if np.allclose(x, 0):
        return {
            "dom_freq": 0.0,
            "dom_power_frac": 0.0,
            "spec_entropy": 0.0,
            "lf_power_frac": 0.0,
            "hf_power_frac": 0.0,
            "walk_power_frac": 0.0,
        }
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / FS)
    valid = freqs > 0
    spec = spec[valid]
    freqs = freqs[valid]
    if len(spec) == 0 or np.sum(spec) <= 0:
        return {
            "dom_freq": np.nan,
            "dom_power_frac": np.nan,
            "spec_entropy": np.nan,
            "lf_power_frac": np.nan,
            "hf_power_frac": np.nan,
            "walk_power_frac": np.nan,
        }
    total = np.sum(spec)
    probs = spec / total
    dom_idx = int(np.argmax(spec))
    return {
        "dom_freq": float(freqs[dom_idx]),
        "dom_power_frac": float(spec[dom_idx] / total),
        "spec_entropy": entropy_from_probs(probs),
        "lf_power_frac": float(np.sum(spec[(freqs >= 0.1) & (freqs < 2.0)]) / total),
        "hf_power_frac": float(np.sum(spec[(freqs >= 2.0) & (freqs <= 5.0)]) / total),
        "walk_power_frac": float(np.sum(spec[(freqs >= 1.6) & (freqs <= 2.3)]) / total),
    }


def compute_recording_acc_features(acc):
    acc = np.asarray(acc, dtype=float)
    if acc.ndim != 2 or acc.shape[0] < 16 or not np.isfinite(acc).all():
        return None

    ax, ay, az = acc[:, 0], acc[:, 1], acc[:, 2]
    mag = np.linalg.norm(acc, axis=1)
    dacc = np.diff(acc, axis=0)
    jerk = np.linalg.norm(dacc, axis=1)

    axis_std = np.std(acc, axis=0, ddof=1)
    quiet_thresh = np.quantile(mag, 0.25)
    active_thresh = np.quantile(mag, 0.75)
    quiet_mask = mag <= quiet_thresh
    active_mask = mag >= active_thresh

    corr_xy = np.corrcoef(ax, ay)[0, 1] if np.std(ax) > 0 and np.std(ay) > 0 else np.nan
    corr_xz = np.corrcoef(ax, az)[0, 1] if np.std(ax) > 0 and np.std(az) > 0 else np.nan
    corr_yz = np.corrcoef(ay, az)[0, 1] if np.std(ay) > 0 and np.std(az) > 0 else np.nan

    mag_spec = spectral_features(mag)
    jerk_spec = spectral_features(jerk) if len(jerk) >= 16 else {
        "dom_freq": np.nan, "dom_power_frac": np.nan, "spec_entropy": np.nan,
        "lf_power_frac": np.nan, "hf_power_frac": np.nan, "walk_power_frac": np.nan,
    }

    feats = {
        "acc__rec_samples": int(len(acc)),
        "acc__rec_ax_mean": float(np.mean(ax)),
        "acc__rec_ay_mean": float(np.mean(ay)),
        "acc__rec_az_mean": float(np.mean(az)),
        "acc__rec_ax_sd": float(np.std(ax, ddof=1)),
        "acc__rec_ay_sd": float(np.std(ay, ddof=1)),
        "acc__rec_az_sd": float(np.std(az, ddof=1)),
        "acc__rec_axis_std_mean": float(np.mean(axis_std)),
        "acc__rec_mag_mean": float(np.mean(mag)),
        "acc__rec_mag_sd": float(np.std(mag, ddof=1)),
        "acc__rec_mag_q10": float(np.quantile(mag, 0.10)),
        "acc__rec_mag_q50": float(np.quantile(mag, 0.50)),
        "acc__rec_mag_q90": float(np.quantile(mag, 0.90)),
        "acc__rec_mag_cv": float(np.std(mag, ddof=1) / np.mean(mag)) if np.mean(mag) != 0 else np.nan,
        "acc__rec_inactivity_frac": float(np.mean(quiet_mask)),
        "acc__rec_activity_frac": float(np.mean(active_mask)),
        "acc__rec_quiet_run_frac": longest_run_fraction(quiet_mask),
        "acc__rec_active_run_frac": longest_run_fraction(active_mask),
        "acc__rec_jerk_mean": float(np.mean(jerk)),
        "acc__rec_jerk_sd": float(np.std(jerk, ddof=1)) if len(jerk) > 1 else 0.0,
        "acc__rec_jerk_rms": float(np.sqrt(np.mean(jerk**2))),
        "acc__rec_jerk_q90": float(np.quantile(jerk, 0.90)),
        "acc__rec_ax_lag1": lag1_autocorr(ax),
        "acc__rec_ay_lag1": lag1_autocorr(ay),
        "acc__rec_az_lag1": lag1_autocorr(az),
        "acc__rec_mag_lag1": lag1_autocorr(mag),
        "acc__rec_ax_zcr": zero_cross_rate(ax),
        "acc__rec_ay_zcr": zero_cross_rate(ay),
        "acc__rec_az_zcr": zero_cross_rate(az),
        "acc__rec_corr_xy": float(corr_xy) if np.isfinite(corr_xy) else np.nan,
        "acc__rec_corr_xz": float(corr_xz) if np.isfinite(corr_xz) else np.nan,
        "acc__rec_corr_yz": float(corr_yz) if np.isfinite(corr_yz) else np.nan,
        "acc__rec_signchange_x": float(np.mean(np.signbit(ax[1:]) != np.signbit(ax[:-1]))),
        "acc__rec_signchange_y": float(np.mean(np.signbit(ay[1:]) != np.signbit(ay[:-1]))),
        "acc__rec_signchange_z": float(np.mean(np.signbit(az[1:]) != np.signbit(az[:-1]))),
    }
    for k, v in mag_spec.items():
        feats[f"acc__rec_mag_{k}"] = v
    for k, v in jerk_spec.items():
        feats[f"acc__rec_jerk_{k}"] = v
    return feats


def circular_concentration(theta):
    if len(theta) == 0:
        return np.nan
    return float(np.sqrt(np.mean(np.cos(theta)) ** 2 + np.mean(np.sin(theta)) ** 2))


def compute_recording_gravity_features(g):
    g = np.asarray(g, dtype=float)
    if g.ndim != 2 or g.shape[0] < 4 or not np.isfinite(g).all():
        return None
    norms = np.linalg.norm(g, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-8)
    if valid.sum() < 4:
        return None
    g = g[valid]
    norms = norms[valid]
    u = g / norms[:, None]

    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    tilt_deg = np.degrees(np.arccos(np.clip(np.abs(uz), 0, 1)))
    az = np.arctan2(uy, ux)

    dots = np.sum(u[1:] * u[:-1], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    ang = np.arccos(dots)
    ang_deg = np.degrees(ang)

    octants = ((ux > 0).astype(int) * 4 + (uy > 0).astype(int) * 2 + (uz > 0).astype(int))
    oct_counts = np.bincount(octants, minlength=8).astype(float)
    oct_probs = oct_counts / oct_counts.sum()

    sign_x = float(np.mean(np.signbit(g[1:, 0]) != np.signbit(g[:-1, 0])))
    sign_y = float(np.mean(np.signbit(g[1:, 1]) != np.signbit(g[:-1, 1])))
    sign_z = float(np.mean(np.signbit(g[1:, 2]) != np.signbit(g[:-1, 2])))

    feats = {
        "grav__rec_samples": int(len(g)),
        "grav__rec_norm_mean": float(np.mean(norms)),
        "grav__rec_norm_sd": float(np.std(norms, ddof=1)) if len(norms) > 1 else 0.0,
        "grav__rec_gx_mean": float(np.mean(g[:, 0])),
        "grav__rec_gy_mean": float(np.mean(g[:, 1])),
        "grav__rec_gz_mean": float(np.mean(g[:, 2])),
        "grav__rec_gx_sd": float(np.std(g[:, 0], ddof=1)),
        "grav__rec_gy_sd": float(np.std(g[:, 1], ddof=1)),
        "grav__rec_gz_sd": float(np.std(g[:, 2], ddof=1)),
        "grav__rec_ux_mean": float(np.mean(ux)),
        "grav__rec_uy_mean": float(np.mean(uy)),
        "grav__rec_uz_mean": float(np.mean(uz)),
        "grav__rec_ux_sd": float(np.std(ux, ddof=1)),
        "grav__rec_uy_sd": float(np.std(uy, ddof=1)),
        "grav__rec_uz_sd": float(np.std(uz, ddof=1)),
        "grav__rec_mean_resultant_length": float(np.linalg.norm(u.mean(axis=0))),
        "grav__rec_tilt_mean": float(np.mean(tilt_deg)),
        "grav__rec_tilt_sd": float(np.std(tilt_deg, ddof=1)) if len(tilt_deg) > 1 else 0.0,
        "grav__rec_tilt_q10": float(np.quantile(tilt_deg, 0.10)),
        "grav__rec_tilt_q50": float(np.quantile(tilt_deg, 0.50)),
        "grav__rec_tilt_q90": float(np.quantile(tilt_deg, 0.90)),
        "grav__rec_az_cos_mean": float(np.mean(np.cos(az))),
        "grav__rec_az_sin_mean": float(np.mean(np.sin(az))),
        "grav__rec_az_concentration": circular_concentration(az),
        "grav__rec_instability_mean": float(np.mean(ang)),
        "grav__rec_instability_sd": float(np.std(ang, ddof=1)) if len(ang) > 1 else 0.0,
        "grav__rec_instability_q50": float(np.quantile(ang, 0.50)),
        "grav__rec_instability_q90": float(np.quantile(ang, 0.90)),
        "grav__rec_flip_frac_15": float(np.mean(ang_deg > 15)),
        "grav__rec_flip_frac_30": float(np.mean(ang_deg > 30)),
        "grav__rec_flip_frac_45": float(np.mean(ang_deg > 45)),
        "grav__rec_flip_frac_60": float(np.mean(ang_deg > 60)),
        "grav__rec_flip_frac_90": float(np.mean(ang_deg > 90)),
        "grav__rec_flip_frac_120": float(np.mean(ang_deg > 120)),
        "grav__rec_sign_change_x": sign_x,
        "grav__rec_sign_change_y": sign_y,
        "grav__rec_sign_change_z": sign_z,
        "grav__rec_sign_change_total": float((sign_x + sign_y + sign_z) / 3.0),
        "grav__rec_octant_entropy": entropy_from_probs(oct_probs),
        "grav__rec_dominant_octant_frac": float(np.max(oct_probs)),
        "grav__rec_longest_octant_run_frac": longest_run_fraction(octants),
    }
    for i in range(8):
        feats[f"grav__rec_octant_frac_{i}"] = float(oct_probs[i])
    return feats


def summarize_night(rec_df, subject, local_date, target_hour):
    out = {"subject": subject, "local_date": local_date, "target_hour": int(target_hour), "n_recordings": len(rec_df)}
    cols = [c for c in rec_df.columns if c != "csv_index"]
    for col in cols:
        vals = pd.to_numeric(rec_df[col], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            out[f"{col}_night_mean"] = np.nan
            out[f"{col}_night_sd"] = np.nan
            continue
        out[f"{col}_night_mean"] = float(np.mean(vals))
        out[f"{col}_night_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def build_nightly_features():
    active = pd.read_csv(ACTIVE_HOUR_PATH, usecols=["subject", "most_active_hour"])
    rows = []
    for _, row in active.iterrows():
        subject = row["subject"]
        target_hour = int(row["most_active_hour"])
        path = PROCESSED / f"{subject}_raw_watch.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(
            path,
            columns=["csv_index", "file_epoch_s", "acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z"],
        )
        if df.empty:
            continue
        df["file_epoch_s"] = pd.to_numeric(df["file_epoch_s"], errors="coerce")
        df = df.dropna(subset=["file_epoch_s"]).copy()
        if df.empty:
            continue
        dt = pd.to_datetime(df["file_epoch_s"], unit="s", utc=True).dt.tz_convert("America/Toronto")
        df["local_date"] = dt.dt.date.astype(str)
        df["hour"] = dt.dt.hour
        df = df[df["hour"] == target_hour].copy()
        if df.empty:
            continue

        nightly_rec_rows = []
        for (local_date, csv_index), rec in df.groupby(["local_date", "csv_index"], sort=False):
            acc = rec[["acc_x", "acc_y", "acc_z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            acc = acc[np.isfinite(acc).all(axis=1)]
            grav = rec[["grav_x", "grav_y", "grav_z"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            grav = grav[np.isfinite(grav).all(axis=1)]
            acc_feats = compute_recording_acc_features(acc)
            grav_feats = compute_recording_gravity_features(grav)
            if acc_feats is None or grav_feats is None:
                continue
            feats = {**acc_feats, **grav_feats, "local_date": local_date, "csv_index": int(csv_index)}
            nightly_rec_rows.append(feats)

        if not nightly_rec_rows:
            continue

        rec_df = pd.DataFrame(nightly_rec_rows)
        for local_date, night_rec in rec_df.groupby("local_date", sort=False):
            out = summarize_night(night_rec.drop(columns=["local_date"]), subject, local_date, target_hour)
            rows.append(out)

    feat_df = pd.DataFrame(rows).sort_values(["subject", "local_date"]).reset_index(drop=True)
    return feat_df


def eval_nearest_night(df, feature_cols, metric="euclidean"):
    preds = []
    X_all = df[feature_cols].to_numpy(dtype=float)
    y_all = df["subject"].to_numpy()

    for i in range(len(df)):
        train_mask = np.ones(len(df), dtype=bool)
        train_mask[i] = False
        X_train = X_all[train_mask]
        y_train = y_all[train_mask]
        x_test = X_all[i : i + 1]
        true_subj = y_all[i]

        scaler = StandardScaler()
        X_train_z = scaler.fit_transform(X_train)
        x_test_z = scaler.transform(x_test)

        if metric == "euclidean":
            dists = np.linalg.norm(X_train_z - x_test_z, axis=1)
        else:
            dists = cosine_distances(x_test_z, X_train_z).ravel()

        order = np.argsort(dists)
        ranked = np.asarray(y_train)[order]
        preds.append(
            {
                "model": f"nearest_night_{metric}",
                "subject": true_subj,
                "local_date": df.iloc[i]["local_date"],
                "pred": ranked[0],
                "rank_true": int(np.where(ranked == true_subj)[0][0]) + 1,
                "top3": true_subj in set(ranked[:3]),
                "top5": true_subj in set(ranked[:5]),
            }
        )
    return pd.DataFrame(preds)


def eval_knn(df, feature_cols, k=3, metric="euclidean"):
    preds = []
    X_all = df[feature_cols].to_numpy(dtype=float)
    y_all = df["subject"].to_numpy()
    labels = np.sort(np.unique(y_all))

    for i in range(len(df)):
        train_mask = np.ones(len(df), dtype=bool)
        train_mask[i] = False
        X_train = X_all[train_mask]
        y_train = y_all[train_mask]
        x_test = X_all[i : i + 1]
        true_subj = y_all[i]

        scaler = StandardScaler()
        X_train_z = scaler.fit_transform(X_train)
        x_test_z = scaler.transform(x_test)

        clf = KNeighborsClassifier(n_neighbors=k, metric=metric, weights="distance")
        clf.fit(X_train_z, y_train)
        proba = clf.predict_proba(x_test_z)[0]
        classes = clf.classes_
        probs = np.zeros(len(labels), dtype=float)
        class_to_idx = {c: j for j, c in enumerate(classes)}
        for j, lab in enumerate(labels):
            if lab in class_to_idx:
                probs[j] = proba[class_to_idx[lab]]
        order = np.argsort(-probs)
        ranked = labels[order]
        preds.append(
            {
                "model": f"knn{k}_{metric}",
                "subject": true_subj,
                "local_date": df.iloc[i]["local_date"],
                "pred": ranked[0],
                "rank_true": int(np.where(ranked == true_subj)[0][0]) + 1,
                "top3": true_subj in set(ranked[:3]),
                "top5": true_subj in set(ranked[:5]),
            }
        )
    return pd.DataFrame(preds)


def summarize_predictions(pred_df, n_subjects):
    return {
        "model": pred_df["model"].iloc[0],
        "n_test_nights": len(pred_df),
        "n_subjects": int(n_subjects),
        "chance_top1": float(1.0 / n_subjects),
        "top1_accuracy": float(np.mean(pred_df["rank_true"] == 1)),
        "top3_accuracy": float(np.mean(pred_df["top3"])),
        "top5_accuracy": float(np.mean(pred_df["top5"])),
        "median_true_rank": float(np.median(pred_df["rank_true"])),
        "mean_true_rank": float(np.mean(pred_df["rank_true"])),
    }


def main():
    feat_df = build_nightly_features()
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    feat_df.to_csv(OUT_FEATURES, index=False)

    feature_cols = [c for c in feat_df.columns if c not in {"subject", "local_date", "target_hour"}]
    n_subjects = feat_df["subject"].nunique()

    pred_frames = [
        eval_nearest_night(feat_df, feature_cols, metric="euclidean"),
        eval_nearest_night(feat_df, feature_cols, metric="cosine"),
        eval_knn(feat_df, feature_cols, k=3, metric="euclidean"),
        eval_knn(feat_df, feature_cols, k=5, metric="euclidean"),
    ]
    pred_all = pd.concat(pred_frames, ignore_index=True)
    pred_all.to_csv(OUT_PRED, index=False)

    summary_rows = []
    for _, sub in pred_all.groupby("model", sort=False):
        summary_rows.append(summarize_predictions(sub, n_subjects))
    summary_df = pd.DataFrame(summary_rows).sort_values("top1_accuracy", ascending=False).reset_index(drop=True)
    summary_df.to_csv(OUT_MODEL_SUMMARY, index=False)

    quiet_summary = pd.read_csv(QUIET_COMBINED_SUMMARY)
    quiet_summary["hour_type"] = "quiet"
    active_summary = summary_df.copy()
    active_summary["hour_type"] = "active"
    compare = pd.concat([quiet_summary, active_summary], ignore_index=True)
    compare.to_csv(OUT_COMPARE, index=False)

    best_quiet = quiet_summary.sort_values("top1_accuracy", ascending=False).iloc[0]
    best_active = active_summary.sort_values("top1_accuracy", ascending=False).iloc[0]

    lines = [
        "Combined ACC + gravity subject identification from nightly most-active-hour rich features",
        "",
        f"N nights: {len(feat_df)}",
        f"N subjects: {n_subjects}",
        f"N combined features: {len(feature_cols)}",
        "",
    ]
    for _, row in summary_df.iterrows():
        lines.extend(
            [
                f"{row['model']}",
                f"- top-1 accuracy: {row['top1_accuracy']:.4f}",
                f"- top-3 accuracy: {row['top3_accuracy']:.4f}",
                f"- top-5 accuracy: {row['top5_accuracy']:.4f}",
                f"- median true rank: {row['median_true_rank']:.2f}",
                f"- mean true rank: {row['mean_true_rank']:.2f}",
                "",
            ]
        )
    lines.extend(
        [
            "Best-model comparison",
            f"- Quiet-hour best: {best_quiet['model']} top-1 = {best_quiet['top1_accuracy']:.4f}",
            f"- Active-hour best: {best_active['model']} top-1 = {best_active['top1_accuracy']:.4f}",
            f"- Active minus quiet: {best_active['top1_accuracy'] - best_quiet['top1_accuracy']:+.4f}",
        ]
    )
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
