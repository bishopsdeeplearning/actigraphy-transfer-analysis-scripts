from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


BASE = Path(r"C:/shared/smartwatch_data")
RESULTS2 = BASE / "results2"

ACC_PATH = RESULTS2 / "nightly_quiet_hour_acc_rich_features.csv"
GRAV_PATH = RESULTS2 / "nightly_quiet_hour_gravity_rich_features.csv"

OUT_FEATURES = RESULTS2 / "nightly_quiet_hour_acc_gravity_rich_features.csv"
OUT_MODEL_SUMMARY = RESULTS2 / "nightly_quiet_hour_acc_gravity_rich_identification_summary.csv"
OUT_PRED = RESULTS2 / "nightly_quiet_hour_acc_gravity_rich_identification_predictions.csv"
OUT_TXT = RESULTS2 / "nightly_quiet_hour_acc_gravity_rich_identification_summary.txt"
OUT_COMPARE = RESULTS2 / "nightly_quiet_hour_acc_vs_gravity_vs_combined_identification.csv"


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
    acc = pd.read_csv(ACC_PATH)
    grav = pd.read_csv(GRAV_PATH)

    acc_id = ["subject", "local_date", "quietest_hour"]
    grav_id = ["subject", "local_date", "quietest_hour"]

    acc_cols = [c for c in acc.columns if c not in acc_id]
    grav_cols = [c for c in grav.columns if c not in grav_id]

    acc = acc.rename(columns={c: f"acc__{c}" for c in acc_cols})
    grav = grav.rename(columns={c: f"grav__{c}" for c in grav_cols})

    feat_df = acc.merge(grav, on=["subject", "local_date", "quietest_hour"], how="inner")
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    feat_df.to_csv(OUT_FEATURES, index=False)

    feature_cols = [c for c in feat_df.columns if c not in {"subject", "local_date", "quietest_hour"}]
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

    acc_summary = pd.read_csv(RESULTS2 / "nightly_quiet_hour_acc_rich_identification_summary.csv")
    grav_summary = pd.read_csv(RESULTS2 / "nightly_quiet_hour_gravity_rich_identification_summary.csv")
    acc_summary["signal"] = "acc"
    grav_summary["signal"] = "gravity"
    summary_df["signal"] = "combined"
    compare = pd.concat([acc_summary, grav_summary, summary_df], ignore_index=True)
    compare.to_csv(OUT_COMPARE, index=False)

    best_acc = acc_summary.sort_values("top1_accuracy", ascending=False).iloc[0]
    best_grav = grav_summary.sort_values("top1_accuracy", ascending=False).iloc[0]
    best_comb = summary_df.sort_values("top1_accuracy", ascending=False).iloc[0]

    lines = [
        "Combined ACC + gravity subject identification from nightly quiet-hour rich features",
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
            f"- ACC best: {best_acc['model']} top-1 = {best_acc['top1_accuracy']:.4f}",
            f"- Gravity best: {best_grav['model']} top-1 = {best_grav['top1_accuracy']:.4f}",
            f"- Combined best: {best_comb['model']} top-1 = {best_comb['top1_accuracy']:.4f}",
            f"- Combined minus ACC: {best_comb['top1_accuracy'] - best_acc['top1_accuracy']:+.4f}",
            f"- Combined minus gravity: {best_comb['top1_accuracy'] - best_grav['top1_accuracy']:+.4f}",
        ]
    )
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
