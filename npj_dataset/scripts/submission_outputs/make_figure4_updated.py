from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import ttest_ind

from theme1_figure_common_submission import OUTDIR, RESULTS2, bh_fdr


COLORS = {
    "RA": "#c9792b",
    "IS": "#7a5ea6",
    "ACC": "#0b6e69",
    "Gravity": "#b24c63",
    "low": "#c8c8c8",
}

REID_COLORS = {
    "RA daily": "#c9792b",
    "ACC quiet-run": "#0b6e69",
    "Gravity instability": "#b24c63",
    "ACC+grav scalar": "#6f5a9a",
    "ACC rich": "#2f7f85",
    "ACC+grav rich": "#232323",
}


def compute_group_curve_stats(curves: pd.DataFrame, membership: pd.DataFrame, group_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve_sub = curves.merge(membership[["subject", group_col]], on="subject", how="inner")
    curve_stats = (
        curve_sub.groupby([group_col, "bin15", "hour"])["mean_acc_xyz_std"]
        .agg(["mean", "sem"])
        .reset_index()
    )
    curve_stats.columns = ["group", "bin15", "hour", "mean", "sem"]

    groups = list(membership[group_col].dropna().unique())
    a_name, b_name = groups
    a_df = curve_sub[curve_sub[group_col] == a_name]
    b_df = curve_sub[curve_sub[group_col] == b_name]
    tt_rows = []
    for bin15 in sorted(curve_sub["bin15"].unique()):
        a = a_df.loc[a_df["bin15"] == bin15, "mean_acc_xyz_std"].dropna().to_numpy()
        b = b_df.loc[b_df["bin15"] == bin15, "mean_acc_xyz_std"].dropna().to_numpy()
        p = float(ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue) if len(a) >= 2 and len(b) >= 2 else np.nan
        hour = float(curve_sub.loc[curve_sub["bin15"] == bin15, "hour"].iloc[0])
        tt_rows.append({"bin15": int(bin15), "hour": hour, "p": p})
    tt_df = pd.DataFrame(tt_rows)
    valid = tt_df["p"].notna()
    tt_df.loc[valid, "q"] = bh_fdr(tt_df.loc[valid, "p"].to_numpy())
    tt_df["sig"] = tt_df["p"] < 0.05
    return curve_stats, tt_df


def half_sine_model(x, t0, w, c, a):
    u = (x - t0) / w
    ramp = np.where(u <= 0, 0.0, np.where(u >= 1, 1.0, 0.5 * (1 - np.cos(np.pi * u))))
    return c + a * ramp


def fit_half_sine_from_arrays(x: np.ndarray, y: np.ndarray) -> dict[str, float] | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & (x >= 2) & (x <= 10)
    x = x[mask]
    y = y[mask]
    if len(x) < 5:
        return None
    mask_base = (x >= 2) & (x < 4)
    mask_search = (x >= 4) & (x <= 8)
    if mask_base.sum() < 2 or mask_search.sum() < 2:
        return None
    c0 = float(np.mean(y[mask_base]))
    a0 = float(np.max(y[mask_search]) - c0)
    if not np.isfinite(a0) or a0 <= 0:
        a0 = float(np.max(y) - np.min(y))
    x0 = np.array([4.5, 2.5, c0, max(a0, 1e-4)])
    lb = np.array([3.0, 1.0, np.min(y) - 1.0, 0.0])
    ub = np.array([7.0, 5.0, np.max(y) + 1.0, max(1e-4, 3 * np.ptp(y) + 1.0)])

    def resid(p):
        return half_sine_model(x, *p) - y

    try:
        res = least_squares(resid, x0=x0, bounds=(lb, ub), loss="soft_l1")
    except Exception:
        return None
    t0, w, c, a = res.x
    yhat = half_sine_model(x, t0, w, c, a)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        "t0": float(t0),
        "w": float(w),
        "mid": float(t0 + 0.5 * w),
        "end": float(t0 + w),
        "c": float(c),
        "a": float(a),
        "r2": float(r2),
    }


def fit_half_sine_curve(summary: pd.DataFrame) -> dict[str, float] | None:
    return fit_half_sine_from_arrays(
        summary["hour"].to_numpy(dtype=float),
        summary["mean"].to_numpy(dtype=float),
    )


def subject_rise_times(curves: pd.DataFrame, membership: pd.DataFrame, group_col: str) -> pd.DataFrame:
    curve_sub = curves.merge(membership[["subject", group_col]], on="subject", how="inner")
    rows = []
    for (subject, group), sub in curve_sub.groupby(["subject", group_col], sort=False):
        fit = fit_half_sine_from_arrays(
            sub["hour"].to_numpy(dtype=float),
            sub["mean_acc_xyz_std"].to_numpy(dtype=float),
        )
        if fit is None:
            continue
        fit.update({"subject": subject, "group": group})
        rows.append(fit)
    return pd.DataFrame(rows)


def rise_time(summary: pd.DataFrame) -> float:
    sub = summary[(summary["hour"] >= 0) & (summary["hour"] <= 10)].sort_values("hour").copy()
    x = sub["hour"].to_numpy(dtype=float)
    y = sub["mean"].to_numpy(dtype=float)
    if len(x) < 2:
        return np.nan
    baseline = float(np.nanmin(y[x <= 6])) if np.any(x <= 6) else float(np.nanmin(y))
    peak = float(np.nanmax(y[x >= 6])) if np.any(x >= 6) else float(np.nanmax(y))
    thresh = baseline + 0.5 * (peak - baseline)
    for i in range(1, len(x)):
        if y[i - 1] <= thresh <= y[i]:
            if y[i] == y[i - 1]:
                return float(x[i])
            frac = (thresh - y[i - 1]) / (y[i] - y[i - 1])
            return float(x[i - 1] + frac * (x[i] - x[i - 1]))
    return np.nan


def draw_curve_panel(ax, curve_stats: pd.DataFrame, tt_df: pd.DataFrame, order: list[str], colors: dict[str, str], labels: dict[str, str], title: str):
    rt = {}
    for group in order:
        sub = curve_stats[curve_stats["group"] == group].sort_values("bin15")
        ax.plot(sub["hour"], sub["mean"], color=colors[group], lw=2.0, label=labels[group])
        ax.fill_between(sub["hour"], sub["mean"] - sub["sem"], sub["mean"] + sub["sem"], color=colors[group], alpha=0.18)
        fit = fit_half_sine_curve(sub)
        rt[group] = fit["mid"] if fit is not None else np.nan
        if fit is not None:
            xfit = np.linspace(2, 10, 300)
            yfit = half_sine_model(xfit, fit["t0"], fit["w"], fit["c"], fit["a"])
            ax.plot(xfit, yfit, color=colors[group], lw=1.5, ls="--", alpha=0.55)
            ax.axvline(fit["mid"], color=colors[group], lw=1.0, ls=":", alpha=0.85)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=8)
    ax.set_xlabel("Clock time (hours)")
    ax.set_ylabel("Mean ACC xyz std")
    ax.set_xlim(0, 10)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.legend(frameon=False, fontsize=6.8, loc="lower right")
    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin
    sig_y = ymax + 0.05 * yr
    nominal = tt_df[(tt_df["p"] < 0.05) & (tt_df["hour"] <= 10)]
    for _, row in nominal.iterrows():
        ax.plot([row["hour"] - 0.125, row["hour"] + 0.125], [sig_y, sig_y], color="black", lw=1.0)
    ax.set_ylim(ymin, ymax + 0.18 * yr)
    delta = rt[order[1]] - rt[order[0]] if np.isfinite(rt[order[1]]) and np.isfinite(rt[order[0]]) else np.nan
    ax.text(
        0.02,
        0.96,
        f"Δrise = {delta:.2f} h" if np.isfinite(delta) else "Δrise = n/a",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "black", "lw": 0.5},
    )
    ax.grid(False)


def main() -> None:
    quiet_feat = pd.read_csv(RESULTS2 / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    inter_feat = pd.read_csv(RESULTS2 / "canonical_quiet_hour_10_inter_night_metrics_by_subject.csv")
    rai = pd.read_csv(RESULTS2 / "ra_is_by_subject.csv")
    curves = pd.read_csv(RESULTS2 / "all_subjects_15min_meanxyz_curves_6x10.csv")
    summary = pd.read_csv(RESULTS2 / "figure4_reidentification_summary.csv")

    subj = quiet_feat[["subject", "still_run_max_fraction_abs"]].merge(
        inter_feat[["subject", "qh_grav_instability_mean_nights"]],
        on="subject",
        how="inner",
    ).merge(
        rai[["subject", "relative_amplitude", "interdaily_stability"]],
        on="subject",
        how="left",
    )

    subj["ra_split"] = np.where(subj["relative_amplitude"] >= float(subj["relative_amplitude"].median()), "High RA", "Low RA")
    subj["is_split"] = np.where(subj["interdaily_stability"] >= float(subj["interdaily_stability"].median()), "High IS", "Low IS")
    subj["acc_split"] = np.where(subj["still_run_max_fraction_abs"] >= float(subj["still_run_max_fraction_abs"].median()), "High quiescence", "Low quiescence")
    subj["grav_split"] = np.where(subj["qh_grav_instability_mean_nights"] >= float(subj["qh_grav_instability_mean_nights"].median()), "High grav", "Low grav")

    ra_curve, ra_tt = compute_group_curve_stats(curves, subj[["subject", "ra_split"]], "ra_split")
    is_curve, is_tt = compute_group_curve_stats(curves, subj[["subject", "is_split"]], "is_split")
    acc_curve, acc_tt = compute_group_curve_stats(curves, subj[["subject", "acc_split"]], "acc_split")
    grav_curve, grav_tt = compute_group_curve_stats(curves, subj[["subject", "grav_split"]], "grav_split")

    rise_specs = [
        ("RA", "ra_split", ["Low RA", "High RA"]),
        ("IS", "is_split", ["Low IS", "High IS"]),
        ("ACC", "acc_split", ["Low quiescence", "High quiescence"]),
        ("Gravity", "grav_split", ["Low grav", "High grav"]),
    ]
    rise_rows = []
    for label, split_col, order_groups in rise_specs:
        subj_rt = subject_rise_times(curves, subj[["subject", split_col]], split_col)
        low = subj_rt.loc[subj_rt["group"] == order_groups[0], "mid"].dropna().to_numpy(dtype=float)
        high = subj_rt.loc[subj_rt["group"] == order_groups[1], "mid"].dropna().to_numpy(dtype=float)
        delta = float(np.mean(high) - np.mean(low))
        se = float(np.sqrt(np.var(high, ddof=1) / len(high) + np.var(low, ddof=1) / len(low))) if len(high) > 1 and len(low) > 1 else np.nan
        p = float(ttest_ind(high, low, equal_var=False, nan_policy="omit").pvalue) if len(high) > 1 and len(low) > 1 else np.nan
        rise_rows.append({"label": label, "delta": delta, "se": se, "p": p})
    rise_df = pd.DataFrame(rise_rows)

    order = ["RA daily", "ACC quiet-run", "Gravity instability", "ACC+grav scalar", "ACC rich", "ACC+grav rich"]
    summary = summary.set_index("method").loc[order].reset_index()

    fig = plt.figure(figsize=(19, 10.5), facecolor="white")
    outer = fig.add_gridspec(2, 5, height_ratios=[0.95, 0.78], wspace=0.24, hspace=0.28)

    axA = fig.add_subplot(outer[0, 0])
    axB = fig.add_subplot(outer[0, 1])
    axC = fig.add_subplot(outer[0, 2])
    axD = fig.add_subplot(outer[0, 3])
    axE = fig.add_subplot(outer[0, 4])
    axF = fig.add_subplot(outer[1, :])

    draw_curve_panel(
        axA, ra_curve, ra_tt, ["Low RA", "High RA"],
        {"Low RA": COLORS["low"], "High RA": COLORS["RA"]},
        {"Low RA": "Low RA", "High RA": "High RA"},
        "A  24-hour curves by RA",
    )
    draw_curve_panel(
        axB, is_curve, is_tt, ["Low IS", "High IS"],
        {"Low IS": COLORS["low"], "High IS": COLORS["IS"]},
        {"Low IS": "Low IS", "High IS": "High IS"},
        "B  24-hour curves by IS",
    )
    draw_curve_panel(
        axC, acc_curve, acc_tt, ["Low quiescence", "High quiescence"],
        {"Low quiescence": COLORS["low"], "High quiescence": COLORS["ACC"]},
        {"Low quiescence": "Low quiescence", "High quiescence": "High quiescence"},
        "C  24-hour curves by ACC quiescence",
    )
    draw_curve_panel(
        axD, grav_curve, grav_tt, ["Low grav", "High grav"],
        {"Low grav": COLORS["low"], "High grav": COLORS["Gravity"]},
        {"Low grav": "Low grav", "High grav": "High grav"},
        "D  24-hour curves by gravity instability",
    )

    x = np.arange(len(rise_df))
    vals = rise_df["delta"].to_numpy(dtype=float)
    errs = rise_df["se"].to_numpy(dtype=float)
    cols = [COLORS["RA"], COLORS["IS"], COLORS["ACC"], COLORS["Gravity"]]
    axE.bar(x, vals, color=cols, alpha=0.9, yerr=errs, capsize=3, ecolor="black", linewidth=0.8)
    axE.axhline(0, color="#666666", lw=0.8)
    axE.set_xticks(x)
    axE.set_xticklabels(rise_df["label"].tolist())
    axE.set_ylabel("High-low Δ rise time (h)")
    axE.set_title("E  Rise-time summary", loc="left", fontweight="bold", fontsize=10, pad=8)
    ymin, ymax = min(vals), max(vals)
    yr = (ymax - ymin) if ymax > ymin else 1.0
    axE.set_ylim(min(-0.5, ymin - 0.25 * yr), max(1.0, ymax + 0.35 * yr))
    for xi, row in enumerate(rise_df.itertuples()):
        axE.text(xi, row.delta + (0.06 if row.delta >= 0 else -0.08), f"{row.delta:.2f}\np={row.p:.2g}", ha="center", va="bottom" if row.delta >= 0 else "top", fontsize=7.2)
    axE.grid(False)

    x = np.arange(len(order))
    width = 0.22
    axF.bar(x - width, summary["top1_accuracy"], width=width, color=[REID_COLORS[m] for m in order], alpha=0.95, label="Top-1")
    axF.bar(x, summary["top3_accuracy"], width=width, color=[REID_COLORS[m] for m in order], alpha=0.55, label="Top-3")
    axF.bar(x + width, summary["top5_accuracy"], width=width, color=[REID_COLORS[m] for m in order], alpha=0.28, label="Top-5")
    axF.axhline(float(summary["chance_top1"].iloc[0]), color="black", lw=1.0, ls="--", label="Chance top-1")
    axF.set_xticks(x)
    axF.set_xticklabels(order, rotation=18, ha="right")
    axF.set_ylabel("Accuracy")
    axF.set_ylim(0, max(0.52, float(summary["top5_accuracy"].max()) + 0.08))
    axF.set_title("F  Supporting analysis: subject re-identification", loc="left", fontweight="bold", fontsize=11, pad=8)
    axF.legend(frameon=False, fontsize=8, loc="upper left")
    axF.grid(False)
    for xi, row in zip(x, summary.itertuples()):
        axF.text(xi - width, row.top1_accuracy + 0.012, f"{row.top1_accuracy:.2f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Figure 4. Supporting analyses relating nighttime microstructure to morning curve shape and subject-specific information", y=0.992, fontweight="bold", fontsize=15)
    out_base = OUTDIR / "Figure4_updated"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
