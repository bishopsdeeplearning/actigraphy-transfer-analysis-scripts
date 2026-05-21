from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(r"C:\shared\smartwatch_data\results2")))
import make_figure1_quiescence_vs_circadian as f1

from theme1_figure_common_submission import OUTDIR


SECOND_INTER_SUBJECT = "s10"


def add_nightly_instability_panel(ax, nightly_inter: pd.DataFrame, subject: str, title: str, color: str):
    night_sub = nightly_inter[nightly_inter["subject"] == subject].copy()
    night_sub["local_date"] = pd.to_datetime(night_sub["local_date"])
    night_sub = night_sub.sort_values("local_date")
    mean_inst = float(night_sub["grav_orientation_instability"].mean())
    ax.plot(night_sub["local_date"], night_sub["grav_orientation_instability"], color="#666666", lw=1.0, alpha=0.7)
    ax.scatter(night_sub["local_date"], night_sub["grav_orientation_instability"], color=color, s=16, zorder=3)
    ax.axhline(mean_inst, color="black", lw=1.2, linestyle="--")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=8)
    ax.set_xlabel("Night")
    ax.set_ylabel("Nightly quiet-hour\norientation instability")
    ax.tick_params(axis="x", rotation=45)
    ax.text(
        0.02,
        0.96,
        f"{subject}\nmean = {mean_inst:.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "black", "lw": 0.5},
    )


def main() -> None:
    quiet = pd.read_csv(f1.RESULTS2 / "quietest_hour_microstructure_by_subject.csv")
    quiet_def = pd.read_csv(f1.RESULTS2 / "quietest_hour_acc_defensible_metrics_by_subject.csv")
    inter = pd.read_csv(f1.RESULTS2 / "canonical_quiet_hour_10_inter_night_metrics_by_subject.csv")
    nightly_inter = pd.read_csv(f1.RESULTS2 / "canonical_quiet_hour_nightly_metrics_long.csv")

    quiet_hour_s14 = int(quiet.loc[quiet["subject"] == f1.STABLE_SUBJECT, "quietest_hour"].iloc[0])
    quiet_hour_s3 = int(quiet.loc[quiet["subject"] == f1.RAW_EXAMPLE_SUBJECT, "quietest_hour"].iloc[0])
    stable_daily_acc, stable_grand_acc = f1.build_subject_daily_curves(f1.STABLE_SUBJECT, mode="acc")
    unstable_daily_acc, unstable_grand_acc = f1.build_subject_daily_curves(f1.UNSTABLE_SUBJECT, mode="acc")
    stable_daily_grav, stable_grand_grav = f1.build_subject_daily_curves(f1.STABLE_SUBJECT, mode="grav")
    unstable_daily_grav, unstable_grand_grav = f1.build_subject_daily_curves(f1.UNSTABLE_SUBJECT, mode="grav")
    cohort_axes_acc, cohort_axes_grav = f1.build_axis_grand_averages()
    cohort_acc_summary, _ = f1.summarize_axis_curves(cohort_axes_acc, ["acc_x", "acc_y", "acc_z"], flip_axes={"acc_y", "acc_z"})
    cohort_grav_summary, _ = f1.summarize_axis_curves(cohort_axes_grav, ["grav_x", "grav_y", "grav_z"], flip_axes={"grav_y", "grav_z"})
    cohort_acc_summary = f1.collapse_summary_to_hourly(cohort_acc_summary, ["acc_x", "acc_y", "acc_z"])
    cohort_grav_summary = f1.collapse_summary_to_hourly(cohort_grav_summary, ["grav_x", "grav_y", "grav_z"])

    still_thr = float(quiet_def["still_threshold_abs"].iloc[0])
    g_chunk, g_meta = f1.choose_long_still_run_chunk(f1.STABLE_SUBJECT, quiet_hour_s14, still_thr)

    sleep_raw = f1.extract_specific_chunk(f1.RAW_EXAMPLE_SUBJECT, f1.RAW_SLEEP_DATE, int(f1.RAW_SLEEP_CSV_INDEX))
    active_raw = f1.extract_specific_chunk(f1.RAW_EXAMPLE_SUBJECT, f1.RAW_ACTIVE_DATE, int(f1.RAW_ACTIVE_CSV_INDEX))
    sleep_acc = f1.meancenter_cols(sleep_raw[["acc_x", "acc_y", "acc_z"]].iloc[:200].copy(), ["acc_x", "acc_y", "acc_z"])
    active_acc = f1.meancenter_cols(active_raw[["acc_x", "acc_y", "acc_z"]].iloc[:200].copy(), ["acc_x", "acc_y", "acc_z"])
    sleep_grav = f1.meancenter_cols(sleep_raw[["grav_x", "grav_y", "grav_z"]].iloc[:200].copy(), ["grav_x", "grav_y", "grav_z"])
    active_grav = f1.meancenter_cols(active_raw[["grav_x", "grav_y", "grav_z"]].iloc[:200].copy(), ["grav_x", "grav_y", "grav_z"])
    sleep_acc = sleep_acc.iloc[:100].copy()
    active_acc = active_acc.iloc[:100].copy()
    sleep_grav = sleep_grav.iloc[:100].copy()
    active_grav = active_grav.iloc[:100].copy()
    t_raw = np.arange(len(sleep_acc)) / 10.0

    fig = plt.figure(figsize=(18, 15), facecolor="white")
    outer = fig.add_gridspec(3, 3, width_ratios=[1.25, 1.05, 1.0], height_ratios=[1, 1, 0.78], wspace=0.35, hspace=0.42)
    accA = outer[0, 0].subgridspec(2, 1, hspace=0.18)
    accB = outer[0, 1].subgridspec(2, 1, hspace=0.18)
    gravA = outer[1, 0].subgridspec(2, 1, hspace=0.18)
    gravB = outer[1, 1].subgridspec(2, 1, hspace=0.18)

    axA1 = fig.add_subplot(accA[0, 0]); axA2 = fig.add_subplot(accA[1, 0], sharex=axA1)
    axB1 = fig.add_subplot(accB[0, 0]); axB2 = fig.add_subplot(accB[1, 0], sharex=axB1, sharey=axB1)
    axC = fig.add_subplot(outer[0, 2])
    axD1 = fig.add_subplot(gravA[0, 0]); axD2 = fig.add_subplot(gravA[1, 0], sharex=axD1)
    axE1 = fig.add_subplot(gravB[0, 0]); axE2 = fig.add_subplot(gravB[1, 0], sharex=axE1)
    axF = fig.add_subplot(outer[1, 2])
    axG = fig.add_subplot(outer[2, 0])
    axH = fig.add_subplot(outer[2, 1])
    axI = fig.add_subplot(outer[2, 2])

    stable_active_hour = int(np.floor(float(stable_grand_acc.loc[stable_grand_acc["mean_acc_xyz_std"].idxmax(), "hour"])))
    unstable_active_hour = int(np.floor(float(unstable_grand_acc.loc[unstable_grand_acc["mean_acc_xyz_std"].idxmax(), "hour"])))
    unstable_quiet_hour = int(quiet.loc[quiet["subject"] == f1.UNSTABLE_SUBJECT, "quietest_hour"].iloc[0])
    f1.draw_daily_panel = None

    def draw_daily_panel(ax, daily, grand, title, value_col, ylabel, quiet_hour=None, active_hour=None):
        if quiet_hour is not None:
            ax.axvspan(float(quiet_hour), float(quiet_hour) + 1.0, color="#d7efe9", alpha=0.60, zorder=0)
        if active_hour is not None:
            ax.axvspan(float(active_hour), float(active_hour) + 1.0, color="#f5e1cf", alpha=0.55, zorder=0)
        for _, day in daily.groupby("local_date"):
            ax.scatter(day["hour"], day[value_col], color="#c9c9c9", s=8, alpha=0.8, linewidths=0)
        ax.plot(grand["hour"], grand[value_col], color="#202020", lw=2.0)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=8)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_ylabel(ylabel)

    def draw_axis_summary(ax, summary, axes, title, ylabel):
        colors = {"acc_x": "#0b6e69", "acc_y": "#7a5ea6", "acc_z": "#c9792b", "grav_x": "#0b6e69", "grav_y": "#7a5ea6", "grav_z": "#c9792b"}
        for a in axes:
            mean = pd.to_numeric(summary[a], errors="coerce").to_numpy(dtype=float)
            sem = pd.to_numeric(summary[f"{a}_sem"], errors="coerce").to_numpy(dtype=float)
            x = pd.to_numeric(summary["hour"], errors="coerce").to_numpy(dtype=float)
            ax.plot(x, mean, color=colors[a], lw=1.7, label=a)
            ax.fill_between(x, mean - sem, mean + sem, color=colors[a], alpha=0.18, linewidth=0)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("Clock time (hours)")
        ax.set_ylabel(ylabel)
        sig = summary.loc[pd.to_numeric(summary["anova_p"], errors="coerce") < 0.05, "hour"].to_numpy(dtype=float)
        if len(sig):
            ymin, ymax = ax.get_ylim()
            ybar = ymax - 0.04 * (ymax - ymin)
            for h in sig:
                ax.plot([h, h + 0.25], [ybar, ybar], color="black", lw=1.0, solid_capstyle="butt")

    draw_daily_panel(axA1, stable_daily_acc, stable_grand_acc, f"A  {f1.STABLE_SUBJECT}: all days + grand average", "mean_acc_xyz_std", "ACC xyz std", quiet_hour=quiet_hour_s14, active_hour=stable_active_hour)
    draw_daily_panel(axA2, unstable_daily_acc, unstable_grand_acc, f"{f1.UNSTABLE_SUBJECT}: all days + grand average", "mean_acc_xyz_std", "ACC xyz std", quiet_hour=unstable_quiet_hour, active_hour=unstable_active_hour)
    axA2.set_xlabel("Clock time (hours)")

    acc_ylim = float(np.nanmax(np.abs(active_acc[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float))) * 1.08)
    for ax, raw_df, title in [
        (axB1, sleep_acc, f"B  ACC raw, {f1.RAW_EXAMPLE_SUBJECT} sleep"),
        (axB2, active_acc, f"{f1.RAW_EXAMPLE_SUBJECT} walking / running"),
    ]:
        ax.plot(t_raw, raw_df["acc_x"].to_numpy(dtype=float), color="#0b6e69", lw=1.0, label="acc_x")
        ax.plot(t_raw, raw_df["acc_y"].to_numpy(dtype=float), color="#7a5ea6", lw=1.0, label="acc_y")
        ax.plot(t_raw, raw_df["acc_z"].to_numpy(dtype=float), color="#c9792b", lw=1.0, label="acc_z")
        ax.set_title(title, loc="left", fontweight="bold" if ax is axB1 else None, fontsize=10 if ax is axB1 else 9, pad=8)
        ax.set_xlim(0, 10); ax.set_ylim(-acc_ylim, acc_ylim); ax.set_ylabel("ACC - mean")
    axB1.text(0.02, 0.04, f"{f1.RAW_SLEEP_DATE} | {int(f1.RAW_SLEEP_CSV_INDEX)}", transform=axB1.transAxes, ha="left", va="bottom", fontsize=7.5)
    axB2.text(0.02, 0.04, f"{f1.RAW_ACTIVE_DATE} | {f1.RAW_ACTIVE_CSV_INDEX}", transform=axB2.transAxes, ha="left", va="bottom", fontsize=7.5)
    axB1.tick_params(labelbottom=False)
    axB2.set_xlabel("Time within recording (s)")
    axB1.legend(loc="upper right", fontsize=7, frameon=False)

    draw_axis_summary(axC, cohort_acc_summary, ["acc_x", "acc_y", "acc_z"], "C  Cohort ACC axis grand average", "Axis std")
    axC.legend(loc="upper right", fontsize=7, frameon=False)

    draw_daily_panel(axD1, stable_daily_grav, stable_grand_grav, f"D  {f1.STABLE_SUBJECT}: gravity daily instability", "mean_grav_instability", "Gravity instability", quiet_hour=quiet_hour_s14, active_hour=stable_active_hour)
    draw_daily_panel(axD2, unstable_daily_grav, unstable_grand_grav, f"{f1.UNSTABLE_SUBJECT}: gravity daily instability", "mean_grav_instability", "Gravity instability", quiet_hour=unstable_quiet_hour, active_hour=unstable_active_hour)
    axD2.set_xlabel("Clock time (hours)")

    grav_ylim = float(max(
        np.nanmax(np.abs(sleep_grav[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float))),
        np.nanmax(np.abs(active_grav[["grav_x", "grav_y", "grav_z"]].to_numpy(dtype=float))),
    ) * 1.08)
    for ax, raw_df, title, meta in [
        (axE1, sleep_grav, f"E  Gravity raw, {f1.RAW_EXAMPLE_SUBJECT} sleep", f"{f1.RAW_SLEEP_DATE} | {f1.RAW_SLEEP_CSV_INDEX}"),
        (axE2, active_grav, f"{f1.RAW_EXAMPLE_SUBJECT} walking / running", f"{f1.RAW_ACTIVE_DATE} | {f1.RAW_ACTIVE_CSV_INDEX}"),
    ]:
        ax.plot(t_raw, raw_df["grav_x"].to_numpy(dtype=float), color="#0b6e69", lw=1.0, label="grav_x")
        ax.plot(t_raw, raw_df["grav_y"].to_numpy(dtype=float), color="#7a5ea6", lw=1.0, label="grav_y")
        ax.plot(t_raw, raw_df["grav_z"].to_numpy(dtype=float), color="#c9792b", lw=1.0, label="grav_z")
        ax.set_title(title, loc="left", fontweight="bold" if ax is axE1 else None, fontsize=10 if ax is axE1 else 9, pad=8)
        ax.set_xlim(0, 10); ax.set_ylim(-grav_ylim, grav_ylim); ax.set_ylabel("Gravity - mean")
        ax.text(0.02, 0.04, meta, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)
    axE1.tick_params(labelbottom=False)
    axE2.set_xlabel("Time within recording (s)")
    axE1.legend(loc="upper right", fontsize=7, frameon=False)

    draw_axis_summary(axF, cohort_grav_summary, ["grav_x", "grav_y", "grav_z"], "F  Cohort gravity axis grand average", "Axis std")
    axF.legend(loc="upper right", fontsize=7, frameon=False)

    sleep_acc_chunk = g_chunk[["acc_x", "acc_y", "acc_z"]].iloc[:100].to_numpy(dtype=float)
    sleep_dyn_mag = np.linalg.norm(sleep_acc_chunk - np.mean(sleep_acc_chunk, axis=0, keepdims=True), axis=1)
    still = sleep_dyn_mag <= still_thr
    best_start = 0; best_len = 0; cur_start = 0; cur_len = 0
    for i, flag in enumerate(still):
        if flag:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len; best_start = cur_start
        else:
            cur_len = 0
    best_end = best_start + best_len
    axG.plot(t_raw, sleep_dyn_mag, color="black", lw=1.5)
    axG.scatter(t_raw[still], sleep_dyn_mag[still], color="#b7ddd8", s=12, zorder=2, label="below fixed threshold")
    if best_len > 0:
        axG.plot(t_raw[best_start:best_end], sleep_dyn_mag[best_start:best_end], color="#0b6e69", lw=2.6, zorder=3, label="longest still run")
    axG.axhline(still_thr, color="#c9792b", lw=1.2, linestyle="--", label="fixed threshold (0.04 m/s²)")
    axG.set_title("G  ACC longest still-run example", loc="left", fontweight="bold", fontsize=10, pad=8)
    axG.set_xlim(0, 10); axG.set_xlabel("Time within recording (s)"); axG.set_ylabel("Dynamic ACC magnitude")
    axG.text(0.02, 0.96, f"{g_meta['subject']} quiet hour\n{g_meta['local_date']} | {g_meta['csv_index']}\nstill_run_max_fraction_abs = {best_len / len(sleep_dyn_mag):.3f}",
             transform=axG.transAxes, ha="left", va="top", fontsize=7.5,
             bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "black", "lw": 0.5})
    axG.legend(loc="upper right", fontsize=7, frameon=False)

    add_nightly_instability_panel(axH, nightly_inter, f1.INTER_NIGHT_EXAMPLE_SUBJECT, f"H  {f1.INTER_NIGHT_EXAMPLE_SUBJECT}", "#b24c63")
    add_nightly_instability_panel(axI, nightly_inter, SECOND_INTER_SUBJECT, f"I  {SECOND_INTER_SUBJECT}", "#0b6e69")
    axI.set_ylim(axH.get_ylim())

    fig.suptitle("Figure 1. Behavioral definition of nighttime quiescence and inter-night instability metrics", y=0.992, fontweight="bold", fontsize=16)

    out_base = OUTDIR / "Figure1_updated"
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
