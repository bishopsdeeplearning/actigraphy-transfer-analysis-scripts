from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel.freesurfer.io as fsio
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


BASE = Path(r"C:\shared\smartwatch_data")
RESULTS2 = BASE / "results2"
OUTDIR = RESULTS2 / "neuroimage_reports_submission"
OUTDIR.mkdir(parents=True, exist_ok=True)
FSAVG = BASE / "t1s" / "fsaverage5"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.2,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

VMIN = -0.7
VMAX = 0.7
FACE_STEP = 1


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    good = np.isfinite(pvals)
    out = np.full(len(pvals), np.nan, dtype=float)
    if good.sum() == 0:
        return out
    pv = pvals[good]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    tmp = np.empty_like(q)
    tmp[order] = q
    out[np.where(good)[0]] = tmp
    return out


def corr_stats(df: pd.DataFrame, x: str, y: str) -> tuple[int, float, float]:
    sub = df[[x, y]].dropna()
    if len(sub) < 3 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
        return len(sub), np.nan, np.nan
    r, p = pearsonr(sub[x], sub[y])
    return len(sub), float(r), float(p)


def build_global_corr_table(
    predictors: list[dict],
    global_df: pd.DataFrame,
    ycols: list[str],
) -> pd.DataFrame:
    rows = []
    for pred in predictors:
        merged = pred["df"].merge(global_df[["subject"] + ycols], on="subject", how="inner")
        ps = []
        rs = []
        ns = []
        for y in ycols:
            n, r, p = corr_stats(merged, pred["xcol"], y)
            ns.append(n)
            rs.append(r)
            ps.append(p)
        qs = bh_fdr(np.asarray(ps, dtype=float))
        for y, n, r, p, q in zip(ycols, ns, rs, ps, qs):
            rows.append(
                {
                    "predictor": pred["label"],
                    "family": pred.get("family", ""),
                    "target": y,
                    "n": n,
                    "r": r,
                    "p": p,
                    "q": q,
                }
            )
    return pd.DataFrame(rows)


def build_profile_from_subject(
    subject_df: pd.DataFrame,
    xcol: str,
    brain_df: pd.DataFrame,
    brain_cols: list[str],
    label: str,
) -> pd.DataFrame:
    merged = subject_df[["subject", xcol]].merge(brain_df[["subject"] + brain_cols], on="subject", how="inner")
    rows = []
    for col in brain_cols:
        n, r, p = corr_stats(merged, xcol, col)
        rows.append({"predictor": label, "brain_feature": col, "n": n, "r": r, "p": p})
    out = pd.DataFrame(rows)
    out["q"] = bh_fdr(out["p"].to_numpy(dtype=float))
    return out


def build_surface(hemi: str):
    surf_path = FSAVG / "surf" / f"{hemi}.inflated"
    annot_path = FSAVG / "label" / f"{hemi}.aparc.annot"
    coords, faces = fsio.read_geometry(str(surf_path))
    labels, _, names = fsio.read_annot(str(annot_path), orig_ids=False)
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]
    return coords, faces, labels, names


LH_SURF = build_surface("lh")
RH_SURF = build_surface("rh")


def roi_vertices(labels: np.ndarray, names: list[str], roi_name: str) -> np.ndarray:
    try:
        idx = names.index(roi_name)
    except ValueError:
        return np.array([], dtype=int)
    return np.where(labels == idx)[0]


def vertex_map(hemi_data, roi_map: dict[str, float]) -> np.ndarray:
    _, _, labels, names = hemi_data
    vals = np.full(len(labels), np.nan, dtype=float)
    for roi, rval in roi_map.items():
        verts = roi_vertices(labels, names, roi)
        if len(verts):
            vals[verts] = rval
    return vals


def face_values(vertex_vals: np.ndarray, vertex_labels: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fv = np.full(len(faces), np.nan, dtype=float)
    face_labels = vertex_labels[faces]
    for i in range(len(faces)):
        labs = face_labels[i]
        labs = labs[labs >= 0]
        if len(labs) == 0:
            continue
        vals, counts = np.unique(labs, return_counts=True)
        maj = vals[np.argmax(counts)]
        verts = vertex_vals[vertex_labels == maj]
        if np.isfinite(verts).any():
            fv[i] = verts[np.isfinite(verts)][0]
    return fv


def draw_surface(ax, hemi_data, roi_map: dict[str, float], azim: float, elev: float, title: str, zoom: float = 0.82):
    coords, faces, labels, _ = hemi_data
    vertex_vals = vertex_map(hemi_data, roi_map)
    faces2 = faces[::FACE_STEP]
    fv = face_values(vertex_vals, labels, faces2)
    polys = coords[faces2]
    norm = Normalize(vmin=VMIN, vmax=VMAX, clip=True)
    cmap = mpl.colormaps["coolwarm"]
    colors = cmap(norm(np.nan_to_num(fv, nan=0.0)))
    colors[~np.isfinite(fv)] = np.array([0.92, 0.92, 0.92, 1.0])
    coll = Poly3DCollection(polys, facecolors=colors, edgecolors="none", linewidths=0, antialiaseds=False)
    ax.add_collection3d(coll)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    centers = (mins + maxs) / 2
    max_range = (maxs - mins).max() / 2 * zoom
    ax.set_xlim(centers[0] - max_range, centers[0] + max_range)
    ax.set_ylim(centers[1] - max_range, centers[1] + max_range)
    ax.set_zlim(centers[2] - max_range, centers[2] + max_range)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, loc="left", pad=6, fontweight="bold")


def add_shared_colorbar(fig, anchor_ax, label: str = "r"):
    pos = anchor_ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.006, pos.y0, 0.010, pos.height])
    sm = mpl.cm.ScalarMappable(norm=Normalize(vmin=VMIN, vmax=VMAX), cmap="coolwarm")
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)


def profile_to_aparc_surface_map(profile_df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    lh_map, rh_map = {}, {}
    sub = profile_df[pd.to_numeric(profile_df["q"], errors="coerce") < 0.05].copy()
    for _, row in sub.iterrows():
        parts = str(row["brain_feature"]).split("__")
        if len(parts) < 3:
            continue
        hemi = parts[0][:2]
        roi = parts[1]
        if hemi == "lh":
            lh_map[roi] = float(row["r"])
        elif hemi == "rh":
            rh_map[roi] = float(row["r"])
    return lh_map, rh_map


def dkt_profile_to_aparc_surface_map(profile_df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    lh_map, rh_map = {}, {}
    sub = profile_df[pd.to_numeric(profile_df["q"], errors="coerce") < 0.05].copy()
    for _, row in sub.iterrows():
        parts = str(row["brain_feature"]).split("__")
        if len(parts) < 3:
            continue
        hemi = parts[0][:2]
        roi = parts[1]
        if hemi == "lh":
            lh_map[roi] = float(row["r"])
        elif hemi == "rh":
            rh_map[roi] = float(row["r"])
    return lh_map, rh_map


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    sd = np.nanstd(x, ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(x)
    return (x - np.nanmean(x)) / sd


def add_overlay_regression_scatter(
    ax,
    datasets: list[dict],
    title: str,
    xlabel: str = "Predictor (z-score)",
    ylabel: str = "ROI value (z-score)",
):
    stats_lines = []
    for ds in datasets:
        sub = ds["df"][[ds["x"], ds["y"]]].dropna().copy()
        if len(sub) < 3:
            continue
        xx = zscore(sub[ds["x"]].to_numpy(dtype=float))
        yy = zscore(sub[ds["y"]].to_numpy(dtype=float))
        ax.scatter(xx, yy, s=22, alpha=0.65, color=ds["color"], edgecolor="none")
        if len(xx) >= 2 and np.nanstd(xx) > 0:
            m, b = np.polyfit(xx, yy, 1)
            xr = np.linspace(xx.min(), xx.max(), 100)
            ax.plot(xr, m * xr + b, color=ds["color"], lw=1.8, label=ds["label"])
        stats_lines.append(f"{ds['label']}: r={ds['r']:.2f}, q={ds['q']:.2g}")
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.axvline(0, color="#cccccc", lw=0.8)
    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin
    ax.set_ylim(ymin - 0.08 * yr, ymax + 0.16 * yr)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.text(
        0.02,
        0.98,
        "\n".join(stats_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "black", "lw": 0.6},
    )
    ax.grid(False)


def add_grouped_barplot(ax, plot_df: pd.DataFrame, title: str, ylabel: str, ylim=None):
    predictors = list(plot_df["predictor"].unique())
    groups = list(plot_df["group"].unique())
    x = np.arange(len(groups))
    width = 0.8 / max(1, len(predictors))
    for i, pred in enumerate(predictors):
        sub = plot_df[plot_df["predictor"] == pred].set_index("group").loc[groups].reset_index()
        ax.bar(x + (i - (len(predictors) - 1) / 2) * width, sub["value"], width=width, label=pred, color=sub["color"])
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        y0, y1 = ylim
        pad = 0.08 * (y1 - y0)
        ax.set_ylim(y0, y1 + pad)
    else:
        ymax = float(plot_df["value"].max()) if len(plot_df) else 1.0
        ax.set_ylim(0, ymax * 1.18 + 1e-6)
    ax.legend(frameon=False, fontsize=7, loc="best")
    ax.grid(False)
