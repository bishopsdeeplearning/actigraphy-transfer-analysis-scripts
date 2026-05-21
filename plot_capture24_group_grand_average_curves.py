from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(r"C:\shared\acc")
DATA = BASE / "capture24_parquet"
OUT_DIR = BASE / "capture24_group_grand_average"
OUT_DIR.mkdir(exist_ok=True)

AGE_SPLIT = {
    "18-29": "younger",
    "30-37": "younger",
    "38-52": "older",
    "53+": "older",
}


def aggregate_subject(path: Path, sums_vm: np.ndarray, sums_enmo: np.ndarray, counts: np.ndarray) -> None:
    df = pd.read_parquet(path, columns=["time", "x", "y", "z"])
    minute = (df["time"].dt.hour * 60 + df["time"].dt.minute).to_numpy(dtype=np.int32, copy=False)
    x = df["x"].to_numpy(dtype=np.float32, copy=False)
    y = df["y"].to_numpy(dtype=np.float32, copy=False)
    z = df["z"].to_numpy(dtype=np.float32, copy=False)
    vm = np.sqrt(x * x + y * y + z * z, dtype=np.float32)
    enmo = np.maximum(vm - 1.0, 0.0)
    np.add.at(sums_vm, minute, vm)
    np.add.at(sums_enmo, minute, enmo)
    np.add.at(counts, minute, 1)


def empty_accumulator() -> dict:
    return {
        "sums_vm": np.zeros(1440, dtype=np.float64),
        "sums_enmo": np.zeros(1440, dtype=np.float64),
        "counts": np.zeros(1440, dtype=np.int64),
        "subjects": 0,
    }


def main() -> None:
    meta = pd.read_csv(DATA / "metadata.csv")
    meta["age_split"] = meta["age"].map(AGE_SPLIT)
    meta["sex_group"] = meta["sex"].map({"F": "female", "M": "male"})
    meta = meta.set_index("pid")

    acc = {
        "female": empty_accumulator(),
        "male": empty_accumulator(),
        "younger": empty_accumulator(),
        "older": empty_accumulator(),
    }

    parquet_files = sorted(DATA.glob("P*.parquet"))
    for idx, path in enumerate(parquet_files, start=1):
        pid = path.stem
        if pid not in meta.index:
            continue
        print(f"[{idx}/{len(parquet_files)}] {path.name}")
        sex_group = meta.at[pid, "sex_group"]
        age_group = meta.at[pid, "age_split"]
        for group in [sex_group, age_group]:
            if pd.isna(group):
                continue
            aggregate_subject(path, acc[group]["sums_vm"], acc[group]["sums_enmo"], acc[group]["counts"])
            acc[group]["subjects"] += 1

    rows = []
    for group, d in acc.items():
        mean_vm = np.divide(d["sums_vm"], d["counts"], out=np.full(1440, np.nan), where=d["counts"] > 0)
        mean_enmo = np.divide(d["sums_enmo"], d["counts"], out=np.full(1440, np.nan), where=d["counts"] > 0)
        rows.append(
            pd.DataFrame(
                {
                    "group": group,
                    "n_subjects": d["subjects"],
                    "minute_of_day": np.arange(1440, dtype=np.int32),
                    "clock_time": [f"{m // 60:02d}:{m % 60:02d}" for m in range(1440)],
                    "grand_mean_vm": mean_vm,
                    "grand_mean_enmo": mean_enmo,
                    "n_samples": d["counts"],
                }
            )
        )

    curves = pd.concat(rows, ignore_index=True)
    curves.to_csv(OUT_DIR / "capture24_group_grand_average_curves.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    colors = {"female": "#d1495b", "male": "#00798c", "younger": "#edae49", "older": "#30638e"}
    labels = {
        "female": f"Female (n={acc['female']['subjects']})",
        "male": f"Male (n={acc['male']['subjects']})",
        "younger": f"Younger (18-37, n={acc['younger']['subjects']})",
        "older": f"Older (38+, n={acc['older']['subjects']})",
    }

    for group in ["female", "male"]:
        sub = curves[curves["group"] == group]
        axes[0].plot(sub["minute_of_day"], sub["grand_mean_enmo"], color=colors[group], linewidth=2.2, label=labels[group])
    axes[0].set_title("CAPTURE-24 Grand Average 24-Hour Curves by Sex")
    axes[0].set_ylabel("Grand mean ENMO-like magnitude")
    axes[0].legend(frameon=False)

    for group in ["younger", "older"]:
        sub = curves[curves["group"] == group]
        axes[1].plot(sub["minute_of_day"], sub["grand_mean_enmo"], color=colors[group], linewidth=2.2, label=labels[group])
    axes[1].set_title("CAPTURE-24 Grand Average 24-Hour Curves by Age Split")
    axes[1].set_ylabel("Grand mean ENMO-like magnitude")
    axes[1].set_xlabel("Clock time")
    axes[1].legend(frameon=False)

    ticks = np.arange(0, 1441, 180)
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels([f"{t // 60:02d}:00" for t in ticks[:-1]] + ["24:00"])
    axes[1].set_xlim(0, 1439)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "capture24_group_grand_average_curves.png", dpi=180)
    plt.close(fig)

    print(f"Saved: {OUT_DIR / 'capture24_group_grand_average_curves.csv'}")
    print(f"Saved: {OUT_DIR / 'capture24_group_grand_average_curves.png'}")


if __name__ == "__main__":
    main()
