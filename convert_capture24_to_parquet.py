from pathlib import Path
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


BASE = Path(r"C:\shared\acc")
SRC = BASE / "capture24"
OUT = BASE / "capture24_parquet"
OUT.mkdir(exist_ok=True)

CHUNKSIZE = 1_000_000


def convert_subject(csv_path: Path, out_path: Path) -> dict:
    writer = None
    n_rows = 0
    start = time.time()
    try:
        dtypes = {
            "time": "string",
            "x": "float32",
            "y": "float32",
            "z": "float32",
            "annotation": "string",
        }
        for chunk in pd.read_csv(csv_path, dtype=dtypes, chunksize=CHUNKSIZE):
            chunk["time"] = pd.to_datetime(chunk["time"], errors="coerce")
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(
                    out_path,
                    table.schema,
                    compression="zstd",
                    use_dictionary=["annotation"],
                )
            writer.write_table(table)
            n_rows += len(chunk)
    finally:
        if writer is not None:
            writer.close()

    elapsed = time.time() - start
    return {
        "pid": csv_path.stem,
        "csv_path": str(csv_path),
        "parquet_path": str(out_path),
        "n_rows": n_rows,
        "csv_bytes": csv_path.stat().st_size,
        "parquet_bytes": out_path.stat().st_size if out_path.exists() else 0,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    records = []
    subjects = sorted([p for p in SRC.iterdir() if p.is_dir() and p.name.startswith("P")])

    for idx, subdir in enumerate(subjects, start=1):
        csv_path = subdir / f"{subdir.name}.csv"
        out_path = OUT / f"{subdir.name}.parquet"
        if not csv_path.exists():
            print(f"[{idx}/{len(subjects)}] missing {csv_path.name}, skipping")
            continue
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"[{idx}/{len(subjects)}] {subdir.name} already converted, skipping")
            records.append(
                {
                    "pid": subdir.name,
                    "csv_path": str(csv_path),
                    "parquet_path": str(out_path),
                    "n_rows": pd.NA,
                    "csv_bytes": csv_path.stat().st_size,
                    "parquet_bytes": out_path.stat().st_size,
                    "elapsed_sec": pd.NA,
                }
            )
            continue
        print(f"[{idx}/{len(subjects)}] {subdir.name}")
        rec = convert_subject(csv_path, out_path)
        records.append(rec)

    manifest = pd.DataFrame(records)
    manifest.to_csv(OUT / "capture24_parquet_manifest.csv", index=False)

    if (SRC / "metadata.csv").exists():
        pd.read_csv(SRC / "metadata.csv").to_csv(OUT / "metadata.csv", index=False)
    if (SRC / "annotation-label-dictionary.csv").exists():
        pd.read_csv(SRC / "annotation-label-dictionary.csv").to_csv(
            OUT / "annotation-label-dictionary.csv", index=False
        )

    print(f"Saved: {OUT}")
    print(f"Subjects converted: {len(records)}")
    if len(records):
        print(manifest[["pid", "n_rows", "csv_bytes", "parquet_bytes", "elapsed_sec"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
