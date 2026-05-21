import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


SOURCE_DIR = Path(r"C:\shared\acc\nhanes_pax_summary")
OUTPUT_DIR = Path(r"C:\shared\acc\nhanes_pax_extracted")
CHUNK_SIZE = 250_000


def decode_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].map(
                lambda value: value.decode("utf-8", errors="replace").strip()
                if isinstance(value, (bytes, bytearray))
                else value
            )
    return df


def extract_file(path: Path) -> dict:
    parquet_path = OUTPUT_DIR / f"{path.stem}.parquet"
    writer = None
    row_count = 0
    summary = {
        "source_file": path.name,
        "source_size_bytes": path.stat().st_size,
        "parquet_file": parquet_path.name,
        "rows": 0,
        "columns": [],
        "sample_rows": [],
    }

    reader = pd.read_sas(path, format="xport", chunksize=CHUNK_SIZE, encoding=None)

    for chunk_index, chunk in enumerate(reader):
        chunk = decode_object_columns(chunk)

        if chunk_index == 0:
            summary["columns"] = list(chunk.columns)
            summary["sample_rows"] = chunk.head(3).to_dict(orient="records")

        row_count += len(chunk)
        table = pa.Table.from_pandas(chunk, preserve_index=False)

        if writer is None:
            writer = pq.ParquetWriter(parquet_path, table.schema, compression="snappy")

        writer.write_table(table)

    if writer is not None:
        writer.close()

    summary["rows"] = row_count
    summary["parquet_size_bytes"] = parquet_path.stat().st_size
    return summary


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []

    for path in sorted(SOURCE_DIR.glob("*.xpt")):
        print(f"Extracting {path.name}...")
        summaries.append(extract_file(path))

    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
