from pathlib import Path

import pandas as pd


FILES = [
    "DEMO_G.xpt",
    "DEMO_H.xpt",
    "DPQ_G.xpt",
    "DPQ_H.xpt",
    "SLQ_G.xpt",
    "SLQ_H.xpt",
    "BMX_G.xpt",
    "BMX_H.xpt",
    "BPX_G.xpt",
    "BPX_H.xpt",
    "DIQ_G.xpt",
    "DIQ_H.xpt",
]

RAW_DIR = Path(r"C:\shared\acc\nhanes_metadata")
PARQUET_DIR = Path(r"C:\shared\acc\nhanes_metadata_extracted")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        raw_path = RAW_DIR / filename
        if not raw_path.exists():
            print(f"Missing {raw_path}")
            continue

        parquet_path = PARQUET_DIR / f"{raw_path.stem}.parquet"
        print(f"Extracting {raw_path.name}")
        df = pd.read_sas(raw_path, format="xport")
        df.to_parquet(parquet_path, index=False)
        print(f"Wrote {parquet_path}")


if __name__ == "__main__":
    main()
