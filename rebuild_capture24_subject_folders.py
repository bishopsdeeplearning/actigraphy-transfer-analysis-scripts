from pathlib import Path
import gzip
import shutil


BASE = Path(r"C:\shared\acc")
SRC = BASE / "capture24_rebuild" / "capture24"
DST = BASE / "capture24"


def main() -> None:
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True, exist_ok=True)

    for meta_name in ["metadata.csv", "annotation-label-dictionary.csv"]:
        shutil.copy2(SRC / meta_name, DST / meta_name)

    count = 0
    for gz_path in sorted(SRC.glob("P*.csv.gz")):
        pid = gz_path.name.replace(".csv.gz", "")
        subject_dir = DST / pid
        subject_dir.mkdir(exist_ok=True)
        out_csv = subject_dir / f"{pid}.csv"
        with gzip.open(gz_path, "rb") as fin, open(out_csv, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        count += 1

    print(f"subject_dirs={count}")
    print(f"remaining_gz_in_dst={len(list(DST.glob('P*.csv.gz')))}")


if __name__ == "__main__":
    main()
