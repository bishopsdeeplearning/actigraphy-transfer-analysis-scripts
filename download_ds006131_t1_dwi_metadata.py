from __future__ import annotations

import csv
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


BUCKET_URL = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds006131/"
OUT_ROOT = Path(r"C:\shared\acc\ds006131_T1_DWI_metadata")
LOG_PATH = OUT_ROOT / "download.log"
MANIFEST_PATH = OUT_ROOT / "manifest.csv"
WORKERS = 4
CHUNK_SIZE = 8 * 1024 * 1024

NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
SESSION = requests.Session()
LOG_LOCK = threading.Lock()
COUNTER_LOCK = threading.Lock()
COUNTERS = {"done": 0, "skipped": 0, "bytes": 0}
ROOT_META = {
    ".bidsignore",
    ".gitattributes",
    "CHANGES",
    "README",
    "dataset_description.json",
    "participants.json",
    "participants.tsv",
    "sessions.json",
    "events.json",
}


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    with LOG_LOCK:
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def keep_row(row: dict[str, str | int]) -> bool:
    key = str(row["key"])
    rel = key[len(PREFIX) :] if key.startswith(PREFIX) else key
    parts = Path(rel).parts
    if not parts:
        return False
    if parts[0] in ROOT_META:
        return True
    if parts[0] == "phenotype":
        return True
    if parts[0].startswith("sub-") and len(parts) == 2 and parts[1].endswith("_sessions.tsv"):
        return True
    if parts[0].startswith("sub-") and len(parts) >= 4 and parts[1].startswith("ses-"):
        if parts[2] == "dwi":
            return True
        if parts[2] == "anat" and "T1w" in parts[3]:
            return True
    return False


def list_objects() -> list[dict[str, str | int]]:
    params = {"list-type": "2", "prefix": PREFIX}
    rows: list[dict[str, str | int]] = []
    while True:
        r = SESSION.get(BUCKET_URL, params=params, timeout=120)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        for item in root.findall("s3:Contents", NS):
            key = item.findtext("s3:Key", default="", namespaces=NS)
            size = int(item.findtext("s3:Size", default="0", namespaces=NS))
            etag = item.findtext("s3:ETag", default="", namespaces=NS).strip('"')
            if not key or key.endswith("/"):
                continue
            row = {"key": key, "size": size, "etag": etag}
            if keep_row(row):
                rows.append(row)
        token = root.findtext("s3:NextContinuationToken", default="", namespaces=NS)
        if not token:
            break
        params["continuation-token"] = token
    return rows


def write_manifest(rows: list[dict[str, str | int]]) -> None:
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "size", "etag"])
        writer.writeheader()
        writer.writerows(rows)


def download_one(row: dict[str, str | int]) -> tuple[str, int, str]:
    key = str(row["key"])
    size = int(row["size"])
    rel = key[len(PREFIX) :] if key.startswith(PREFIX) else key
    dest = OUT_ROOT / "ds006131" / Path(rel)
    dest.parent.mkdir(parents=True, exist_ok=True)

    existing = dest.stat().st_size if dest.exists() else 0
    if existing == size:
        with COUNTER_LOCK:
            COUNTERS["done"] += 1
            COUNTERS["skipped"] += 1
        return key, size, "skipped"

    headers = {}
    mode = "wb"
    if 0 < existing < size:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
    else:
        existing = 0

    url = f"{BUCKET_URL}/{urllib.parse.quote(key, safe='/')}"
    with SESSION.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        if headers.get("Range") and r.status_code != 206:
            mode = "wb"
            existing = 0
        with dest.open(mode) as f:
            for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                f.write(chunk)

    final_size = dest.stat().st_size
    if final_size != size:
        raise RuntimeError(f"size mismatch for {key}: expected {size}, got {final_size}")

    with COUNTER_LOCK:
        COUNTERS["done"] += 1
        COUNTERS["bytes"] += max(0, final_size - existing)
        done = COUNTERS["done"]
    if done % 25 == 0:
        log(f"completed {done} files")
    return key, size, "downloaded"


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log("starting ds006131 filtered manifest fetch")
    rows = list_objects()
    write_manifest(rows)
    total_size = sum(int(r["size"]) for r in rows)
    log(f"manifest saved: {len(rows)} files, {total_size / (1024 ** 3):.2f} GiB")

    start = time.time()
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(download_one, row): row for row in rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                key, size, status = future.result()
                if status == "downloaded":
                    log(f"{status}: {key} ({size} bytes)")
            except Exception as e:
                failures.append((str(row["key"]), str(e)))
                log(f"ERROR: {row['key']} :: {e}")

    elapsed = time.time() - start
    log(
        "finished "
        f"done={COUNTERS['done']} skipped={COUNTERS['skipped']} "
        f"new_bytes={COUNTERS['bytes']} elapsed_sec={elapsed:.1f} failures={len(failures)}"
    )
    if failures:
        fail_path = OUT_ROOT / "failures.csv"
        with fail_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "error"])
            writer.writerows(failures)
        log(f"failure list saved to {fail_path}")


if __name__ == "__main__":
    main()
