from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


DATASET_ROOT = Path(r"C:\shared\acc\ds006131_T1_DWI_metadata\ds006131")
OUTPUT_ROOT = Path(r"C:\shared\acc\ds006131_T1_DWI_metadata\freesurfer")
LICENSE_PATH = Path(r"C:\shared\acc\license.txt")
LOG_PATH = OUTPUT_ROOT / "fastsurfer_run.log"
IMAGE = "deepmi/fastsurfer:latest"


def log(message: str) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def win_to_docker(path: Path) -> str:
    return path.resolve().as_posix()


def choose_t1_files() -> list[Path]:
    paths = []
    for p in sorted(DATASET_ROOT.rglob("*_T1w.nii.gz")):
        if "rec-norm" in p.name:
            continue
        paths.append(p)
    return paths


def subject_done(sid: str) -> bool:
    subj_dir = OUTPUT_ROOT / sid
    return (subj_dir / "stats" / "aseg.stats").exists() and (subj_dir / "surf" / "lh.pial").exists()


def run_subject(t1_path: Path) -> None:
    sid = t1_path.parts[-4]
    if subject_done(sid):
        log(f"skip completed: {sid}")
        return

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--user",
        "0:0",
        "-v",
        f"{win_to_docker(DATASET_ROOT)}:/data",
        "-v",
        f"{win_to_docker(OUTPUT_ROOT)}:/output",
        "-v",
        f"{win_to_docker(LICENSE_PATH)}:/fs_license/license.txt",
        IMAGE,
        "--fs_license",
        "/fs_license/license.txt",
        "--t1",
        f"/data/{t1_path.relative_to(DATASET_ROOT).as_posix()}",
        "--sid",
        sid,
        "--sd",
        "/output",
        "--device",
        "cuda",
        "--threads",
        "4",
        "--3T",
        "--allow_root",
    ]

    log(f"start subject: {sid}")
    log("cmd: " + " ".join(cmd))
    start = time.time()
    result = subprocess.run(cmd, cwd=str(DATASET_ROOT))
    elapsed = time.time() - start
    if result.returncode != 0:
        raise RuntimeError(f"FastSurfer failed for {sid} with exit code {result.returncode}")
    log(f"finished subject: {sid} elapsed_sec={elapsed:.1f}")


def main() -> None:
    if not LICENSE_PATH.exists():
        raise FileNotFoundError(LICENSE_PATH)

    t1s = choose_t1_files()
    log(f"found {len(t1s)} raw T1w inputs")
    for t1 in t1s:
        run_subject(t1)
    log("all subjects complete")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        log(f"ERROR: {exc}")
        sys.exit(1)
