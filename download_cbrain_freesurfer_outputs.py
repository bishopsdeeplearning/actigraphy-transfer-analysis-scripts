from pathlib import Path
import stat

import paramiko


BASE = Path(r"C:\shared\acc")
CRED = BASE / "CBRAIN_credentials.txt"
OUT = BASE / "ds006131_T1_DWI_metadata" / "freesurfer_cbrain"
HOST = "ace-cbrain-1.cbrain.mcgill.ca"
PORT = 7500


def read_credentials() -> tuple[str, str]:
    text = CRED.read_text(encoding="utf-8").strip()
    user, pw = text.split(":", 1)
    return user.strip(), pw.strip()


def is_dir(attrs: paramiko.SFTPAttributes) -> bool:
    return stat.S_ISDIR(attrs.st_mode)


def download_tree(sftp: paramiko.SFTPClient, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    for entry in sftp.listdir_attr(remote_dir):
        remote_path = f"{remote_dir}/{entry.filename}"
        local_path = local_dir / entry.filename
        if is_dir(entry):
            download_tree(sftp, remote_path, local_path)
        else:
            if local_path.exists() and local_path.stat().st_size == entry.st_size:
                continue
            print(f"Downloading {remote_path}")
            sftp.get(remote_path, str(local_path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    user, pw = read_credentials()
    transport = paramiko.Transport((HOST, PORT))
    transport.connect(username=user, password=pw)
    sftp = paramiko.SFTPClient.from_transport(transport)
    try:
        top = sorted(sftp.listdir_attr("."), key=lambda e: e.filename.lower())
        subject_dirs = [e.filename for e in top if is_dir(e) and e.filename.startswith("sub-")]
        print(f"Found {len(subject_dirs)} subject directories")
        for idx, folder in enumerate(subject_dirs, start=1):
            print(f"[{idx}/{len(subject_dirs)}] {folder}")
            download_tree(sftp, folder, OUT / folder)
    finally:
        sftp.close()
        transport.close()


if __name__ == "__main__":
    main()
