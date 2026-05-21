from pathlib import Path

import paramiko


BASE = Path(r"C:\shared\acc")
CRED_PATH = BASE / "CBRAIN_credentials.txt"
SRC_DIR = BASE / "ds006131_T1_DWI_metadata" / "all_raw_T1w_flat"
HOST = "ace-cbrain-1.cbrain.mcgill.ca"
PORT = 7500
REMOTE_DIR = "ds006131_t1w_raw"


def read_credentials() -> tuple[str, str]:
    text = CRED_PATH.read_text(encoding="utf-8").strip()
    user, password = text.split(":", 1)
    return user.strip(), password.strip()


def ensure_dir(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    try:
        sftp.chdir(remote_dir)
    except OSError:
        sftp.mkdir(remote_dir)
        sftp.chdir(remote_dir)


def main() -> None:
    user, password = read_credentials()
    files = sorted(SRC_DIR.glob("*.nii.gz"))
    if not files:
        raise SystemExit(f"No .nii.gz files found in {SRC_DIR}")

    transport = paramiko.Transport((HOST, PORT))
    transport.connect(username=user, password=password)
    sftp = paramiko.SFTPClient.from_transport(transport)
    try:
        start_dir = sftp.getcwd() or "."
        ensure_dir(sftp, REMOTE_DIR)
        uploaded = 0
        for path in files:
            remote_name = path.name
            print(f"Uploading {remote_name}")
            sftp.put(str(path), remote_name)
            uploaded += 1
        print(f"Uploaded {uploaded} files to {REMOTE_DIR} on {HOST}")
        print(f"Initial remote directory was: {start_dir}")
    finally:
        sftp.close()
        transport.close()


if __name__ == "__main__":
    main()
