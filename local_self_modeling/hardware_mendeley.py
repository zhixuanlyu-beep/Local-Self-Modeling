"""Read pinned Mendeley inputs from the publisher or an explicit local copy."""

from hashlib import file_digest
import os
from pathlib import Path
from shutil import copyfile
from subprocess import run
from tempfile import NamedTemporaryFile

from .evidence import check_replay


def local_source(dataset_id, filename):
    root = os.environ.get("LSM_MENDELEY_DIR")
    if not root:
        return None
    path = Path(root) / dataset_id / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing original Mendeley input: {path} (offline mode)")
    return path


def download(dataset_id, file_id, size, *, offset=None, output=None):
    """Limit each download and report the final HTTP status without logging redirect URLs."""
    url = f"https://data.mendeley.com/public-files/datasets/{dataset_id}/files/{file_id}/file_downloaded"
    command = ["curl", "-fLsS", "--retry", "2", "--max-time", "150", "--max-filesize", str(size),
               "--write-out", "%{stderr}%{http_code}"]
    if offset is not None:
        command.extend(["--range", f"{offset}-{offset + size - 1}"])
    if output is not None:
        command.extend(["--output", str(output)])
    result = run([*command, url], capture_output=True)
    status = result.stderr[-3:]
    expected = b"200" if offset is None else b"206"
    if result.returncode or status != expected:
        code = status.decode("ascii") if status.isdigit() else "unknown"
        raise RuntimeError(
            f"Mendeley {dataset_id}/{file_id}: HTTP {code} (expected {expected.decode()}), "
            f"curl exit {result.returncode}. Supply the original files via LSM_MENDELEY_DIR "
            "as described in docs/HARDWARE_INPUTS.md."
        )
    return result.stdout


def verify_digest(path, entry):
    check_replay(path.stat().st_size, entry["size"], f"{path.name} original file size")
    with path.open("rb") as stream:
        check_replay(file_digest(stream, "sha256").hexdigest(), entry["sha256"], f"{path.name} original fingerprint")


def fetch_file(directory, entry, dataset_id="v43hmbwxpm"):
    path = directory / entry["filename"]
    if path.exists():
        verify_digest(path, entry)
        return
    source = local_source(dataset_id, entry["filename"])
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        staging = Path(stream.name)
    try:
        if source is None:
            download(dataset_id, entry["id"], entry["size"], output=staging)
        else:
            check_replay(source.stat().st_size, entry["size"], f"{path.name} source size")
            copyfile(source, staging)
        verify_digest(staging, entry)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
