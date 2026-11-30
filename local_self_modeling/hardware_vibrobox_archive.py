"""Fetch the named members of the pinned public VibroBox archive."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import run
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
from zlib import crc32

from .evidence import check_replay


def verify_member(data, entry, name):
    check_replay(len(data), entry["bytes"], f"{name} member length")
    check_replay(crc32(data), entry["crc32"], f"{name} member CRC")


def fetch_members(directory, archive, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    url = (f"https://data.mendeley.com/public-files/datasets/{archive['dataset_id']}"
           f"/files/{archive['id']}/file_downloaded")

    def fetch_range(lo, hi):
        size = hi - lo
        result = run(["curl", "-fLsS", "--retry", "2", "--max-time", "150", "--max-filesize", str(size),
                      "--range", f"{lo}-{hi - 1}", url], check=True, capture_output=True).stdout
        check_replay(len(result), size, "archive response length")
        return result

    tail_start = archive["bytes"] - archive["tail_bytes"]
    tail = fetch_range(tail_start, archive["bytes"])
    check_replay(sha256(tail).hexdigest(), archive["tail_sha256"], "source archive directory fingerprint")

    def fetch(name, entry):
        destination = directory / name
        if destination.exists():
            verify_member(destination.read_bytes(), entry, name)
            return
        # Read the known ZIP directory and only the compressed body of the requested member.
        start, end = entry["start"], entry["end"]
        body = fetch_range(start, min(end, tail_start)) if start < tail_start else b""
        if end > tail_start:
            body += tail[max(0, start - tail_start):end - tail_start]
        with NamedTemporaryFile(dir=directory) as staged_zip:
            staged_zip.seek(tail_start)
            staged_zip.write(tail)
            staged_zip.seek(start)
            staged_zip.write(body)
            staged_zip.flush()
            with ZipFile(staged_zip) as zipped:
                info = zipped.getinfo(name)
                check_replay(info.header_offset, start, "registered member offset")
                check_replay(info.CRC, entry["crc32"], "registered directory CRC")
                with zipped.open(info) as source:
                    data = source.read(entry["bytes"] + 1)
        verify_member(data, entry, name)
        with NamedTemporaryFile(dir=directory, delete=False) as out:
            pending = Path(out.name)
            try:
                out.write(data)
                out.close()
                pending.replace(destination)
            finally:
                pending.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=5) as workers:
        list(workers.map(lambda name: fetch(name, manifest[name]), manifest))
