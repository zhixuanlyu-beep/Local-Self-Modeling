"""Fetch named members of the pinned VibroBox or BLDC archive."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
from zlib import crc32

from .evidence import check_replay
from .hardware_mendeley import download, local_source


def verify_member(data, entry, name):
    check_replay(len(data), entry["bytes"], f"{name} member length")
    check_replay(crc32(data), entry["crc32"], f"{name} member CRC")
    if "sha256" in entry:
        check_replay(sha256(data).hexdigest(), entry["sha256"], f"{name} member fingerprint")


def fetch_members(directory, archive, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    source = local_source(archive["dataset_id"], archive["id"] + ".zip")
    if source is not None:
        check_replay(source.stat().st_size, archive["bytes"], "source archive length")
        if "sha256" in archive:
            with source.open("rb") as stream:
                check_replay(file_digest(stream, "sha256").hexdigest(), archive["sha256"], "source archive fingerprint")

    def fetch_range(lo, hi):
        size = hi - lo
        if source is None:
            result = download(archive["dataset_id"], archive["id"], size, offset=lo)
        else:
            with source.open("rb") as stream:
                stream.seek(lo)
                result = stream.read(size)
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
                with zipped.open(info) as member:
                    data = member.read(entry["bytes"] + 1)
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
