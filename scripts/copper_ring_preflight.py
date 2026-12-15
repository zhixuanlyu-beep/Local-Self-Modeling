"""Structural audit and deterministic blind development packet, without fitting."""
import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

from PIL import Image

MD5 = "61029a290d4512382cd6a11e53def18a"
TYPES = {"rs_front", "ft", "ft_tool", "x", "x_ref"}
CONDITIONS = {"0"} | {f"{axis}{step:+d}" for axis in "xy" for step in (-3, -2, -1, 1, 2, 3)}
NAME = re.compile(
    r"(rs_front|ft_tool|ft|x_ref|x)_([1-4])_([^_]+)_(\d+)_JointImpedance_"
    r"(\d{4}-\d{2}-\d{2}_\d{2}\.\d{2}\.\d{2})\.(csv|jpg)"
)
SALT = "LSM-copper-ring-dev-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(archive, packet=None):
    with archive.open("rb") as f:
        require(hashlib.file_digest(f, "md5").hexdigest() == MD5, "published MD5 mismatch")
    with archive.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    trials, duplicates, dimensions = defaultdict(dict), defaultdict(list), Counter()
    slots, cells = Counter(), Counter()
    with ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            path = PurePosixPath(member.filename)
            match = NAME.fullmatch(path.name)
            require(match is not None and len(path.parts) == 4, f"invalid member: {path}")
            kind, slot, offset, serial, timestamp, ext = match.groups()
            require(path.parts[:3] == ("kd-feb4", slot, offset)
                    and offset in CONDITIONS and ext == ("jpg" if kind == "rs_front" else "csv"),
                    f"inconsistent member: {path}")
            identifier = (slot, offset, serial, timestamp)
            require(kind not in trials[identifier], f"duplicate modality: {path}")
            trials[identifier][kind] = member
        require(len(trials) == 300, "expected 300 trials")
        require(len({key[-1] for key in trials}) == len(trials), "timestamps are not unique")
        for key, files in sorted(trials.items()):
            require(set(files) == TYPES, f"incomplete trial: {key}")
            slots[key[0]] += 1
            cells[key[:2]] += 1
            jpeg = z.read(files["rs_front"])
            with Image.open(BytesIO(jpeg)) as image:
                image.verify()
            with Image.open(BytesIO(jpeg)) as image:
                image.load()
                dimensions[f"{image.width}x{image.height}"] += 1
            duplicates[digest(jpeg)].append(key)
        require(z.testzip() is None, "ZIP CRC failure")
        require(len(cells) == 52, "missing slot and offset cell")
        packet_size = 0
        if packet is not None:
            packet.mkdir(parents=True, exist_ok=False)
            representatives = {}
            for key in sorted(trials, key=lambda item: digest(repr((SALT, item)).encode())):
                if key[0] in ("1", "2"):
                    representatives.setdefault(key[:2], key)
            mapping = {}
            for i, key in enumerate(sorted(representatives.values(), key=lambda k: digest(repr(("order", SALT, k)).encode())), 1):
                label = f"image-{i:02}"
                data = z.read(trials[key]["rs_front"])
                # Re-encode pixels without EXIF, timestamps, or other original metadata.
                with Image.open(BytesIO(data)) as img:
                    img.convert("RGB").save(packet / f"{label}.png")
                mapping[label] = key
            packet.with_name(packet.name + ".scorer-hidden-key.json").write_text(
                json.dumps(mapping, sort_keys=True, indent=2) + "\n")
            packet_size = len(mapping)
    duplicate_groups = [keys for keys in duplicates.values() if len(keys) > 1]
    return {
        "archive_md5": MD5, "archive_sha256": sha, "trials": len(trials),
        "slot_counts": dict(sorted(slots.items())), "cell_count": len(cells),
        "cell_count_range": [min(cells.values()), max(cells.values())],
        "cell_size_distribution": dict(sorted(Counter(cells.values()).items())),
        "jpeg_dimensions": dict(sorted(dimensions.items())),
        "duplicate_jpeg_groups": len(duplicate_groups),
        "duplicate_jpeg_cross_split_groups": sum(
            len({key[0] in ("1", "2") for key in keys}) > 1 for keys in duplicate_groups),
        "development_packet_size": packet_size,
        "labels_opened": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--packet", type=Path, help="new directory, development images only")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.packet), indent=2, sort_keys=True))
