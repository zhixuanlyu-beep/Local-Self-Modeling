"""Network-free input checks for the hardware replay commands."""

from hashlib import sha256
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from local_self_modeling.evidence import EvidenceError
from local_self_modeling.hardware_mendeley import download, fetch_file
from local_self_modeling.hardware_vibrobox_archive import fetch_members


class HardwareInputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.out = root / "output"
        self.out.mkdir()
        self.source = root / "inputs" / "example"
        self.source.mkdir(parents=True)
        self.env = patch.dict("os.environ", {"LSM_MENDELEY_DIR": str(self.source.parent)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.data = b"reference"
        self.entry = {"filename": "record.mat", "id": "record", "size": len(self.data),
                      "sha256": sha256(self.data).hexdigest()}

    @patch("local_self_modeling.hardware_mendeley.run", side_effect=AssertionError("network access"))
    def test_offline_single_file(self, _):
        raw = self.source / self.entry["filename"]
        path = self.out / raw.name
        with self.assertRaisesRegex(FileNotFoundError, "offline mode"):
            fetch_file(self.out, self.entry, "example")
        raw.write_bytes(b"X" * len(self.data))
        with self.assertRaisesRegex(EvidenceError, "fingerprint"):
            fetch_file(self.out, self.entry, "example")
        self.assertEqual(list(self.out.iterdir()), [])
        raw.write_bytes(self.data)
        fetch_file(self.out, self.entry, "example")
        self.assertEqual(path.read_bytes(), self.data)
        path.write_bytes(b"damaged")
        with self.assertRaisesRegex(EvidenceError, "original file size"):
            fetch_file(self.out, self.entry, "example")

    def archive_fixture(self):
        path = self.source / "archive.zip"
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("a.csv", self.data)
            archive.writestr("b.csv", self.data * 2)
        blob = path.read_bytes()
        with ZipFile(path) as archive:
            a, b = archive.infolist()
            # Split the final member across an independent body request and the directory tail.
            tail_start = archive.start_dir - 3
            members = {info.filename: {"bytes": info.file_size, "crc32": info.CRC,
                                       "start": info.header_offset, "end": end}
                       for info, end in ((a, b.header_offset), (b, archive.start_dir))}
        spec = {"dataset_id": "example", "id": "archive", "bytes": len(blob),
                "tail_bytes": len(blob) - tail_start, "tail_sha256": sha256(blob[tail_start:]).hexdigest()}
        return spec, members, blob

    @patch("local_self_modeling.hardware_mendeley.run", side_effect=AssertionError("network access"))
    def test_offline_archive_preserves_hash_and_directory_checks(self, _):
        spec, members, blob = self.archive_fixture()
        for field, error in (("sha256", "archive fingerprint"), ("tail_sha256", "directory fingerprint")):
            with self.assertRaisesRegex(EvidenceError, error):
                fetch_members(self.out, {**spec, field: "bad"}, members)
        with self.assertRaisesRegex(EvidenceError, "member fingerprint"):
            fetch_members(self.out, spec, {"a.csv": {**members["a.csv"], "sha256": "bad"}})
        with self.assertRaisesRegex(EvidenceError, "directory CRC"):
            fetch_members(self.out, spec, {"a.csv": {**members["a.csv"], "crc32": -1}})
        self.assertEqual(list(self.out.iterdir()), [])
        fetch_members(self.out, {**spec, "sha256": sha256(blob).hexdigest()}, members)
        self.assertEqual((self.out / "a.csv").read_bytes(), self.data)
        self.assertEqual((self.out / "b.csv").read_bytes(), self.data * 2)

    @patch("local_self_modeling.hardware_mendeley.run")
    def test_http_status_does_not_expose_redirects_or_leave_output(self, run):
        run.return_value = CompletedProcess([], 22, b"", b"private redirect details\n403")
        with patch.dict("os.environ", {"LSM_MENDELEY_DIR": ""}):
            with self.assertRaisesRegex(RuntimeError, "HTTP 403.*LSM_MENDELEY_DIR") as fail:
                fetch_file(self.out, self.entry, "example")
            self.assertNotIn("private redirect", str(fail.exception))
            self.assertEqual(list(self.out.iterdir()), [])
        run.return_value = CompletedProcess([], 0, b"wrong range", b"200")
        with self.assertRaisesRegex(RuntimeError, "expected 206"):
            download("example", "archive", 11, offset=1)

    def test_network_archive_requires_exact_partial_content(self):
        spec, members, blob = self.archive_fixture()

        def ranged(command, **kwargs):
            lo, hi = map(int, command[command.index("--range") + 1].split("-"))
            self.assertEqual(command[command.index("--max-filesize") + 1], str(hi - lo + 1))
            return CompletedProcess(command, 0, blob[lo:hi + 1], b"206")

        with patch.dict("os.environ", {"LSM_MENDELEY_DIR": ""}), patch(
            "local_self_modeling.hardware_mendeley.run", side_effect=ranged
        ):
            fetch_members(self.out, spec, members)
        self.assertEqual((self.out / "b.csv").read_bytes(), self.data * 2)


if __name__ == "__main__":
    unittest.main()
