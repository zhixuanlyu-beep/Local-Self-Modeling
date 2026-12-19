"""Exact orientation-only memory at the first four-body boundary."""
from hashlib import sha256
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from .anonymous_capacity import strikes
from .anonymous_exact import evaluate, expand
from .anonymous_ramp import controller

ROOT = Path(__file__).resolve().parents[1]


def scan():
    """Enumerate normalized tables, discarding a prefix only on a proof of failure."""
    with TemporaryDirectory() as directory:
        exe = Path(directory)/"scan"
        run(["g++", "-O3", "-std=c++17", ROOT/"scripts/scan_anonymous_strip.cpp",
             "-o", exe], check=True)
        result = run([exe], check=True, capture_output=True, text=True)
    rows = []
    for sign, line in enumerate(result.stdout.splitlines()):
        choice, *numbers = map(int, line.split())
        if choice != sign or len(numbers) != 11 or numbers[0] != 1 or numbers[5]:
            raise ValueError("unexpected scan output or five-state survivor")
        rows.append(dict(sign=sign, prefixes=numbers[:6], pairs=numbers[6:]))
    if len(rows) != 2:
        raise ValueError("missing decoder orientation")
    return rows


def study(plan, **_):
    prior = ["anonymous-extension", "anonymous-exact", "anonymous-strip", "anonymous-ramp"]
    hashes = {name: sha256((ROOT/f"experiments/{name}.json").read_bytes()).hexdigest()
              for name in prior}
    panels = []
    five = expand(dict(slots=controller(3)))
    for rule, n, k in ((five, 3, 3), (five, 4, 3), (strikes(3), 4, 3),
                       (expand(dict(slots=controller(4))), 4, 4)):
        if any(rule[i] ^ rule[i ^ 2] != 3 for i in range(len(rule))):
            raise ValueError("non-orientation table")
        panels.append(dict(rule=rule, **evaluate(rule, n, k)))
    return dict(inputs=hashes, normalized=2*9**4*18**6, scans=scan(), panels=panels)
