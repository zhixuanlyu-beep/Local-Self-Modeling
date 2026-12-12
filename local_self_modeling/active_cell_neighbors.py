"""Local score census around the final structures of active-cell searches."""

from hashlib import sha256

from .active_cells import measure, variant
from .active_cells_reference import change, points
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation

STUDY = "active-cell-neighbors"


def source():
    path = ROOT / "results" / "active-cells.json.gz"
    return read_validation(path)["groups"], sha256(path.read_bytes()).hexdigest()


def evidence():
    groups, digest = source()
    records = []
    for group in groups:
        n = group["size"]
        degree = n * (2 * (n + 3) + 4) + 4 * (n - 1)
        rows = []
        for run in group["runs"]:
            cells, outputs = tuple(map(tuple, run["cells"])), tuple(run["outputs"])
            rows.append([measure(*variant(cells, outputs, move)) for move in range(degree)])
        improved = sum(max(row) > run["score"] for row, run in zip(rows, group["runs"]))
        records.append(dict(size=n, scores=rows, improved=improved, stalled=len(rows)-improved,
                            ties=sum(r["score"] in row for r, row in zip(group["runs"], rows)),
                            perfect=sum(16 in row for row in rows)))
    return dict(protocol(STUDY), source_sha256=digest, groups=records)


def verify(report):
    groups, digest = source()
    expected = []
    for n, group in zip((3, 4, 8), groups):
        check_replay(group["size"], n, "group size")
        check_replay(len(group["runs"]), 256, "group runs")
        rows = []
        stalled = ties = perfect = 0
        for run in group["runs"]:
            cells, outputs = run["cells"], run["outputs"]
            value = points(cells, outputs)
            check_replay(run["score"], value, "endpoint value")
            row = [points(*change(cells, outputs, i)) for i in range(2*n*n + 14*n - 4)]
            rows.append(row)
            stalled += all(s <= value for s in row)
            ties += value in row
            perfect += max(row) == 16
        expected.append(dict(size=n, scores=rows, improved=256-stalled, stalled=stalled,
                             ties=ties, perfect=perfect))
    check_replay(report, dict(protocol(STUDY), source_sha256=digest, groups=expected), STUDY)
    return sum(len(g["scores"]) for g in expected)
