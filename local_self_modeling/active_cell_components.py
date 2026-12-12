"""Bounded discovery, exact closure certificates for completed components."""

from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def sources():
    path = ROOT / "results/active-cell-receipts.json.gz"
    if sha256(path.read_bytes()).hexdigest() != "12ee5d9d2245c4a92a5547d9207ece2e87ccb26d2bcdbb85f64b670013a876b3":
        raise EvidenceError("changed source archive")
    for group in read_validation(path)["groups"][1:3]:
        for row in group["runs"]:
            if row["score"] == 14:
                yield group["rule"], row


def search(binary, rule, row):
    code = bytes(sum(row["cells"], []) + row["outputs"])
    raw = check_output([binary], input=code)
    outcome = {87: "winner", 63: "unknown", 67: "closed"}[raw[2]]
    record = dict(rule=rule, seed=row["seed"], mask=int.from_bytes(raw[:2], "little"), outcome=outcome)
    if outcome == "winner":
        record["path"] = list(raw[3:])
    elif outcome == "closed":
        record.update(size=len(raw[3:])//19, sha256=sha256(raw[3:]).hexdigest())
    return record


def evidence():
    report = protocol("active-cell-components")
    report["searches"] = []
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder, "active_components.cpp")
        for rule, row in sources():
            result = search(binary, rule, row)
            report["searches"].append(result)
            if result["outcome"] == "closed":
                result["from_blank"] = build_from_blank(row)
                break
    return report


def build_from_blank(row):
    # Select the release unit first. Leave its first input disconnected
    # until the end so the XOR release table stays silent during assembly.
    release = row["outputs"][2]
    path = [108 + release - 1] if release else []
    for i, (left, right, table) in enumerate(row["cells"]):
        if left and i and i != release:
            path.append(20*i + left-1)
        if right:
            path.append(20*i + 8 + right-1)
        path.extend(20*i + 16 + j for j in range(4) if table >> j & 1)
    path.extend(100 + 4*i + v-1 for i, v in enumerate(row["outputs"]) if v and i != 2)
    # Preserve the original witness order, finishing cell zero just before release.
    if release and row["cells"][0][0]:
        path.append(row["cells"][0][0]-1)
    return path + [20*release + row["cells"][release][0]-1]
