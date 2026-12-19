"""Check the four-body orientation minima. --reference performs the second full scan."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

if __package__:
    from .audit_anonymous_exact import cycle
    from .audit_anonymous_order import audit as check_four
    from .audit_anonymous_suffix import check_machine
    from .audit_anonymous_walk import read, require
else:
    from audit_anonymous_exact import cycle
    from audit_anonymous_order import audit as check_four
    from audit_anonymous_suffix import check_machine
    from audit_anonymous_walk import read, require

ROOT = Path(__file__).resolve().parents[1]


def reference_counts():
    with TemporaryDirectory() as tmp:
        exe = Path(tmp)/"reference"
        run(["g++", "-std=c++17", "-O3", ROOT/"scripts/check_strip_reference.cpp",
             "-o", exe], check=True)
        out = run([exe], capture_output=True, text=True, check=True).stdout
    return [list(map(int, line.split())) for line in out.splitlines()]


def check_panels(panels):
    answers = [(3, 3, 5, 14), (4, 3, 5, None), (4, 3, 6, 10), (4, 4, 6, 18)]
    for case, (n, k, states, maximum) in zip(panels, answers, strict=True):
        rule = case["rule"]
        require((case["n"], case["k"], len(rule), case["maximum"]) ==
                (n, k, 4*states, maximum), "wrong domain")
        for i in range(4*states):
            require((rule[i] ^ rule[i ^ 2]) == 3, "local bit changes orientation or state")
        if maximum is None:
            cycle(rule, case["cycle"], n, k)
        else:
            check_machine(case)
    require(panels[0]["rule"] == panels[1]["rule"], "different control in extension")


def audit(reference=False):
    data = read("anonymous-strip-extension")
    for name, digest in data["inputs"].items():
        text = (ROOT/f"experiments/{name}.json").read_bytes()
        require(sha256(text).hexdigest() == digest, "prior mismatch")
    require(data["normalized"] == 2*9**4*18**6, "wrong domain size")
    # The proper closed-subset pruning step uses this unrestricted lower bound.
    require(check_four() == read("anonymous-exact")["order"], "four-state dependency")
    recorded = [[row["sign"], *row["prefixes"]] for row in data["scans"]]
    require(recorded == [[0, 1, 28, 1144, 161244, 12957362, 0],
                         [1, 1, 28, 1144, 159984, 12892610, 0]], "prefix counts")
    if reference:
        require(reference_counts() == recorded, "full adjacency scan mismatch")
    check_panels(data["panels"])
    note = "with independent full enumeration" if reference else "without optional enumeration"
    print(f"Verified four-state dependency, prefix counts and four physical panels, {note}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    audit(parser.parse_args().reference)
