"""Check certificates on indexed bodies, without importing the learning package."""
import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(name):
    return hashlib.sha256((ROOT/"experiments"/f"{name}.json").read_bytes()).hexdigest()


def read(name):
    with gzip.open(ROOT/"results"/f"{name}.json.gz") as handle:
        report = json.load(handle)
    require(report["study"] == name and report["sha256"] == digest(name), "wrong protocol")
    return report["result"]


def refutation(table, cert):
    n, q, r = cert["states"], cert["initial"], cert["reference"]
    require(len(table) == 4*n and 0 <= q < n and r in (0, 1), "domain")
    prefix, cycle = cert["prefix"], cert["cycle"]
    h, p = cert["sink"], cert["entry"]
    require(0 <= p <= len(prefix) and 0 < h <= 2*n-p, "entry")
    require(cycle and len(prefix)+len(cycle) <= p+h*(2*h-1), "period")
    values = ([1]*n+[0]*n)*2
    labels = [0]*(2*n)+[1]*(2*n)
    balances = []
    for word in (prefix, cycle, cycle):
        before = q, values[:]
        for b, g in word:
            require(0 <= b < 4*n and g in (0, 1), "invalid physical index")
            balances.append(sum(values[:2*n])-sum(values[2*n:]))
            code = table[(2*q+values[b])*2+g]
            q, update = divmod(code, 4)
            values[b], command = divmod(update, 2)
            require(command != labels[b] ^ (r & g), "not a mistake")
        if word is cycle:
            require(before == (q, values), "physical loop did not close")
    require(max(map(abs, balances)) < h+p, "balance")
    require([min(balances), max(balances)] == cert["range"], "reported range")


def maximum(record, mode, r):
    n, k, z = record["n"], record["k"], record["z"]
    budget = record.get("budget", 0)
    cyclic = mode in ("cyclic", "robust")
    clean = [0]*n
    local = [x ^ 1 for x in z] if cyclic else clean
    guess = r if cyclic else 0
    count = errors = flips = 0
    for i, goal in record[mode]:
        require(0 <= i < n and (goal in (-1, 0) or (goal == 1 and i < k)), "bad goal")
        if goal == -1:
            local[i] ^= 1
            flips += 1
            continue
        actual = z[i] ^ (r & goal)
        require(local[i] ^ (guess & goal) != actual, "successful trial on maximum")
        errors += 1
        if cyclic:
            count += goal
            if count == k:
                guess ^= 1
                count = 0
            else:
                local[i] ^= 1
        else:
            if guess == 0:
                count += local[i]
                guess = int(count > budget)
            local[i] = actual ^ (guess & goal)
    require(local == z and guess == r, "terminal mismatch")
    require(flips == (budget if mode in ("online", "cyclic") else 0), "fault count")
    cost = n+budget+2*k*(budget+1) if cyclic else n+k+2*budget+flips
    require(errors == cost, "cost mismatch")


def audit():
    memory, faults = read("anonymous-memory"), read("anonymous-faults")
    require(memory["blank_protocol"] == digest("blank-memory"), "blank protocol")
    require(faults["memory_protocol"] == digest("anonymous-memory"), "fault protocol")
    rows, fixed = memory["counterexamples"], faults["forced"]
    require(len(rows) == 98 and len(fixed) == 196, "refutation count")
    for i, record in enumerate(rows):
        table = record["rule"]
        refutation(table, record["evidence"])
        for j, q in enumerate((0, len(table)//4-1)):
            ref = fixed[2*i+j]
            require(record["name"] == ref["name"] and ref["evidence"]["initial"] == q,
                    "prescribed start")
            refutation(table, ref["evidence"])
    for rec in memory["capacity"]["achieving"]:
        rec = {**rec, "n": len(rec["z"]), "k": len(rec["z"])-2}
        maximum(rec, "blank", 1)
        for r in (0, 1):
            maximum(rec, "robust", r)
    require(len(faults["maxima"]) == 60 and len(faults["games"]) == 40, "fault coverage")
    for rec in faults["maxima"]:
        for mode in ("initial", "online"):
            maximum(rec, mode, 1)
        for r in (0, 1):
            maximum(rec, "cyclic", r)
    for game in faults["games"]:
        n, k, b = game["n"], game["k"], game["budget"]
        require(len(game["panel"]) == (k-1)*2*(n-k+1), "class multiplicities")
        costs = [max(column) for column in list(zip(*game["panel"]))[3:6]]
        require(costs == game["worst"] == [n+k+2*b, n+k+3*b, n+b+2*k*(b+1)], "game")
    print("Verified 294 physical loops and 261 attaining paths on indexed bodies.")


def exhaustive():
    with TemporaryDirectory() as directory:
        exe = Path(directory)/"scan"
        src = ROOT/"scripts/scan_anonymous_memory.cpp"
        subprocess.run(["g++", "-O3", "-std=c++17", str(src), "-o", str(exe)], check=True)
        output = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        require(not output.stdout, "unexpected finite learner")
        require(output.stderr.splitlines() == ["1 256 16", "2 16777216 1679616"], "coverage")
    print("No finite learner in the 256 one-state and 16,777,216 two-state tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exhaustive", action="store_true")
    audit()
    if parser.parse_args().exhaustive:
        exhaustive()
