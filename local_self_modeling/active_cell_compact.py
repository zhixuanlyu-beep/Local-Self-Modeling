"""Compare storage and update timing under paired circuit trials."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol


def moments(exponents):
    periods = [2**e for e in exponents]
    return [sum(periods), sum(d*(d-1) for d in periods)]


def inspect(binary, arms, audit):
    raw = check_output([binary,"11"])
    offset = 0
    profiles = []
    for arm in arms:
        stats = dict(bits=4*len(arm["up"]).bit_length())
        for direction in ("up","down"):
            mean = variance = 0
            for exponent in arm[direction]:
                chunk = raw[offset:offset+4096]
                offset += 4096
                expected = bytes(int(x%(1<<exponent)==0) for x in range(4096))
                check_replay(chunk,expected,"rate schedule")
                period = 4096//sum(chunk)
                mean += period
                variance += period**2-period
            stats[direction] = [mean,variance] if audit else moments(arm[direction])
        profiles.append(stats)
    check_replay(offset,len(raw),"all edge trials")
    return profiles,sha256(raw).hexdigest()


def build(audit):
    report = protocol("active-cell-compact")
    arms = report["plan"]["arms"]
    groups = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        report["profiles"], report["rates_sha256"] = inspect(binary,arms,audit)
        for n in (5,8):
            for policy,arm in enumerate(arms,11):
                jobs = [(binary,n,policy,seed,131072) for seed in range(32)]
                runs = list(pool.map(replay if audit else simulate,jobs))
                groups.append(dict(size=n, rule=arm["name"], runs=runs))
    return dict(report,groups=groups)


def evidence():
    return build(False)


def verify(report):
    check_replay(len(report["groups"]),12,"all policies")
    for group in report["groups"]:
        for row in group["runs"]:
            total = 0
            for epoch in row["epochs"]:
                plus, minus, up, down = epoch["updates"]
                if not (0<=up<=plus and 0<=down<=minus==epoch["vetoes"]):
                    raise EvidenceError("inconsistent update counts")
                total += up-down
                check_replay(total,sum(epoch["strengths"]),"level balance")
    check_replay(report,build(True),"compact")
    return 12*32*2*4194304
