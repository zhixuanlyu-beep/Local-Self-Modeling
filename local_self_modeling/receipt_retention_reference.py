"""Offline reference using scalar truth tables and precomputed task masks."""

from base64 import b64encode
from random import Random
from struct import pack

from .evidence import check_replay
from .joint_emergence import protocol
from .rule_formation_reference import evaluate, tables


def encode(data):
    return b64encode(data).decode()


def verify(report):
    expected = protocol("receipt-retention")
    good, absent = [], []
    for word in range(262144):
        rows = []
        program = tables(word)
        for body in range(4):
            trace = []
            evaluate(program, body, trace)
            rows.extend([r["success"] for r in trace] if trace else [-1] * 4)
        good.append(sum(2**i for i, value in enumerate(rows) if value == 1))
        absent.append(sum(2**i for i, value in enumerate(rows) if value == -1))
    expected["success"] = encode(pack("<262144i", *good))
    expected["silence"] = encode(pack("<262144i", *absent))
    for key in ("deadline", "explicit_only"):
        errors = [65535 - n - (missing if key == "explicit_only" else 0)
                  for n, missing in zip(good, absent)]
        stable = [word for word, mask in enumerate(errors) if not mask]
        runs = []
        for seed in range(32):
            rng = Random(seed)
            log = bytearray()
            word = 0
            entry = 0 if errors[0] == 0 else None
            for cycle in range(2048):
                for phase in range(16):
                    task = 2**phase
                    if errors[word] & task:
                        bit = rng.randrange(18)
                        log.append(bit)
                        word ^= 2**bit
                        if not errors[word]:
                            entry = len(log)
                    else:
                        log.append(18 if good[word] & task else 19)
            runs.append(dict(seed=seed, moves=encode(log), final=word, entry=entry))
        expected[key] = dict(stable=stable, runs=runs)
    check_replay(report, expected, "receipt-only stable programs and traces")
    return len(good)
