"""Offline confirmation audit, isolated from the online search history."""

from hashlib import sha256

from .evidence import check_replay
from .framework import CONTEXTS
from .joint_emergence import ROOT, protocol
from .structural_recovery import independent, physical
from .structural_recovery_reference import TASKS, verify as verify_source
from .validation import read_validation

STUDY = "recovery-confirmations"
SOURCES = ("structural-recovery", "model-reuse")


def archive(name):
    path = ROOT / "results" / f"{name}.json.gz"
    report = read_validation(path)
    verify_source(report, name)
    return report, sha256(path.read_bytes()).hexdigest()


def audit(base, trace):
    incoming = None
    rows = []
    for epoch in trace:
        def failures(site):
            if site is None:
                return None
            return [i for i, task in enumerate(CONTEXTS, 1)
                    if not physical(base, site, epoch["law"], task)]

        old = failures(incoming)
        publication = epoch["formed"]
        new = failures(publication)
        rows.append(dict(incoming=incoming, published=publication, incoming_errors=old,
                         publication_errors=new, false_confirmation=None if new is None else bool(new),
                         misleading_prefixes=None if old is None else list(range(1, old[0])) if old else []))
        if publication is not None:
            incoming = publication
    return rows


def evidence():
    report = protocol(STUDY)
    for name in SOURCES:
        source, digest = archive(name)
        report[name] = dict(sha256=digest, runs=[
            {key: audit(source["selector_base"], trace) for key, trace in run["traces"].items()}
            for run in source["runs"]])
    return report


def reference(base, trace):
    rows = []
    for i, epoch in enumerate(trace):
        old = next((e["formed"] for e in reversed(trace[:i]) if e["formed"] is not None), None)
        new = epoch["formed"]
        errors = []
        for site in (old, new):
            errors.append(None if site is None else
                          [j + 1 for j, task in enumerate(TASKS)
                           if not independent(base, site, epoch["law"], task)])
        prefixes = None
        if old is not None:
            prefixes = [n for n in range(1, 17) if errors[0] and all(j > n for j in errors[0])]
        rows.append(dict(incoming=old, published=new, incoming_errors=errors[0],
                         publication_errors=errors[1], false_confirmation=None if new is None else errors[1] != [],
                         misleading_prefixes=prefixes))
    return rows


def verify(report):
    expected = protocol(STUDY)
    count = 0
    for name in SOURCES:
        source, digest = archive(name)
        runs = []
        for run in source["runs"]:
            traces = {}
            for key, trace in run["traces"].items():
                traces[key] = reference(source["selector_base"], trace)
                count += len(trace)
            runs.append(traces)
        expected[name] = dict(sha256=digest, runs=runs)
    check_replay(report, expected, STUDY)
    return count
