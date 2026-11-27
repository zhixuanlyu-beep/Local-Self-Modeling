"""Versioned JSON evidence and deterministic replay of the complete matrix."""

import json
from pathlib import Path
from typing import Any

from .experiment import SCHEMA_VERSION, case_matrix, run_case, summarize


class EvidenceError(ValueError):
    """The stored evidence disagrees with the declared experiment."""


def encode_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise EvidenceError(f"invalid JSON constant {value!r}")


def read_report(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )


def check_replay(actual: Any, expected: Any, location: str) -> None:
    if type(actual) is not type(expected):
        raise EvidenceError(f"{location} has the wrong type")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise EvidenceError(f"{location} has missing or unexpected fields")
        for key in expected:
            check_replay(actual[key], expected[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise EvidenceError(f"{location} has {len(actual)} entries, expected {len(expected)}")
        for index, (actual_entry, expected_entry) in enumerate(zip(actual, expected)):
            check_replay(actual_entry, expected_entry, f"{location}[{index}]")
    elif actual != expected:
        raise EvidenceError(f"{location} differs from replay")


def verify_report(report: Any) -> int:
    if not isinstance(report, dict) or report.keys() != {"schema_version", "cases", "summary"}:
        raise EvidenceError("report must have schema_version, cases and summary fields")
    check_replay(report["schema_version"], SCHEMA_VERSION, "schema_version")

    matrix = tuple(case_matrix())
    cases = report["cases"]
    if not isinstance(cases, list) or len(cases) != len(matrix):
        raise EvidenceError(f"cases must contain the full {len(matrix)}-case matrix")

    # The schedule is fixed. Rerun each case from its declared initial state,
    # and compare the state, ports, and memory after every synchronous step.
    replayed = []
    for index, (record, arguments) in enumerate(zip(cases, matrix)):
        expected = run_case(*arguments)
        check_replay(record, expected, f"cases[{index}]")
        replayed.append(expected)

    check_replay(report["summary"], summarize(replayed), "summary")
    return len(replayed)
