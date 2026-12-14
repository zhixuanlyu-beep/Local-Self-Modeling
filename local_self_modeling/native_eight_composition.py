"""Packet composition and complete paired streams at width eight."""

from .native_eight_loop import Eight, check_replay, protocol
from .native_loop_composition import LIMIT, assemble, certify, streams

STUDY = "native-eight-composition"


def evidence(upstream):
    graph = dict(protocol(STUDY), amendment=protocol("native-eight-state-length"))
    return assemble(certify(graph,upstream,Eight),streams(Eight),upstream,Eight)


def verify(report,upstream):
    check_replay(report,evidence(upstream),"eight-cell packet composition and streams")
    return len(report["runs"])*2*LIMIT
