"""Test the minimum size under the original free-search contract."""

from .active_cells import group
from .active_cells_reference import check_group
from .evidence import check_replay
from .joint_emergence import protocol

STUDY = "active-cell-five-search"


def evidence():
    return dict(protocol(STUDY), source=protocol("active-cells"), group=group(5))


def verify(report):
    check_replay(report, dict(protocol(STUDY), source=protocol("active-cells"), group=report["group"]), STUDY)
    return check_group((5, report["group"]))
