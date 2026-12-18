"""Phase-free formation study, native transfer and separately frozen extensions."""
from hashlib import sha256
from pathlib import Path

from .stationary_extensions import counterexamples, extended_matrix, search_periods
from .stationary_native import native
from .stationary_tables import (
    COVERED, EFFECTS, PARITY, PROPOSED, STATES, block_witness, controls, ordered_outcomes, rule_scan,
)


def study(plan, *, upstream, reverse=False):
    protocol = Path(__file__).resolve().parents[1] / "experiments/stationary-extensions.json"
    blocks = [dict(effect=e, blank=block_witness(e, [0]), arbitrary=block_witness(e, STATES))
              for e in COVERED]
    witness = blocks[COVERED.index(PARITY)]["arbitrary"]
    return dict(rule=PROPOSED, rules=rule_scan(), blocks=blocks,
                controls=[dict(effect=e, fixed=controls(e), permutations=ordered_outcomes(e))
                          for e in EFFECTS],
                native=native(upstream, plan["revision"], witness, reverse),
                followup=dict(sha256=sha256(protocol.read_bytes()).hexdigest(),
                              periodic=search_periods(), general=extended_matrix(),
                              counterexamples=counterexamples()))
