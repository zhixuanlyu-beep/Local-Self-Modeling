"""Post-hoc deterministic schedules on the frozen local-emergence landscape."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from .local_emergence import edits, ranks
from .validation import read_validation


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/local-emergence.json.gz"
REPORT = ROOT / "results/formation-ablation.json"
DIGEST = "dab417548e7da5a11534d5aea4b4871b65ce82db0d2b7fd170a19a83be86e7ed"
MASKS = tuple(edits(0))
REDUCED = (0, 1, 3, 4, 6, *range(9, 17))


def step(scores, i, mask, rule="neutral"):
    """Count a rejected proposal as a clock tick; never leave a winner."""
    if rule not in ("blind", "neutral", "strict"):
        raise ValueError("unknown acceptance rule")
    j = i ^ mask
    if scores[i] == 16:
        return i
    if rule == "blind" or scores[j] > scores[i] or (
        rule == "neutral" and scores[j] == scores[i]
    ):
        return j
    return i


def sweep_bound(scores):
    """Cover selector triples that could EVER exceed 8 in a repeated permutation."""
    useful = {i >> 8 for i, value in enumerate(scores) if value > 8}
    # XOR translates the set of selectors, represented by a 64-bit bitset.
    translations = [sum(1 << (u ^ x) for u in useful) for x in range(64)]
    first, *rest = (mask >> 8 for mask in MASKS if mask >= 256)
    maximum = 0
    for tail in permutations(rest):
        prefix = covered = 0
        for move in (first,) + tail:
            covered |= translations[prefix]
            prefix ^= move
        if prefix:
            raise ValueError("the selector walk must close")
        maximum = max(maximum, covered.bit_count())
    return {"useful_selectors": sorted(useful), "max_coverage": maximum,
            "always_flat_at_least": (64 - maximum) * 256}


def periodic_count(scores):
    """Canonical repeated scan, starting at phase zero; solve its functional graph."""
    successor = []
    for start in range(len(scores)):
        i = start
        for mask in MASKS:
            i = step(scores, i, mask)
        successor.append(i)
    outcomes = {i: True for i, score in enumerate(scores) if score == 16}
    for i in range(len(scores)):
        path = set()
        while i not in outcomes and i not in path:
            path.add(i)
            i = successor[i]
        won = outcomes.get(i, False)
        for j in path:
            outcomes[j] = won
    return sum(outcomes.values())


def lower_bound(scores):
    """Necessary mask count for full coverage under nondecreasing proposals."""
    winners = [i for i, score in enumerate(scores) if score == 16]
    if not winners:
        return None
    triples = sorted({i >> 8 for i in winners})
    # With k selector masks, at most 2**k XOR sums reach each winning triple.
    k = 0
    while len(triples) * (1 << k) < 64:
        k += 1
    isolated = {}
    for mask in MASKS[9:]:
        v = winners[0] ^ mask
        other = max(scores[v ^ m] for m in MASKS if m != mask)
        if not other < scores[v] < 16:
            raise ValueError("mask necessity witness no longer isolates one move")
        isolated[str(mask)] = [v, scores[v], other]
    return {"winner_selectors": triples, "required_selectors": k,
            "mandatory_bit_witnesses": isolated, "minimum_bound": k + len(isolated)}


def distances(scores, alphabet):
    graph = [[i ^ MASKS[k] for k in alphabet if scores[i ^ MASKS[k]] >= s]
             if s < 16 else [] for i, s in enumerate(scores)]
    return ranks(graph, [i for i, s in enumerate(scores) if s == 16])


def compile_word(scores, distance, alphabet):
    """Offline: make progress for one closest live state, moving the rest too."""
    if min(distance) < 0:
        raise ValueError("unreachable winner")
    live = {i for i, s in enumerate(scores) if s < 16}
    word = []
    while live:
        i = min(live, key=lambda x: (distance[x], x))
        for k in alphabet:
            mask = MASKS[k]
            if distance[step(scores, i, mask)] == distance[i] - 1:
                break
        else:
            raise ValueError("no descending move")
        word.append(k)
        moved = {step(scores, j, mask) for j in live}
        live = {j for j in moved if scores[j] != 16}
    return word


def covered(scores, word, rule):
    """Backward preimage, independent of the compiler's distance table."""
    won = {i for i, v in enumerate(scores) if v == 16}
    if not won:
        return 0
    for k in reversed(word):
        # An XOR proposal either stays or crosses the edge; both are preimages
        # to inspect, including a possible rejected move at the original node.
        mask = MASKS[k]
        won = {j for i in won for j in (i, i ^ mask)
               if step(scores, j, mask, rule) in won}
    return len(won)


def evidence():
    if sha256(SOURCE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected local-emergence archive")
    profiles = read_validation(SOURCE)["profiles"]
    standard = profiles["standard"]
    scores = standard["scores"]
    words = {
        "all_available": compile_word(scores, standard["rules"]["neutral"]["shortest"],
                                      range(len(MASKS))),
        "reduced": compile_word(scores, distances(scores, REDUCED), REDUCED),
    }
    results = {}
    for name, profile in profiles.items():
        scores = profile["scores"]
        results[name] = {
            "permutation_bound": sweep_bound(scores),
            "palette_bound": lower_bound(scores),
            "canonical_scan_eventual": periodic_count(scores),
            "compiled_one_pass": {
                label: {rule: covered(scores, word, rule)
                        for rule in ("blind", "strict", "neutral")}
                for label, word in words.items()
            },
        }
    return {"source_sha256": DIGEST, "xor_masks": list(MASKS),
            "word_indices": words, "profiles": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="compare to archived report")
    args = parser.parse_args()
    report = evidence()
    raw = json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    if args.verify:
        if raw.encode() != REPORT.read_bytes():
            raise SystemExit("formation-ablation report mismatch")
        print("Verified formation-ablation:", {k: len(w) for k, w in report["word_indices"].items()})
    else:
        print(raw, end="")


if __name__ == "__main__":
    main()
