"""Standalone Python 3.11+ check. Copy with results/ and experiments/, no package import."""
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS = [w for n in range(1, 6) for w in product(range(2), repeat=n)]


def load(name):
    with gzip.open(ROOT / "results" / (name+".json.gz")) as src:
        data = json.load(src)
    protocol = (ROOT / "experiments/self-model-program.json").read_bytes()
    if data["sha256"] != sha256(protocol).hexdigest() or data["study"] != name:
        raise ValueError("protocol mismatch")
    return data["result"]


def emit(law, word, start=0):
    t, e = law
    for a in word:
        i = 2*start+a
        start = t[i]
    return e[i]


def catalogue(n):
    # Relabel starts as zero. Compute each full trace endpoint independently.
    out = {}
    for t in product(range(n), repeat=2*n):
        for e in product(range(2), repeat=2*n):
            law = t, e
            out.setdefault(bytes(emit(law, w) for w in WORDS), law)
    return out


def panel():
    short = {sig[:14]: (sig, law) for sig, law in catalogue(2).items()}
    for sig, high in sorted(catalogue(3).items()):
        if sig[:14] in short:
            other, low = short[sig[:14]]
            for i, j in product(range(14, 30), repeat=2):
                if (other[i], sig[i], other[j], sig[j]) == (1, 0, 0, 1):
                    yield (low, high), (WORDS[i], WORDS[j])


def depth(pair, menu, reports):
    """Reverse propagation through a graph of possible histories, including budget use."""
    separate = reports is None
    errors = int(bool(reports))
    # Track the longest matching menu prefix, not the full suffix.
    prefixes = {word[:i] for word in menu for i in range(len(word))}
    initial = (frozenset([(0, 0, 0), (1, 0, 0)]), ())
    pending = [initial]
    seen, parents, remaining = set(), {}, {}
    solved = []
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        belief, suffix = node
        if separate and any(all(emit(pair[i], w, q) for i, q, _ in belief) for w in menu):
            solved.append((node, 0))
            continue
        for action in range(2):
            extension = suffix + (action,)
            tail = () if separate else max((p for p in prefixes if extension[-len(p):] == p or not p), key=len)
            children = set()
            width = reports or 1
            for ones in range(width+1):
                updates = set()
                for i, q, spent in belief:
                    t, e = pair[i]
                    k = 2*q+action
                    cost = spent + (width-ones if e[k] else ones)
                    if cost <= errors:
                        updates.add((i, t[k], cost, e[k]))
                if not updates:
                    continue
                if not separate and extension in menu and all(b for *_, b in updates):
                    children.add(None)
                else:
                    child = frozenset((i, q, f) for i, q, f, _ in updates), tail
                    children.add(child)
                    pending.append(child)
            remaining[node, action] = len(children)
            for child in children:
                parents.setdefault(child, []).append((node, action))
    solved.append((None, 0))
    visited = set()
    for child, rank in solved:
        if child in visited:
            continue
        visited.add(child)
        if child == initial:
            return rank
        for edge in parents.get(child, []):
            remaining[edge] -= 1
            if remaining[edge] == 0:
                solved.append((edge[0], rank+1))
    return None


def audit():
    result = load("irreversible-certification")
    counts = Counter()
    for idx, ((pair, menu), row) in enumerate(zip(panel(), result["baseline_rows"], strict=True)):
        got = [depth(pair, menu, n) for n in (None, 0, 1, 2, 3)]
        if got != row:
            raise ValueError(f"case {idx}: {got} != {row}")
        counts[got[0] is None, got[2] is None] += 1
    if counts != {(True, True): 44, (False, False): 3436}:
        raise ValueError(counts)
    print("Confirmed all 17,400 baseline cells by prefix automaton and reverse propagation.")


if __name__ == "__main__":
    audit()
