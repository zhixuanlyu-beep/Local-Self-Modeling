"""A mutable hold transducer, with no stop or evaluation over task cycles."""

from collections import Counter
from hashlib import sha256
from random import Random

from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .joint_emergence_reference import unpack
from .validation import read_validation

N = 1 << 18
FULL = (1 << 16)-1


def transition(word, hold, success, guarded, rng):
    after = word >> (18+2*hold+success) & 1
    if not after:
        bit = rng.randrange(22)
        return word ^ (1<<bit), after, bit
    if guarded and hold and not success:
        bit = rng.randrange(4)
        return word ^ (1<<(18+bit)), after, 22+bit
    return word, after, 255


def outcomes():
    path = ROOT / "results/receipt-retention.json.gz"
    if sha256(path.read_bytes()).hexdigest() != "8d9860cf261070aa2f366e1d2748cbfed4235c02013077634ad6081a73159e8e":
        raise EvidenceError("receipt control changed")
    data = read_validation(path)
    return [unpack(data[key], N, ranks=True) for key in ("success", "silence")]


def census(masks, guarded):
    counts = Counter(masks)
    result = []
    for gate in range(16):
        # h=0 cannot absorb: either h changes or a bit must change.
        correct = incorrect = 0
        for mask, count in counts.items():
            if mask and not gate & 8:
                continue
            if mask != FULL and (guarded or not gate & 4):
                continue
            if mask == FULL:
                correct += count
            else:
                incorrect += count
        result.append(dict(gate=gate, correct=correct, incorrect=incorrect, active=0))
    return result


def run(seed, guarded, good, missing):
    rng = Random(seed)
    word = hold = 0
    epochs = []
    for inverted in (False, True):
        events = bytearray()
        entry = None
        successes = timeouts = 0
        for i in range(65536):
            program = word & (N-1)
            bit = 1 << (i%16)
            timeout = bool(missing[program] & bit)
            success = not timeout and (bool(good[program] & bit) != inverted)
            timeouts += timeout
            successes += success
            word, hold, event = transition(word, hold, success, guarded, rng)
            events.append(event)
            if entry is None and hold and word & (1<<21):
                p = word & (N-1)
                if not missing[p] and good[p] == (0 if inverted else FULL):
                    entry = i+1
        counts = Counter(events)
        epochs.append(dict(word=word, hold=hold, entry=entry, successes=successes, timeouts=timeouts,
                           program_edits=sum(counts[i] for i in range(18)),
                           gate_edits=sum(counts[i] for i in range(18, 22)),
                           perturbations=sum(counts[i] for i in range(22, 26)),
                           hold_on_failure=(word>>20)&1 if entry is not None else None,
                           sha256=sha256(events).hexdigest()))
    return dict(seed=seed, epochs=epochs)


def evidence():
    good, missing = outcomes()
    return dict(protocol("continuing-gate"), arms=[
        dict(guarded=guarded, census=census(good, guarded),
             runs=[run(s, guarded, good, missing) for s in range(64)])
        for guarded in (False, True)])
