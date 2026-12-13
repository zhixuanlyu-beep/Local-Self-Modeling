"""Use only the ordinary first probe to produce a second, untagged symbol."""

from collections import Counter
from hashlib import sha256
from random import Random

from .continuing_gate import FULL, N, outcomes
from .joint_emergence import protocol

STUDY = "hold-recurrence"


def reply(word, phase):
    return 1 ^ ((word>>4)&1) ^ ((phase>>(3-(word&1)))&1)


def match(history, bit, width, lag):
    agreement = history if bit else FULL ^ history
    return int(bool(agreement & (1<<(width-1) if lag else (1<<width)-1)))


def pulse(word, hold, value, rng):
    hold = (word >> (18+2*hold+value)) & 1
    if not hold:
        index = rng.randrange(26)
        return word ^ (1<<index), 0, index
    index = 21-value
    if word & (1<<index):
        return word ^ (1<<index), 1, index+6
    return word, 1, 255


def history_at(word, phase):
    return sum(reply(word, (phase-1-offset)%16)<<offset for offset in range(16))


def stationary_symbols(port, width, lag):
    return {match(history_at(port, t), reply(port, t), width, lag) for t in range(16)}


def census(good, lag):
    groups = Counter((p&1, m) for p,m in enumerate(good) if m in (0, FULL))
    records = []
    for port in range(2):
        for width in range(1, 17):
            symbols = stationary_symbols(port, width, lag)
            records.append(dict(port=port, width=width, symbols=sorted(symbols),
                                correct=4*groups[port, FULL] if symbols=={1} else 0,
                                incorrect=4*groups[port, 0] if symbols=={0} else 0))
    return records


def run(seed, lag, good, missing, signatures):
    rng = Random(seed)
    word = history = hold = 0
    records = []
    for drift in (False, True):
        entry = label = None
        successes = timeouts = probes = matches = 0
        events = bytearray()
        for t in range(65537):
            phase = t%16
            p = word & (N-1)
            width = 1+(word>>22)
            socket = p&1
            if entry is None and hold:
                mask = good[p] if not drift else FULL ^ good[p] ^ missing[p]
                if mask in (0, FULL):
                    bit = int(mask==FULL)
                    if ((word>>20)&3)==1<<bit and signatures[socket, width]=={bit}:
                        if history == history_at(p, phase):
                            entry = t
                            label = "correct" if bit else "incorrect"
            if t==65536:
                break
            r = reply(p, phase)
            probes += 2 - ((p>>(10+2*socket+r))&1)
            symbol = match(history, r, width, lag)
            history = (2*history+r)&FULL
            silent = (missing[p]>>phase)&1
            success = 0 if silent else ((good[p]>>phase)&1)^drift
            successes += success
            timeouts += silent
            matches += symbol
            for x in (success, symbol):
                word, hold, event = pulse(word, hold, x, rng)
                events.append(event)
        counts = Counter(events)
        records.append(dict(word=word, hold=hold, history=history, successes=successes,
                            timeouts=timeouts, probes=probes, matches=matches,
                            edits=sum(counts[i] for i in range(26)), clears=counts[26]+counts[27],
                            entry=entry, stationary=label, sha256=sha256(events).hexdigest()))
    return dict(seed=seed, epochs=records)


def evidence():
    good, missing = outcomes()
    arms = []
    for name in ("window", "lag"):
        lag = name=="lag"
        records = census(good, lag)
        signatures = {(r["port"], r["width"]):set(r["symbols"]) for r in records}
        arms.append(dict(name=name, census=records, runs=[
            run(seed, lag, good, missing, signatures) for seed in range(64)]))
    return dict(protocol(STUDY), arms=arms)
