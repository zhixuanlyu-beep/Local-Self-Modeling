"""Audit order multiplicities using bit intersections and direct port evaluation."""

from collections import Counter
from math import factorial

from .continuing_gate_reference import task_rows
from .evidence import check_replay
from .joint_emergence import protocol


def projections():
    groups = {}
    lengths = Counter()
    for mask in range(65536):
        if mask.bit_count() != 8:
            continue
        bits = format(mask, "016b")
        lengths[bits.index("1")] += factorial(8)**2
        ring = bits*2
        low = 1 if "00" in ring else 2
        high = max(max(map(len, ring.split(b))) for b in "01")+1
        groups.setdefault((low, high), []).append(mask)
    # Complementing either mask preserves runs and maps intersection 4 to 4.
    bins = {k:[m for m in masks if m<32768] for k,masks in groups.items()}
    records = []
    for a, left in sorted(bins.items()):
        for b, right in sorted(bins.items()):
            count = sum(1 for x in left for y in right if (x & y).bit_count()==4)
            if count:
                records.append(dict(gaps=list(a+b), orders=4*count*24**4))
    pairs = [dict(tail=a, head=b, gap=a+b+1, pairs=lengths[a]*lengths[b])
             for a in range(9) for b in range(9)]
    return records, pairs


def totals(rows, start):
    # Sum port marginals directly over balanced binary strings. Alternating
    # projections cannot coincide because all four body pairs must occur.
    perfect = Counter()
    failed = Counter()
    for p, row in enumerate(rows):
        if 1 not in row:
            failed[p%2] += 1
        if row.count(1)==16:
            perfect[p%2] += 1
    correct = wrong = affected = 0
    for mask in range(65536):
        if mask.bit_count()!=8:
            continue
        bits = format(mask, "016b")
        distances = [i+16-(bits*2).rindex(b, 0, i+16) for i,b in enumerate(bits)]
        correct += sum(perfect.values())*max(0, start+16-max(start, max(distances)))
        if min(distances)>start:
            wrong += sum(failed.values())
            affected += len(failed)
    scale = factorial(8)**2
    return dict(start=start, correct=4*scale*correct, wrong=4*scale*wrong, affected=scale*affected)


def witnesses(rows):
    blank = []
    memory = [0]*16
    gate = [0]*4
    latch = 0
    mutations = iter([20, 18])
    for i in range(32):
        t = i%16//2 + 8*(i%2)
        success = int(rows[0][t]==1)
        reply = int(t<8)
        match = int(reply==memory[-1])
        memory = memory[1:]+[reply]
        events = []
        for x in (success, match):
            latch = gate[2*latch+x]
            if not latch:
                bit = next(mutations)
                gate[bit-18] ^= 1
                events.append(bit)
            else:
                events.append(27-x if gate[3-x] else 255)
                gate[3-x] = 0
        word = sum(b*2**(18+j) for j,b in enumerate(gate))
        blank.append([t, reply, success, match, *events, word, latch])
    p = rows.index(bytes([1]*16))
    block = [*range(4), *range(8,12), *range(4,8), *range(12,16)]
    cycle = block+list(reversed(block))
    replies = [int(t//(8 if p%2==0 else 4)%2 == p//16%2) for t in cycle]
    sequence = replies*2
    matches = [[int(sequence[i] in sequence[i-w:i]) for i in range(32,64)]
               for w in range(1,18)]
    return blank, dict(program=p, cycle=cycle, replies=replies, matches=matches)


def verify(report):
    orders, boundary = projections()
    check_replay(report["orders"], orders, "body orders")
    check_replay(report["boundary"], boundary, "adjacent blocks")
    rows = task_rows()
    alternating, longest = witnesses(rows)
    check_replay(report, dict(protocol("hold-schedule"), orders=orders, boundary=boundary,
                              stationary=[totals(rows, s) for s in (1,2)],
                              alternating=alternating, longest=longest), "schedule")
    return sum(r["orders"] for r in orders)
