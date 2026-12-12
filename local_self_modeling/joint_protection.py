"""Exhaustive receipt protection on joint encoder-action programs."""

from array import array
from collections import deque

from .framework import BITS, CONTEXTS, SLOTS, BodyEpisode, acquire, assemble
from .joint_emergence import EDITS, SIZE, command, pack, protocol

FULL = 65535


def receipts(profile, program):
    encoder, table = divmod(program, 16)
    wiring = assemble(encoder, SLOTS)
    mask = 0
    for i, context in enumerate(CONTEXTS):
        episode = BodyEpisode(profile, context)
        signal = acquire(wiring, episode, BITS)
        goal = episode.reveal(signal)
        if episode.act(command(table, signal.bit, goal)).successful:
            mask |= 1 << i
    return mask


def distances(masks, protection, roots):
    ranks = array("i", [-1])*len(masks)
    queue = deque(roots)
    for i in queue:
        ranks[i] = 0
    while queue:
        child = queue.popleft()
        failed = FULL ^ masks[child]
        for edit in EDITS:
            parent = child ^ edit
            if ranks[parent] < 0 and masks[parent] != FULL and not (protection[parent] & failed):
                ranks[parent] = ranks[child]+1
                queue.append(parent)
    return ranks


def path(masks, protection, ranks):
    if ranks[0] < 0:
        return None
    site = 0
    trail = [site]
    while ranks[site]:
        site = min(v for v in (site ^ e for e in EDITS)
                   if ranks[v] == ranks[site]-1 and not protection[site] & ~masks[v])
        trail.append(site)
    return trail


def certificate(masks, protection):
    win = distances(masks, protection, (i for i, m in enumerate(masks) if m == FULL))
    trap = distances(masks, protection, (i for i, d in enumerate(win) if d < 0))
    return dict(shortest=pack(win), to_trap=pack(trap), possible=len(win)-win.count(-1),
                almost_sure=trap.count(-1), success=path(masks, protection, win),
                failure=path(masks, protection, trap))


def evidence():
    report = protocol("joint-protection")
    report["profiles"] = {}
    for profile in ("standard", "repaired", "blocked"):
        masks = array("H", (receipts(profile, site) for site in range(SIZE)))
        prefix = array("H", (m & ~(m+1) for m in masks))
        report["profiles"][profile] = dict(masks=pack(masks), veto=certificate(masks, masks),
                                           prefix=certificate(masks, prefix))
    return report
