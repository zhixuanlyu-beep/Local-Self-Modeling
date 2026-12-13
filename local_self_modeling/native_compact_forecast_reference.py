"""Independent scalar table update and deterministic archived receipt fixtures."""

from struct import unpack_from
from tempfile import TemporaryDirectory

from .active_cell_paired_reference import compile_walk, replay
from .evidence import check_replay
from .joint_emergence import ROOT
from .validation import read_validation


def update(table, enabled, old, trial, noise):
    if not enabled:
        return [0,0,table]
    state = 1
    forecast = 0
    addresses = []
    for t in range(16):
        address = state*2+(old>>t&1)
        addresses.append(address)
        state = table>>address&1
        forecast += state<<t
    for t,address in enumerate(addresses):
        if forecast>>t&1 and not trial>>t&1:
            return [forecast,1,table if noise else table^(1<<address)]
    for address in set(addresses):
        if all(trial>>i&1 for i,v in enumerate(addresses) if v==address):
            table |= 1<<address
    return [forecast,0,table]


def draws(seed):
    mask = (1<<64)-1
    while True:
        seed = (seed+0x9e3779b97f4a7c15)&mask
        x = (seed^(seed>>30))*0xbf58476d1ce4e5b9 & mask
        x = (x^(x>>27))*0x94d049bb133111eb & mask
        yield x^(x>>31)


def recorded(binary, seed, full=False):
    report = read_validation(ROOT/"results/active-cell-compact.json.gz")
    trace = bytearray()
    row = replay((binary,5,11,seed,131072),stream=trace)
    check_replay(row,report["groups"][0]["runs"][seed],"physical receipt archive")
    rng = draws(seed)
    table = 0
    for epoch,count in enumerate((16,37)):
        if epoch and not full:
            table = sum(v<<i for i,v in enumerate(row["epochs"][0]["strengths"]))
        for i in range(131072):
            move = next(rng)
            while move<(1<<64)%124:
                move = next(rng)
            noise = next(rng)%4096
            if not full and i>=count:
                continue
            index = epoch*131072+i
            raw = trace[index*18:(index+1)*18]
            old,trial,edit,keep,_,_,*tail = unpack_from("<HHBBBB5H",raw)
            if edit!=255:
                check_replay(move%124,edit,"aligned proposal")
            enabled = int(edit<116)
            inputs = [enabled,old,trial,noise]
            predicted = update(table,*inputs)
            check_replay(predicted,[tail[4],enabled*(1-keep),sum(x<<j for j,x in enumerate(tail[:4]))],
                         "forecast stream")
            yield index+1,table,inputs,predicted,raw
            table = predicted[2]


def fixtures():
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder,"active_paired_reference.cpp")
        for seed in (15,0):
            stream = iter(recorded(binary,seed))
            for epoch,count in enumerate((16,37)):
                block = [next(stream) for _ in range(count)]
                yield f"seed-{seed}-epoch-{epoch}",block[0][1],[x[2] for x in block]
    for code in range(16):
        yield f"table-{code}",code,[[0,0,0,0],[1,43690,0,1],[1,43690,0,0],[1,43690,65535,0]]


def audit(case):
    for order in ("fifo","lifo"):
        table = case["start"]
        rows = case["orders"][order]["rows"]
        check_replay(len(rows),len(case["inputs"]),"complete stream")
        for row,inputs in zip(rows,case["inputs"]):
            expected = update(table,*inputs)
            check_replay(row[:3],expected,"native forecast transition")
            table = expected[2]
