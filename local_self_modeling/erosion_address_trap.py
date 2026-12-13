"""Two accepted edits followed by a single-address closed failure set."""

from .active_cells import acquire, deploy, variant
from .active_cells_reference import change
from .active_cell_hold_reference import trial
from .evidence import check_replay
from .joint_emergence import protocol
from .native_compact_forecast_reference import update

STUDY = "erosion-address-trap"
EDITS = range(116)


def score(program):
    ready,state,_ = acquire(*program)
    return ready & deploy(program[0],program[1][3],state)


def feedback(table,old,candidate):
    previous = 1
    visited = [0]*4
    for t in range(16):
        j = previous*2 + ((old>>t)&1)
        visited[j] |= 1<<t
        previous = (table>>j)&1
        if previous and not candidate&(1<<t):
            return j,table
    for j,mask in enumerate(visited):
        if mask and not mask&~candidate:
            table |= 1<<j
    return None,table


def scalar(program):
    return sum(trial(*program,t,0)[0]<<t for t in range(16))


def reference(table,old,candidate):
    # With immediate erosion a veto toggles exactly the contradicted bit.
    _,veto,after = update(table,True,old,candidate,0)
    if veto:
        return (after^table).bit_length()-1,table
    return None,after


def build(audit):
    if audit:
        blank = ([[0,0,0] for _ in range(5)],[0]*4)
        edit,measure,learn = change,scalar,reference
    else:
        blank = (((0,0,0),)*5,(0,)*4)
        edit,measure,learn = variant,score,feedback
    paths = [[] for _ in range(4)]
    witnesses = [None]*4
    accepted = perfect = 0
    for first in EDITS:
        one = edit(*blank,first)
        mask = measure(one)
        veto,table = learn(0,0,mask)
        check_replay(veto,None,"blank prediction")
        for second in EDITS:
            two = edit(*one,second)
            old = measure(two)
            veto,trained = learn(table,mask,old)
            if veto is not None:
                continue
            accepted += 1
            if old==65535:
                perfect += 1
                continue
            if not trained:
                continue
            neighborhood = []
            address = None
            for move in EDITS:
                candidate = measure(edit(*two,move))
                j,_ = learn(trained,old,candidate)
                if j is None or (address is not None and j!=address):
                    break
                address = j
                neighborhood.append(candidate)
            else:
                paths[address].append([first,second])
                if witnesses[address] is None:
                    witnesses[address] = dict(edits=[first,second],masks=[mask,old],
                        tables=[table,trained],cells=list(map(list,two[0])),
                        outputs=list(two[1]),neighbors=neighborhood)
    return dict(protocol(STUDY),pairs=len(EDITS)**2,accepted=accepted,perfect=perfect,
                paths=paths,witnesses=witnesses)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"two edits and closed neighborhoods")
    return report["pairs"]
