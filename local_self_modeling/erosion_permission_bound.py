"""Necessary and sufficient permission coverage for the five-cell empty-gate family."""

from collections import deque
from hashlib import sha256

from .erosion_address_trap import EDITS, change, check_replay, protocol, reference, scalar, score, variant
from .erosion_one_frontier import decode
from .erosion_perfect_exits import assembly
from .joint_emergence import ROOT
from .validation import read_validation

STUDY = "erosion-permission-bound"
ODD = 0xaaaa


def source(name):
    return read_validation(ROOT/f"results/{name}.json.gz")


def odd_component(root,entry,audit):
    """Enumerate using goal-one success alone, without the learning/search engine."""
    states = {root:0}
    pending = deque([root])
    digest = sha256()
    inside = blocked = 0
    while pending:
        p = pending.popleft()
        digest.update(bytes(sum(p[0],())+p[1]+(2,170,170)))
        for i in EDITS:
            if audit:
                cells,ports = change(list(map(list,p[0])),list(p[1]),i)
                mask = scalar((cells,ports))
                candidate = tuple(map(tuple,cells)),tuple(ports)
            else:
                candidate = variant(*p,i)
                mask = score(candidate)
            if mask&ODD != ODD:
                blocked += 1
                continue
            check_replay(mask,ODD,"no additional goal-zero success")
            inside += 1
            if candidate not in states:
                states[candidate] = len(states)
                pending.append(candidate)
    previous = source("erosion-one-component")
    check_replay(previous["outcome"],"closed","prior component")
    check_replay(digest.hexdigest(),previous["sha256"],"ordered states")
    check_replay([inside,0,blocked,0,0],previous["edges"],"all proposals")
    check_replay(len(states),previous["size"],"number of circuits")
    return dict(size=len(states),entry=states[entry],inside=inside,blocked=blocked,
                sha256=digest.hexdigest())


def path(moves,clear_at=None):
    program = ([[0,0,0] for _ in range(5)],[0]*4)
    table = mask = window = 0
    records = []
    for move in moves:
        j = None
        if 120<=move<124:
            window ^= 1<<(move-120)
            candidate = mask
        else:
            check_replay(move in EDITS,True,"only circuit and window edits")
            q = change(*program,move)
            candidate = scalar(q)
            j,table = reference(table,mask,candidate)
            if j is None:
                program,mask = q,candidate
            else:
                check_replay((j,window),(2,clear_at),"sole permitted erosion")
                table ^= 4
        records.append([move,candidate,j,mask,table,window])
    return (tuple(map(tuple,program[0])),tuple(program[1])),records


def uniform(p,table,address):
    mask = score(p)
    check_replay(mask!=65535,True,"nonperfect")
    rows = []
    for i in EDITS:
        child = change(list(map(list,p[0])),list(p[1]),i)
        value = scalar(child)
        j,_ = reference(table,mask,value)
        check_replay(j,address,"uniformly blocked")
        rows.append(value)
    return rows


def build(audit):
    from .erosion_prefix_trap import verify as verify_prefix
    # If address 2 is unavailable there is no need for the conditional address-0 path.
    p,two = path([0,18,0])
    two_neighbors = uniform(p,two[-1][4],2)
    prefix = source("erosion-prefix-trap")
    verify_prefix(prefix)
    check_replay(prefix["escape"],None,"prefix closed")
    three_path = [e[0] for e in prefix["path"]]
    p,three = path(three_path)
    start = prefix["states"][0]
    check_replay(p,(tuple(map(tuple,start["cells"])),tuple(start["outputs"])),"prefix entrance")
    check_replay(three[-1][4],start["table"],"prefix table")

    root = decode(source("erosion-one-frontier")["runs"][17]["code"])
    moves = assembly(*root)
    check_replay([r[3] for r in path(moves)[1]],[0]*(len(moves)-1)+[ODD],"silent assembly")
    move = next(i for i in EDITS if score(variant(*root,i))==ODD)
    entry,one = path(moves+[move])
    check_replay(one[-1][3:],[ODD,2,0],"greedy odd protection")
    graph = odd_component(root,entry,audit)

    start = source("erosion-perfect-exits")["groups"][0]
    full = [r[0] for r in start["assembly"]]
    first,clear,last = [r[0] for r in start["levels"][2]["events"]]
    zero = []
    for word in range(16):
        switches = [120+j for j in range(4) if word&(1<<j)]
        p,events = path(full+[first]+switches+[clear,last],word)
        check_replay([r[2] for r in events if r[2] is not None],[2],"only one veto")
        check_replay(events[-1][4:], [1,word],"final protection")
        zero.append(dict(word=word,path=events,neighbors=uniform(p,1,0)))
    return dict(protocol(STUDY),zero=zero,one=one,component=graph,two=two,
                two_neighbors=two_neighbors,three=three,
                maps=2**64,covered=(2**16-1)**4)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"permission criterion")
    return report["component"]["size"]*116
