"""Separate frozen restart guarantees from routes that teach another slot on entry."""

from collections import Counter

from .erosion_address_trap import change, check_replay, feedback, protocol, reference, scalar, score, variant
from .erosion_permission_bound import source
from .permission_routing import obstruction, paths, ORDER

STUDY = "route-transfer"


def classify(code,mask,audit):
    if audit:
        rows = [code//(4**j)%4 for j in range(4)]
        occupied = {j for j in range(4) if mask&(1<<j)}
        usable = occupied | {j for j in range(4) if rows[j]==j}
        if len(usable)==4:
            return "guarantee"
        for j in ORDER:
            if j in usable:
                continue
            # The first two paths have no veto. The other two erase 2
            # and necessarily try writing the destination of row 2.
            writes = set() if j in (2,1) else {rows[2]}
            if j not in writes:
                return str(j)
        return "unknown"
    missing = [j for j in ORDER if not (mask>>j&1) and (code>>(2*j))&3!=j]
    for j in missing:
        if j in (1,2) or (code>>4)&3!=j:
            return str(j)
    return "unknown" if missing else "guarantee"


def force(address,sequence,initial,audit):
    # Replay only the entrance. The unprojected slot written by row 2
    # is returned to the classifier, which checks for interference.
    measure,train = (scalar,reference) if audit else (score,feedback)
    if audit:
        p = ([[0,0,0] for _ in range(5)],[0]*4)
        edit = change
    else:
        p = (((0,0,0),)*5,(0,)*4)
        edit = variant
    table = window = 0
    events = []
    for m in sequence:
        if m>=120:
            window ^= 1<<(m-120)
            continue
        child = edit(*p,m)
        old,trial = measure(p),measure(child)
        j,table = train(table,old,trial)
        if j is None:
            p = child
        else:
            check_replay(j,2,"entrance conflict")
            if window==initial:
                table ^= 4
            elif initial is None:
                # With no binding the construction requires row 2 to point to itself.
                initial = window
            events.append([window,trial,table])
    return dict(mask=measure(p),table=table,conflicts=events,
                circuit=list(sum(map(list,p[0]),[]))+list(p[1]))


def entrances(audit):
    programs = paths()
    rows = []
    for j in ORDER:
        proof = obstruction(j,programs[j],audit)
        root = force(j,programs[j],None,audit)
        alternatives = []
        if j in (3,0):
            i = len(programs[j])-(2 if j==3 else 3)
            for w in range(16):
                switches = [120+b for b in range(4) if w>>b&1]
                moves = programs[j][:i]+switches+programs[j][i+1:]
                row = force(j,moves,w,audit)
                check_replay(dict(row,conflicts=root["conflicts"]),root,"same entry after a single veto")
                check_replay(len(row["conflicts"]),1,"single write attempt")
                alternatives.append(row["conflicts"][0])
        rows.append(dict(proof=proof,root=root,prefilled=alternatives))
    return rows


def intervene(code,suppress,audit):
    measure,learn = (scalar,reference) if audit else (score,feedback)
    p = ([[0,0,0] for _ in range(5)],[0]*4) if audit else (((0,0,0),)*5,(0,)*4)
    edit = change if audit else variant
    table = row = 0
    occupied = set()
    events = []
    # Bit 5 changes the high bit of row 2.
    for move in (0,18,0,0,129,0,0,0):
        if move==129:
            x,y = 2 in occupied,row in occupied
            editable = (code//(2**(2*x+y)))%2 if audit else (code>>(2*x+y))&1
            if editable and not suppress:
                row ^= 2
            events.append(dict(move=move,editable=editable,route=row))
            continue
        q = edit(*p,move)
        trial = measure(q)
        j,table = learn(table,measure(p),trial)
        dest = None
        eroded = False
        if j is None:
            p = q
        else:
            check_replay(j,2,"sole contradiction")
            if j in occupied:
                table ^= 4
                eroded = True
            if row not in occupied:
                occupied.add(row)
                dest = row
        events.append(dict(move=move,trial=trial,conflict=j,write=dest,erased=eroded,
                           retained=j is None,mask=measure(p),table=table))
    return dict(events=events,circuit=sum(map(list,p[0]),[])+list(p[1]))


def build(audit):
    matrix = [[classify(code,mask,audit) for code in range(256)] for mask in range(16)]
    profiles = []
    for g in source("mutable-permission")["groups"]:
        epochs = []
        for i in range(2):
            buckets = Counter()
            for run in g["runs"]:
                e = run["epochs"][i]
                mask = sum((x is not None)<<j for j,x in enumerate(e["bindings"]))
                clear = matrix[0][e["route"]]
                kept = matrix[mask][e["route"]]
                buckets[clear,kept] += 1
            epochs.append([[a,b,n] for (a,b),n in sorted(buckets.items())])
        profiles.append(dict(n=g["size"],rule=g["rule"],epochs=epochs))
    interventions = [dict(predicate=k,actual=intervene(k,False,audit),suppressed=intervene(k,True,audit))
                     for k in range(16)]
    return dict(protocol(STUDY),matrix=matrix,counts=dict(Counter(sum(matrix,[]))),
                profiles=profiles,entrances=entrances(audit),interventions=interventions)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"frozen restart and single change")
    return 16*256
