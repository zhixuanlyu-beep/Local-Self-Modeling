"""Continue the minimum branching example and independently replay its entrance."""

from collections import Counter
from hashlib import sha256
from struct import iter_unpack
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .erosion_address_trap import change, check_replay, protocol, reference, scalar
from .erosion_low_search import neighborhood
from .joint_emergence import ROOT
from .validation import read_validation

STUDY = "erosion-one-component"


def entrance(binary):
    runs = read_validation(ROOT/"results/erosion-one-frontier.json.gz")["runs"]
    row = min(runs,key=lambda x:x.get("degree",117))
    check_replay(row["seed"],17,"minimum frontier")
    data = check_output([binary,"1","1","17","65536","blocks"])
    check_replay(sha256(data).hexdigest(),row["sha256"],"original walk")
    p = ([[0,0,0] for _ in range(5)],[0]*4)
    table = mask = pos = 0
    for i in range(row["prefix"]):
        q = change(*p,data[pos])
        value = scalar(q)
        j,table = reference(table,mask,value)
        if j is None:
            p,mask = q,value
        elif j!=1:
            table ^= 1<<j
        check_replay(list(data[pos+1:pos+5]),[value%256,value//256,0 if j is None else j+1,table],
                     "scalar entrance")
        pos += 5
        if (i+1)%1024==0:
            check_replay(list(data[pos:pos+19]),sum(p[0],[])+p[1],"checkpoint")
            pos += 19
    check_replay((sum(p[0],[])+p[1],table),(row["code"],row["table"]),"start state")
    return row,p,neighborhood(p,table,True)


def build(audit):
    with TemporaryDirectory() as folder:
        suffix = "_reference.cpp" if audit else ".cpp"
        row,p,neighbors = entrance(compile_walk(folder,"erosion_low"+suffix))
        start = bytes(row["code"]+[row["table"]])
        raw = check_output([compile_walk(folder,"erosion_component"+suffix)],input=start)
    line,body = raw.split(b"\n",1)
    outcome,size,*counts = line.decode().split()
    path = list(map(int,counts[5:]))
    check_replay(len(body),22*int(size),"all records")
    check_replay(body[:20],start,"root")
    edges = list(map(int,counts[:5]))
    hist = Counter((t,m) for t,m in iter_unpack("<19xBH",body))
    if outcome=="closed":
        check_replay(sum(edges),116*int(size),"complete edge count")
        check_replay(any(m==65535 for t,m in hist),False,"no success")
    elif outcome=="unknown":
        check_replay(int(size),2000001,"frontier cap")
    else:
        check_replay(outcome,"perfect","search outcome")
        table = row["table"]
        for i in path:
            q = change(*p,i)
            j,table = reference(table,scalar(p),scalar(q))
            if j is None:
                p = q
            else:
                check_replay(j!=1,True,"allowed erosion")
                table ^= 1<<j
        check_replay(scalar(p),65535,"escape")
    return dict(protocol(STUDY),source=row["sha256"],prefix=row["prefix"],neighbors=neighbors,
                outcome=outcome,size=int(size),edges=edges,path=path,
                sha256=sha256(body).hexdigest(),histogram=sorted([t,m,n] for (t,m),n in hist.items()))


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"component")
    return sum(report["edges"])
