"""A single cyclic walk on nonempty bounded words with no auxiliary cursor."""

from hashlib import sha256
from struct import pack

from .query_acquisition import check_replay, graph_responses, protocol, responses, scan, source, winners

STUDY = "query-ring"


def successor(code,limit):
    width = code.bit_length()-1
    if not 1<=width<=limit:
        raise ValueError("invalid sentinel word")
    high = 1<<width
    value = code-high
    if value==0 and width<limit:
        return code<<1
    if width==1:
        return code^1
    if value==2:
        return code>>1
    def swap(x):
        return x^(2+high//2) if bool(x&2)!=bool(x&(high//2)) else x
    gray = swap(value)
    # A reflected Gray path alternates the low bit and the bit immediately
    # above the lowest set bit. The exceptional terminal word was handled above.
    flip = 1 if not gray.bit_count()%2 else (gray & -gray)<<1
    return high | swap(gray^flip)


def recursive(limit,width=1):
    level = []
    for i in range(1<<width):
        s = list(format(i^(i>>1),f"0{width}b"))
        if width>1:
            s[0],s[-2] = s[-2],s[0]
        level.append("".join(s))
    if width<limit:
        level[1:1] = recursive(limit,width+1)
    return level


def ring(d):
    code = 2
    result = []
    for _ in range((1<<(d+1))-2):
        result.append(bin(code)[3:])
        code = successor(code,d)
    check_replay(code,2,"close search cycle")
    return result


def certify(d):
    words = ring(d)
    check_replay(words,recursive(d),"word-only successor")
    check_replay(len(set(words)),(1<<(d+1))-2,"all nonempty words once")
    flips = drops = appends = 0
    h = sha256()
    for w,v in zip(words,words[1:]+words[:1]):
        h.update(pack("<I",int("1"+w,2)))
        if len(w)==len(v):
            check_replay(sum(a!=b for a,b in zip(w,v)),1,"one symbol")
            flips += 1
        elif len(w)<len(v):
            check_replay(v,w+"0","append")
            appends += 1
        else:
            check_replay(w,v+"0","truncate")
            drops += 1
    return dict(limit=d,sha256=h.hexdigest(),flips=flips,appends=appends,drops=drops)


def seek(commands,start,f):
    code = start
    for t in range(1,1023):
        actions = commands[code]
        receipts = [int(((actions>>(4*g+b))&1)==(g^(f>>b&1)))
                    for b in range(4) for g in range(2)]
        if all(receipts):
            return [t,code]
        code = successor(code,9)
    check_replay(code,start,"exhausted cycle")
    return [1022,None]


def build(audit):
    proof = [certify(d) for d in range(1,17)]
    words = recursive(9) if audit else ring(9)
    codes = [int("1"+w,2) for w in words]
    parent = source("query-acquisition")["runs"]
    records = source("query-language")["runs"] if audit else [None]*len(parent)
    runs = []
    for r,old,graph in zip(winners(),parent,records,strict=True):
        check_replay((len(r["cells"]),r["seed"]),(old["size"],old["seed"]),"same circuit")
        if audit:
            values = graph_responses(graph["graph"],words)
            def find(start,f):
                steps,index = scan(values,codes.index(start),f,True)
                return [steps,None if index is None else codes[index]]
        else:
            # The nested walk may reach a child before its prefix.
            ordered = sorted(words,key=len)
            table = {int("1"+w,2):v for w,v in zip(ordered,responses(r,ordered))}
            values = [table[c] for c in codes]
            def find(start,f):
                return seek(table,start,f)
        tests = []
        for f,prev in enumerate(old["tests"]):
            first = find(2,f)
            reversal = None if first[1] is None else find(first[1],15-f)
            check_replay(first[1] is None,prev["phase"] is None,"unchanged acquisition")
            if reversal is not None:
                check_replay(reversal[1] is None,prev["reversal"][1] is None,"unchanged recovery")
            tests.append([first,reversal])
        runs.append(dict(size=old["size"],seed=r["seed"],sha256=sha256(bytes(values)).hexdigest(),
                         tests=tests))
    return dict(protocol(STUDY),cycles=proof,runs=runs)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"finite query cycle and acquisition")
    return len(report["runs"])*16
