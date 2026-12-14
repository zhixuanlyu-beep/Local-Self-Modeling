"""Can a data cell carry one of the two query-time inputs to the merger?"""

from itertools import product

from .active_monotone_decoder import BITS, tick
from .evidence import check_replay
from .joint_emergence import protocol

STUDY = "active-monotone-five-code"


def scalar(nodes):
    number = 0
    for s,r,q in product(BITS,repeat=3):
        state = [0]*5
        for pulse,query in ((s,0),(r,0),(0,q),(0,q)):
            state = tick(nodes,state,pulse,query)
        number |= state[3] << (4*s+2*r+q)
    return number


def evaluate(args):
    i,j,u,v,source,l,carry,b = args
    # Truth masks over eight assignments, index 4s+2r+q.
    def gate(x,y,t):
        z = 0
        if t&1:
            z |= ~(x|y)
        if t&2:
            z |= ~x&y
        if t&4:
            z |= x&~y
        if t&8:
            z |= x&y
        return z&255
    first = (240,15,255*(l&1),255*(b&1))
    second = (gate(first[i],204,u),gate(first[j],204,v))
    merge = gate(255*(l&1),first[carry],b)
    second_l = gate(first[source],0,l)
    second = second+(second_l,merge)
    selected = gate(second[source],170,l)
    delayed = gate(second[(i,j)[carry]],0,(u,v)[carry])
    return gate(selected,delayed,b)


def circuit(args):
    i,j,u,v,source,l,carry,b = args
    return [[4+i,1,u],[4+j,1,v],[4+source,2,l],[6,4+carry,b],[7,3,0]]


def build(audit,study=STUDY):
    rows = [dict(labels=d,pairs=len({(d>>i)&3 for i in (0,2,4,6)}),count=0,witness=None)
            for d in range(256)]
    full = study!=STUDY
    data = range(4) if full else BITS
    sources = range(4) if full else (0,1,3)
    prior = [0]*256
    for args in product(data,data,range(2,16,4),range(1,16,4),sources,range(16),BITS,range(16)):
        if not (args[5]^args[7])&1:
            continue
        number = scalar(circuit(args)) if audit else evaluate(args)
        if args[0]<2 and args[1]<2 and args[4]!=2:
            prior[number] += 1
        row = rows[number]
        row["count"] += 1
        if row["witness"] is None:
            row["witness"] = circuit(args)
    if audit:
        for row in rows:
            if row["count"]:
                nodes = row["witness"]
                for s in BITS:
                    first = tick(nodes,[0]*5,s)
                    check_replay(first[:2],[s,1-s],"data signs")
                    check_replay(first[2]^first[3],1,"opposite constants")
                for s,r,q,g,h in product(BITS,BITS,BITS,BITS,range(16)):
                    state = [0]*5
                    for pulse,query in ((s,0),(r,0),(0,q),(0,q)):
                        state = tick(nodes,state,pulse,query)
                    command = tick(nodes[:4]+[[7,3,h]],state,g=g)[4]
                    label = row["labels"]>>(4*s+2*r+q)&1
                    check_replay(command,h>>(2*label+g)&1,"late command")
    if full:
        from .query_policy import source
        check_replay(prior,[r["count"] for r in source(STUDY)["rows"]],"nested domain")
        for row in rows:
            d = row["labels"]
            row["original"] = prior[d]
            row["allow_inversion"] = row["count"]+rows[255-d]["count"]
    return dict(protocol(study),rows=rows)


def evidence(study=STUDY):
    return build(False,study)


def verify(report,study=STUDY):
    check_replay(report,build(True,study),"five-cell recurrent code")
    return sum(r["count"] for r in report["rows"])
