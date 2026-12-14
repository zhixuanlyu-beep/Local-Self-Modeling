"""Turn one first-response obligation into a second query gate."""

from itertools import product

from .active_monotone_decoder import BITS, tick
from .active_monotone_five_bound import gate
from .active_monotone_five_code import scalar
from .evidence import check_replay
from .joint_emergence import protocol
from .query_policy import source

STUDY = "active-monotone-one-signal"


def decode(u,l,r,b,carry):
    first = 240 if u&3==2 else 15
    second = gate(first,204,u)
    memory = gate(first,0,l)
    return gate(gate(second,170,l),gate(memory,second if carry else 170,r),b)


def replay(nodes,d,f):
    for s,r,q in product(BITS,repeat=3):
        state = tick(nodes,[0]*5,s)
        if state[0]!=(f>>s&1):
            raise ValueError("wrong initial response")
        state = tick(nodes,tick(nodes,tick(nodes,state,r),q=q),q=q)
        label = d>>(4*s+2*r+q)&1
        for h,g in product(range(16),BITS):
            if tick(nodes[:4]+[[7,3,h]],state,g=g)[4]!=(h>>(2*label+g)&1):
                raise ValueError("incorrect final response")


def build(audit,study):
    carry = study!=STUDY
    prior = source("active-monotone-five-feedback")["rows"]
    missing = source("active-monotone-five-self")["missing"]
    rows = []
    for f in (2,1):
        results = {d:dict(labels=d,counts=[0,0],first=[None,None]) for d in missing}
        for u,l,r,b in product(range(f,16,4),range(16),range(16),range(16)):
            nodes = [[4,1,u],[4,2,l],[5,4 if carry else 2,r],[5,6,b],[7,3,0]]
            d = scalar(nodes) if audit else decode(u,l,r,b,carry)
            if d in results:
                entry = results[d]
                k = int(len({l&1,r&1,b&1})==2)
                entry["counts"][k] += 1
                if entry["first"][k] is None:
                    entry["first"][k] = nodes
        if audit:
            for row in prior:
                if row["witness"]:
                    # Old U,V always supply both signs. Output stays on B.
                    replay(row["witness"],row["labels"],2)
                    check_replay(row["witness"][1][2]&3,1,"second first-response sign")
                else:
                    for nodes in results[row["labels"]]["first"]:
                        if nodes:
                            replay(nodes,row["labels"],f)
        rows.append(dict(sign=f,remaining=list(results.values())))
    if carry:
        for item,previous in zip(rows,source(STUDY)["rows"],strict=True):
            item["unresolved"] = [x["labels"] for x,y in zip(item["remaining"],previous["remaining"],strict=True)
                                  if not (x["counts"][1] or y["counts"][1])]
    return dict(protocol(study),rows=rows)


def evidence(study=STUDY):
    return build(False,study)


def verify(report,study=STUDY):
    check_replay(report,build(True,study),"single first-response requirement")
    return 2*4*16**3
