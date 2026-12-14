"""Six-node label recovery under first-response sharing constraints."""

from itertools import product

from .evidence import check_replay
from .joint_emergence import protocol

STUDY = "active-monotone-decoder"
BITS = (0,1)


def table(fn):
    return sum(int(fn(x,y))<<(2*x+y) for x,y in product(BITS,repeat=2))


def gates(mode,a,b):
    # Ordinary mux, X xor (q and Y), or (not q and X) xor Y.
    def left(x,q):
        return (x^a) & int(mode==1 or q==0)
    def right(y,q):
        return (y^b) & int(mode==2 or q==1)
    p = left(0,0)
    r = 1^right(0,0)
    return [[4,2,table(lambda x,q:left(x,q)^p)],
            [5,2,table(lambda y,q:right(y,q)^r)],
            [6,7,table(lambda x,y:(x^p)^(y^r))]]


def catalogs(early,audit):
    old,late = {},{}
    modes = (0,1,2)
    u0 = 2 if early in (None,0) else 1
    options = product(BITS,BITS,range(4),range(4),range(4) if early is not None else (1,))
    for i,j,hi,hj,v0 in options:
        u,v = u0+4*hi,v0+4*hj
        first = [(u>>s&1,v>>s&1) for s in BITS]
        second = {}
        for s,r in product(BITS,repeat=2):
            x = first[s]
            second[s,r] = (u>>(2*x[i]+r)&1,v>>(2*x[j]+r)&1)
        for mode,a,b in product(modes,BITS,BITS):
            def decode(pair,q):
                x,y = pair[0]^a,pair[1]^b
                if audit:
                    return ((x,y),(x,x^y),(x^y,y))[mode][q]
                return (x & int(mode==1 or not q)) ^ (y & int(mode==2 or q))
            key = tuple(decode(first[s] if early==s else second[s,r],q)
                        for s,r,q in product(BITS,repeat=3))
            code = (i,j,u,v,mode,a,b)
            target = (key,mode==0)
            old.setdefault(target,code)
            if early is None or all(decode(second[early,r],q)==key[4*early+2*r+q]
                                    for r,q in product(BITS,repeat=2)):
                late.setdefault(target,code)
    return old,late


def circuit(code):
    if code is None:
        return None
    i,j,u,v,mode,a,b = code
    return [[4+i,1,u],[4+j,1,v],*gates(mode,a,b),[8,3,0]]


def tick(nodes,state,r=0,q=0,g=0):
    inputs = [0,r,q,g]+state
    return [t//(2**(2*inputs[x]+inputs[y]))%2 for x,y,t in nodes]


def replay(nodes,key,early,both):
    for s,r,q in product(BITS,repeat=3):
        first = tick(nodes,[0]*6,s)
        check_replay(first[:1]+first[2:4],[int(s!=early) if early is not None else s,0,1],"initial")
        if early is None:
            check_replay(first[1],1-s,"opposite signal")
        second = tick(nodes,first,r)
        states = [second] if s!=early else [first,second] if both else [first]
        for state in states:
            x = tick(nodes,tick(nodes,state,q=q),q=q)
            label = key[4*s+2*r+q]
            for h,g in product(range(16),BITS):
                output = tick(nodes[:-1]+[[8,3,h]],x,g=g)[5]
                check_replay(output,h>>(2*label+g)&1,"late command")


def build(audit):
    rows = []
    for early in (None,0,1):
        old,late = catalogs(early,audit)
        for number in range(256):
            key = tuple(number>>k&1 for k in range(8))
            dep = [any(key[4*s+q]!=key[4*s+2+q] for s in BITS) for q in BITS]
            if early is not None and key[4*early:4*early+2]!=key[4*early+2:4*early+4]:
                continue
            mux = circuit(old.get((key,True)))
            def find(bank):
                return circuit(bank.get((key,True),bank.get((key,False))))
            chosen = find(old)
            stable = find(late)
            if early is None:
                check_replay(mux is not None,all(dep),"ordinary mux row condition")
                check_replay(chosen is not None,any(dep),"difference code")
            if audit:
                if chosen:
                    replay(chosen,key,early,False)
                if stable and early is not None:
                    replay(stable,key,early,True)
            rows.append(dict(early=early,labels=number,dependent=dep,ordinary=mux,
                             circuit=chosen,delayed=stable))
    return dict(protocol(STUDY),rows=rows)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"first signals and all late responses")
    return len(report["rows"])
