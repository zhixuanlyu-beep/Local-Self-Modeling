"""Relax the five-cell circuit using causal restrictions at the two query ticks."""

from hashlib import sha256
from itertools import product

from .evidence import check_replay
from .joint_emergence import protocol
from .query_policy import source

STUDY = "active-monotone-five-bound"


def gate(x,y,t):
    return ((~x & ~y & -(t&1)) | (~x & y & -(t>>1&1)) |
            (x & ~y & -(t>>2&1)) | (x & y & -(t>>3&1))) & 255


def combine(x,y,t,audit):
    if not audit:
        return gate(x,y,t)
    return sum(((t >> (2*((x>>k)&1)+((y>>k)&1)))&1)<<k for k in range(8))


def masks(audit):
    # U and V have forced low rows. At tick 2 any source is constant,
    # s or its complement. External and output sources cannot retain a
    # varying carry at tick 3, so only their tick-2 effects are needed.
    seen = set()
    bit = lambda x,y,t: combine(x,y,t,audit)
    for x,l,carry,b in product(range(4),range(16),range(2),range(16)):
        first = (240,15,255*(l&1),255*(b&1),0,255)
        l2 = bit(first[x],0,l)
        b2 = bit(first[2],first[carry],b)
        options = [[(src,tab,bit(first[src],204,tab)) for src in range(6)
                    for tab in range(2-i,16,4)] for i in range(2)]
        for u,v in product(*options):
            prev,t,_ = (u,v)[carry]
            if prev>=4:
                continue
            second = (u[2],v[2],l2,b2)
            left = bit(second[x],170,l)
            right = bit(second[prev],0,t)
            seen.add((left,right,b))
    return seen


def additional(audit):
    # B receives L and either its own prior value or the output H.
    # H may use any fixed unary response to B while goal is zero.
    for x,l,b in product(range(4),range(16),range(16)):
        first = (240,15,255*(l&1),255*(b&1),0,255)
        l2 = combine(first[x],0,l,audit)
        values = {combine(m,204,t,audit) for m in first
                  for t in range(2-x,16,4)} if x<2 else {l2}
        for v1,v2,h in [(first[3],None,None)]+list(product((0,255),(0,255),range(16))):
            b2 = combine(first[2],v1,b,audit)
            if h is None:
                right = combine(l2,b2,b,audit)
            else:
                b3 = combine(l2,v2,b,audit)
                # Its third-tick output can vary, but H at that
                # tick still sees B at tick two.
                if b3 not in (0,15,240,255):
                    raise ValueError("third-tick merger used information other than s")
                right = combine(b2,0,h,audit)
            for old in ({b2} if x==3 else values):
                yield combine(old,170,l,audit),right,b


def build(audit,study):
    available = masks(audit)
    if study!=STUDY:
        available.update(additional(audit))
    counts = [0]*256
    digest = sha256()
    for x,y,t in sorted(available):
        digest.update(bytes((x,y,t)))
        counts[combine(x,y,t,audit)] += 1
    lower = source("active-monotone-five-constants")["rows"]
    six = source("active-monotone-decoder")["rows"]
    missing = []
    extra = []
    for d,row in enumerate(lower):
        realized = bool(sum(row["counts"]))
        if row["labels"]!=d:
            raise ValueError("out-of-order labels")
        if len({d>>i&3 for i in (0,2,4,6)})>=3 and realized:
            check_replay(counts[d]>0,True,"relaxation includes all known multi-label cases")
        if not realized and counts[d]:
            extra.append(d)
        if not realized and not counts[d] and not counts[255-d]:
            check_replay(six[d]["circuit"] is not None,True,"six-node witness")
            missing.append(d)
    return dict(protocol(study),inputs=len({(x,y) for x,y,t in available}),triples=len(available),
                sha256=digest.hexdigest(),counts=counts,extra=extra,missing=missing)


def evidence(study=STUDY):
    return build(False,study)


def verify(report,study=STUDY):
    check_replay(report,build(True,study),"five-cell causal relaxation")
    return report["triples"]
