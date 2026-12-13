"""Finite-state reference and a direct check of restricted output diagrams."""

from functools import lru_cache

from .evidence import check_replay, EvidenceError


def roots(manager):
    def join(pos, low, high):
        return tuple(manager.branch(pos,a,b) for a,b in zip(low,high,strict=True))

    def word(v):
        return tuple(v>>i&1 for i in range(4))

    @lru_cache(None)
    def follow(table, t, prior, visited, failed, first):
        if t==16:
            if first<0:
                return (0,*word(table|(visited & ~failed)))
            same = word(table)
            changed = word(table^(1<<first))
            for pos in reversed(range(37,49)):
                changed = join(pos,changed,same)
            return (1,*changed)

        def incumbent(bit):
            j = 2*prior+bit
            z = table>>j&1

            def trial(success):
                if first>=0 or (z and not success):
                    error = first if first>=0 else j
                    return follow(table,t+1,z,0,0,error)
                return follow(table,t+1,z,visited|1<<j,failed if success else failed|1<<j,-1)
            return (z,*join(6+2*t,trial(0),trial(1)))
        return join(5+2*t,incumbent(0),incumbent(1))

    def initial(k,table):
        if k==4:
            return join(4,(0,)*17+word(table),follow(table,0,1,0,0,-1))
        return join(k,initial(k+1,table),initial(k+1,table|1<<k))
    return initial(0,0)


def verify_by_restriction():
    from .compact_forecast_equivalence import Diagrams, lower, Predictor
    manager = Diagrams()
    diagram = lower(manager,*Predictor.graph())
    for _,inputs in diagram[:16]:
        if any(x.startswith(("trial.","noise.")) for x in inputs):
            raise EvidenceError("late data in forecast cone")

    def assign(roots,pos,bit):
        reduced = []
        for node in roots:
            at,left,right = manager.nodes[node]
            if at<pos:
                raise EvidenceError("unconsumed input")
            reduced.append((left,right)[bit] if at==pos else node)
        return tuple(reduced)

    @lru_cache(None)
    def finish(nodes,pos,expected,normal):
        if pos==49:
            check_replay(nodes,expected,"final level bits")
        else:
            finish(assign(nodes,pos,0),pos+1,expected,normal)
            finish(assign(nodes,pos,1),pos+1,normal,normal)

    @lru_cache(None)
    def check(nodes,table,prior,learned,bad):
        t = 21-len(nodes)
        if t==16:
            check_replay(nodes[0],int(bad>=0),"veto")
            updated = list(table)
            if bad<0:
                for i,flag in enumerate(learned):
                    if flag==1:
                        updated[i]=1
                finish(nodes[1:],37,tuple(updated),tuple(updated))
            else:
                updated[bad]=0
                finish(nodes[1:],37,tuple(updated),table)
            return
        for old in (0,1):
            j = prior*2+old
            pred = table[j]
            remaining = assign(nodes,5+2*t,old)
            check_replay(remaining[0],pred,"early prediction")
            for trial in (0,1):
                flags = list(learned)
                if bad<0:
                    flags[j] = min(flags[j],trial)
                error = j if bad<0 and pred and not trial else bad
                check(assign(remaining[1:],6+2*t,trial),table,pred,
                      tuple(flags) if error<0 else (),error)

    for code in range(16):
        table = tuple(map(int,f"{code:04b}"))
        nodes = tuple(node for node,_ in diagram)
        for index,bit in enumerate(table):
            nodes = assign(nodes,index,bit)
        check_replay(assign(nodes,4,0),(0,)*17+table,"disabled identity")
        check(assign(nodes,4,1),table,1,(2,)*4,-1)
