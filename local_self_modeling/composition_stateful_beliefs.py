"""Exhaustive developmental witness for probes that can move the hidden state."""
from collections import deque
import json

PROBES = ("read", "quiet")


def step(node, probe):
    """Mode law, current swap bit, has a first-read latch fired."""
    law,q,fired=node
    receipt=q if probe=="read" else None
    flip=(law=="always" or
          (law=="on_read" and probe=="read") or
          (law=="first_read" and probe=="read" and not fired))
    if law=="first_read" and probe=="read":
        fired=True
    return receipt,(law,q^int(flip),fired)


def successors(belief, probe):
    out={}
    for n in belief:
        receipt,nxt=step(n,probe)
        out.setdefault(receipt,set()).add(nxt)
    return {a:frozenset(v) for a,v in out.items()}


def solve(laws, probes=PROBES):
    initial=frozenset((law,q,False) for law in laws for q in (0,1))
    graph={}
    pending=deque([initial])
    while pending:
        b=pending.popleft()
        if b in graph:
            continue
        graph[b]={a:successors(b,a) for a in probes}
        pending.extend(h for branches in graph[b].values() for h in branches.values() if h not in graph)
    ranks={b:0 for b in graph if len({q for _,q,_ in b})==1}
    while True:
        new={}
        for b,choices in graph.items():
            if b in ranks: continue
            complete=[(1+max(ranks[v] for v in outcomes.values()),a)
                      for a,outcomes in choices.items() if all(v in ranks for v in outcomes.values())]
            if complete: new[b]=min(complete)[0]
        if not new: break
        ranks.update(new)
    def flat(b): return sorted([list(v) for v in b])
    post=graph[initial]["read"][0] if "read" in probes else frozenset()
    return {"guaranteed_probe_count":ranks.get(initial),"reachable_beliefs":len(graph),
            "unresolved_beliefs":len(graph)-len(ranks),"after_first_read_zero":flat(post)}


def main():
    suites={"known_static":solve(("hold",)),"static_or_every_step_flip":solve(("hold","always")),
            "static_or_flip_on_read":solve(("hold","on_read")),
            "static_or_flip_once_on_read":solve(("hold","first_read")),
            "mixed_four_laws":solve(("hold","always","on_read","first_read")),
            "no_visible_result":solve(("hold",),("quiet",))}
    print(json.dumps(suites,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
