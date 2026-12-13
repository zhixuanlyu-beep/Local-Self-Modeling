"""Sparse permissions need not have a common enabling state."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .active_cell_erosion_map import (ROOT, PAIRS, RULES, SEEDS, check_replay, compare,
                                      compile_walk, experiment, hit, protocol, read_validation)

STUDY = "active-cell-erosion-sparse"


def distances(audit):
    result = []
    for arm in (23,24):
        rows = []
        for j in range(4):
            if audit:
                targets = [w for w in range(16) if all(
                    bool(w&(1<<k))==(k!=(j if arm==23 else 0)) for k in range(4))]
                values = [0 if w in targets else None for w in range(16)]
                queue = deque(targets)
                while queue:
                    word = queue.popleft()
                    for k in range(4):
                        other = word^(1<<k)
                        if values[other] is None:
                            values[other] = values[word]+1
                            queue.append(other)
            else:
                target = 15-(1<<j) if arm==23 else 14
                values = [(target^w).bit_count() for w in range(16)]
            rows.append(values)
        result.append(dict(arm=arm,distances=rows,worst=max(map(max,rows)),
                           common=[w for w in range(16) if all(row[w]==0 for row in rows)]))
    return result


def summarize(runs):
    states = dict(absent=[],neither=[],gain=[],loss=[],both=[])
    signs = [[],[],[]]
    for row in runs:
        other = row["intervention"]
        if other is None:
            check_replay(row["first"],None,"no permitted clear")
            states["absent"].append(row["seed"])
            continue
        key = ("neither","gain","loss","both")[2*int(hit(row))+int(hit(other))]
        states[key].append(row["seed"])
        delta = sum(y["successes"]-x["successes"] for x,y in zip(
            row["epochs"],other["epochs"],strict=True))
        signs[1+(delta>0)-(delta<0)].append(row["seed"])
    return dict(paired=states,success_change=signs)


def build(audit):
    parent = read_validation(ROOT/"results/active-cell-erosion-map.json.gz")["groups"]
    controls = read_validation(ROOT/"results/active-cell-erosion.json.gz")["groups"]
    groups = []
    with TemporaryDirectory() as f, TemporaryDirectory() as g, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(f,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        reader = compile_walk(g,"erosion_map_audit.cpp")
        for i,n in enumerate((5,8)):
            for arm,name in enumerate((*RULES,"missing-address","fixed-14"),20):
                jobs = [(binary,reader,audit,n,arm,seed,PAIRS,True) for seed in SEEDS]
                runs = list(pool.map(experiment,jobs))
                if arm<=22:
                    earlier = parent[3*i+arm-20]
                    for row,old in zip(runs,earlier["runs"],strict=True):
                        check_replay(dict(row,intervention=row["intervention"] if hit(row) else None),
                                     old,"registered base")
                controls_hit = {controls[j]["rule"]:compare(runs,controls[j]["runs"])
                                for j in (3*i+1,3*i+2)}
                groups.append(dict(size=n,rule=name,runs=runs,controls=controls_hit,**summarize(runs)))
    return dict(protocol(STUDY),groups=groups,certificate=distances(audit))


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"sparse permissions and all interventions")
    return sum(1+int(r["intervention"] is not None)
               for g in report["groups"] for r in g["runs"])*2*PAIRS*32
