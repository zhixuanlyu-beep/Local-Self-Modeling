"""Cross-check long streams by interpreting the port-certified Boolean graph."""

from hashlib import sha256
from itertools import chain
from subprocess import run
from tempfile import TemporaryDirectory, TemporaryFile

from .active_cell_paired_reference import replay
from .active_cell_persistence import compile_walk
from .compact_loop_reference import pack, state_word
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .native_compact_cost import compose, erase_cost
from .native_compact_loop import LATE, NEW, OLD, PREDICTED, Loop, labels
from .native_compact_lowering import certify
from .native_joint_emergence import bits
from .validation import read_validation

STUDY = "native-loop-composition"
LIMIT = 131072


def netlist(graph, outputs, recipe=Loop):
    inputs = (*recipe.state,*recipe.initial,*chain.from_iterable(LATE))
    indices = {label:i for i,label in enumerate(inputs,len(graph.gates)+2)}
    indices.update({0:0,1:1})
    cones = {x:{x} for x in inputs}
    cones.update({0:set(),1:set()})
    rows = []
    for key,args in graph.gates.items():
        rows.append([indices[x] for x in args])
        cones[key] = set.union(*(cones[x] for x in args))
        indices[key] = len(rows)+1
    stages = []
    for i,group in enumerate(recipe.audit):
        used = set.union(*(cones[outputs[x]] for x in group))
        check_replay(used.intersection(chain.from_iterable(LATE[i:])),set(),"late input")
        stages.append(sorted(used))
    read = (*OLD,*NEW,"request","enabled","veto","keep",*PREDICTED,*labels("out",len(recipe.state)))
    rows.append([indices[outputs[x]] for x in read])
    return "".join(" ".join(map(str,row))+"\n" for row in rows).encode(),stages


def terminal(epoch):
    return state_word((epoch["cells"],epoch["outputs"],list(bits(epoch["gate"],8)),
                       epoch["latch"],list(bits(epoch["history"],17))[::-1],pack(epoch["strengths"])))


def batch(binary,reference,first,lanes,rounds,expected=None,recipe=Loop):
    graph,outputs = recipe.graph()
    program,_ = netlist(graph,outputs,recipe)
    header = f"{len(graph.gates)} {first} {lanes} {rounds}\n".encode()
    results = []
    with TemporaryFile() as stream:
        run([binary,"8"] if recipe.width==8 else [binary],input=header+program,stdout=stream,check=True)
        stream.seek(0)
        for index in range(lanes):
            seed = first+index
            raw = bytearray()
            parent = replay((reference,recipe.width,11,seed,rounds),stream=raw)
            if expected is not None:
                check_replay(parent,expected[index],"parent stream")
            epochs = []
            width = rounds*18
            for k,epoch in enumerate(parent["epochs"]):
                actual = stream.read(width)
                check_replay(actual,bytes(raw[width*k:width*(k+1)]),f"all pairs seed {seed} epoch {k}")
                word = pack(stream.read(len(recipe.state)))
                check_replay(word,terminal(epoch),"terminal memory")
                epochs.append(dict(state=word,sha256=sha256(actual).hexdigest(),
                                   **{x:epoch[x] for x in ("mask","idle","successes","timeouts",
                                                           "proposals","vetoes")}))
            results.append(dict(seed=seed,epochs=epochs))
        check_replay(stream.read(),b"","end of trace")
    return results


def streams(recipe=Loop):
    results = []
    with TemporaryDirectory() as folder, TemporaryDirectory() as other:
        binary = compile_walk(folder,"compact_loop_walk.cpp")
        reference = compile_walk(other,"active_paired_reference.cpp")
        for suffix,start,count in (("",0,32),("-check",256,64)):
            parent = read_validation(ROOT/f"results/active-cell-compact{suffix}.json.gz")
            selected, = [g for g in parent["groups"] if g["size"]==recipe.width and g["rule"]=="bit-sticky"]
            runs = selected["runs"]
            check_replay(len(runs),count,"seed coverage")
            results.extend(batch(binary,reference,start,count,LIMIT,runs,recipe))
    return results


def assemble(graph,results,upstream,recipe=Loop):
    if recipe is Loop:
        from .native_compact_loop import assemble as audit
        source = ROOT/"results/native-compact-loop.json.gz"
    else:
        from .native_eight_loop import assemble as audit
        source = ROOT/"results/native-eight-loop.json.gz"
    native = read_validation(source)
    check_replay(native,audit(native["orders"]),"native source")
    erasures = erase_cost(upstream,graph["plan"]["revision"])
    costs = compose(graph,erasures,sum(map(len,recipe.audit)))
    for name,trial in native["orders"].items():
        certified = graph["orders"][name]
        check_replay((trial["template"],trial["cells"],trial["copy"]),
                     (certified["digest"],certified["cells"],certified["copy"]),"native template")
        for row in trial["records"]:
            check_replay(trial["copy"]+sum(row["steps"]),costs[name]["total"],"measured pair")
            check_replay(row["remaining"],trial["cells"]+3*len(recipe.state),"retained packets")
    program,cones = netlist(*recipe.graph(),recipe)
    return dict(graph,native_sha256=sha256(source.read_bytes()).hexdigest(),
                program_sha256=sha256(program).hexdigest(),dependencies=cones,
                erasures=erasures,costs=costs,runs=results)


def evidence(upstream):
    return assemble(certify(protocol(STUDY),upstream,Loop),streams(),upstream)


def verify(report,upstream):
    check_replay(report,evidence(upstream),"loop packet composition and complete streams")
    return len(report["runs"])*2*LIMIT
