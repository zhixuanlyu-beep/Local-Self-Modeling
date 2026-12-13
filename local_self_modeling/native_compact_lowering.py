"""A port-for-port proof for the concrete compact forecast template."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product

from .compact_forecast_equivalence import verify as verify_dag
from .evidence import check_replay
from .framework_native import choose, packet
from .framework_native_control import expose
from .framework_native_exploration_study import add_reference_ordinal
from .framework_native_formation import replicate
from .framework_native_noise_study import diamonds
from .framework_native_queue_control import unpack
from .joint_emergence import ROOT, protocol
from .native_admission_explore import fingerprint
from .native_compact_forecast import Predictor, labels
from .native_joint_emergence import reduce
from .native_reusable_controller import TEMPLATE, WORK, copying_request, package_shape, pairing_count
from .native_rule_reuse import compile_once
from .native_validation import modules
from .validation import canonical_json, read_validation

STUDY = "native-compact-lowering"


def digest(net):
    return sha256(canonical_json(fingerprint(net))).hexdigest()


def selector(net):
    menu,decoder = net.cell("g"),net.cell("g")
    net.link((menu,0),(decoder,2))
    return (decoder,0),(menu,1),(menu,2),(decoder,1)


def rebuild(Net,macros,recipe):
    graph,outputs = recipe.graph()
    net = Net()
    # Trace dependencies from outputs, allocate all consumer ports first.
    pending = list(outputs.values())
    live = set()
    while pending:
        key = pending.pop()
        if key in graph.gates and key not in live:
            live.add(key)
            pending.extend(graph.gates[key])
    producers = {}
    uses = defaultdict(list)
    for key in sorted(live):
        s,a,b = graph.gates[key]
        select,low,high,producers[key] = selector(net)
        uses[a].append(low)
        uses[b].append(high)
        uses[s].append(select)
    feedback = dict(zip(labels("out",len(recipe.state)),recipe.state))
    for name,ref in outputs.items():
        label = feedback.get(name,name.replace("after.","level."))
        uses[ref].append(net.boundary(label))
    widths = Counter()
    for ref,ports in uses.items():
        if ref in (0,1):
            for i,port in enumerate(ports):
                label = f"literal.{ref}.{i}"
                add_reference_ordinal(net,label,ref,2)
                macros.macro_connect(net,("F",label),port)
            continue
        if ref in producers:
            source = producers[ref]
        else:
            source = net.boundary("in."+ref if ref in recipe.state else ref)
        widths[len(ports)] += 1
        copies = replicate(net,macros,source,len(ports)) if len(ports)>1 else [source]
        for original,consumer in zip(copies,ports,strict=True):
            macros.macro_connect(net,original,consumer)
    net.check()
    return net,len(live),sorted(widths.items())


def check_local(Net,macros,widths):
    rows = []
    for s,a,b in product((0,1),repeat=3):
        net = Net()
        ports = selector(net)
        for port,x in zip(ports,(s,a,b)):
            net.link(port,packet(net,macros,x))
        net.link(ports[3],net.boundary("out"))
        expected = Net()
        add_reference_ordinal(expected,"out",(a,b)[s],2)
        steps,_ = reduce(net,"fifo")
        check_replay(fingerprint(net),fingerprint(expected),"selector normal form")
        rows.append([s,a,b,(a,b)[s],steps])
    copies = []
    for width,_ in widths:
        for bit in range(2):
            net,expected = Net(),Net()
            value = packet(net,macros,bit)
            roots = replicate(net,macros,value,width) if width>1 else [value]
            for i,root in enumerate(roots):
                expose(net,macros,root,str(i))
                add_reference_ordinal(expected,str(i),bit,2)
            steps,_ = reduce(net,"fifo")
            check_replay(fingerprint(net),fingerprint(expected),"fanout normal form")
            copies.append([width,bit,steps])
    return rows,copies


def copy_check(Net,macros,order,normal,recipe):
    net = compile_once(Net,macros,recipe)
    template,size = package_shape(net)
    length = size+pairing_count(net)
    copying_request(net,macros)
    for _ in range(length):
        pair = net.next_active() if order=="fifo" else next(reversed(net._active_pairs))
        net.reduce(*pair)
    net.check()
    check_replay((bool(net.active()),len(net.nodes)),(False,2*size),"complete copy")
    check_replay(package_shape(net),(template,size),"retained program")
    for name,port in zip(recipe.ports,unpack(net,macros,("F",WORK),len(recipe.ports)),strict=True):
        expose(net,macros,port,name)
    steps,_ = reduce(net,order)
    check_replay(package_shape(net),(template,size),"template after open")
    cycles,anchored,closed = fingerprint(net)
    work = tuple(row for row in anchored if row[0]!=TEMPLATE)
    check_replay((cycles,work,closed),normal,"opened working graph")
    return dict(digest=template,cells=size,copy=length,open=steps)


def evidence(upstream):
    report = protocol(STUDY)
    path = ROOT/"results/compact-forecast-equivalence.json.gz"
    report["assignments"] = verify_dag(read_validation(path))
    report["dag_sha256"] = sha256(path.read_bytes()).hexdigest()
    return certify(report,upstream,Predictor)


def certify(report,upstream,recipe):
    primitive,_,_,macros,fast = modules(upstream,report["plan"]["revision"],
                                        extra=("lafont_ic_macro_builder","ic_fast_reducer"))
    report["diamonds"] = diamonds(primitive.Net)
    Net = fast.FastNet
    actual = Net()
    for label,key in zip(recipe.state,recipe.inputs):
        actual.link(actual.boundary(label),actual.boundary(key))
    recipe.build(actual,macros)
    actual.check()
    other,live,widths = rebuild(Net,macros,recipe)
    check_replay(fingerprint(actual),fingerprint(other),"ordered open wiring")
    check_replay(sorted(actual.free),sorted(("F",p) for p in recipe.ports),"all boundaries")
    report.update(ports=len(actual.free),live=live,fanouts=[list(x) for x in widths],
                  cells=len(actual.nodes),wiring=digest(actual))
    report["selectors"],report["copies"] = check_local(Net,macros,widths)
    report["steps"] = [reduce(actual,"fifo")[0],reduce(other,"lifo")[0]]
    normal = fingerprint(actual)
    check_replay(fingerprint(other),normal,"open reduction order")
    report.update(normal=digest(actual),remaining=len(actual.nodes))
    report["orders"] = {o:copy_check(Net,macros,o,normal,recipe) for o in ("fifo","lifo")}
    return report


def verify(report,upstream):
    check_replay(report,evidence(upstream),"compositional lowering")
    return report["assignments"]
