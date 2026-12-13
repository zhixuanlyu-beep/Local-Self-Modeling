"""A sealed native controller with an observable pre-trial forecast boundary."""

from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal
from .framework_native_queue_control import unpack
from .joint_emergence import protocol
from .native_admission_explore import rooted
from .native_bounded import erase
from .native_joint_emergence import Circuit, bits, move, read_word, reduce
from .native_reusable_controller import WORK, copying_request, package_shape, pairing_count
from .native_rule_reuse import compile_once
from .native_validation import modules

STUDY = "native-compact-forecast"


def labels(name, n):
    return tuple(f"{name}.{i}" for i in range(n))


STATE = labels("level",4)
OLD = labels("old",16)
NEW = labels("trial",16)
NOISE = labels("noise",12)
PREDICTED = labels("predicted",16)


class Predictor:
    state = STATE
    inputs = tuple("in."+key for key in STATE)
    ports = (*inputs,*STATE,"enabled",*OLD,*NEW,*NOISE,*PREDICTED,"veto")

    @staticmethod
    def graph():
        c = Circuit()
        z = 1
        outputs = {}
        visited, failed, remove = [0]*4, [0]*4, [0]*4
        veto = 0
        for a,b,label in zip(OLD,NEW,PREDICTED):
            selected = c.lookup(STATE,(a,z))
            outputs[label] = c.both("enabled",selected)
            error = c.both(outputs[label],c.invert(b))
            first = c.both(c.invert(veto),error)
            for j in range(4):
                here = c.both(a if j&1 else c.invert(a), z if j&2 else c.invert(z))
                visited[j] = c.either(visited[j],here)
                failed[j] = c.either(failed[j],c.both(here,c.invert(b)))
                remove[j] = c.either(remove[j],c.both(here,first))
            veto = c.either(veto,error)
            z = selected
        outputs["veto"] = veto
        clear = 1
        for wire in NOISE:
            clear = c.both(clear,c.invert(wire))
        after = labels("after",4)
        for j,old in enumerate(STATE):
            reinforce = c.both(visited[j],c.invert(failed[j]))
            decay = c.both(remove[j],clear)
            updated = c.mux(veto,c.either(old,reinforce),c.mux(decay,old,0))
            outputs[after[j]] = c.mux("enabled",old,updated)
        return c, outputs

    @staticmethod
    def build(net, macros):
        c, outputs = Predictor.graph()
        after = labels("after",4)
        c.lower(net,macros,outputs)
        move(net,macros,after,STATE)


def execute(mods, order, start, stream):
    primitive,_,_,macros,fast = mods
    net = compile_once(fast.FastNet,macros,Predictor)
    digest, size = package_shape(net)
    copies = size+pairing_count(net)
    for name,bit in zip(STATE,bits(start,4)):
        expose(net,macros,packet(net,macros,bit),name)
    rows = []
    for enabled,old,new,noise in stream:
        copying_request(net,macros)
        peak = len(net.nodes)
        for _ in range(copies):
            pair = net.next_active() if order=="fifo" else next(reversed(net._active_pairs))
            net.reduce(*pair)
            peak = max(peak,len(net.nodes))
        net.check()
        check_replay((bool(net.active()),len(net.nodes)),(False,2*size+12),"copied templates")
        opened = dict(zip(Predictor.ports,unpack(net,macros,("F",WORK),len(Predictor.ports))))
        for label,key in zip(STATE,Predictor.inputs):
            macros.macro_connect(net,("F",label),opened[key])
            expose(net,macros,opened[label],label)
        for label,bit in zip(("enabled",*OLD),(enabled,*bits(old,16))):
            macros.macro_connect(net,opened[label],packet(net,macros,bit))
        for label in (*NEW,*NOISE,*PREDICTED,"veto"):
            expose(net,macros,opened[label],label)
        a,first = reduce(net,order)
        forecast = read_word(net,PREDICTED)
        for label,bit in zip((*NEW,*NOISE),(*bits(new,16),*bits(noise,12))):
            supply(net,macros,label,bit)
        b,second = reduce(net,order)
        veto = read_word(net,("veto",))
        check_replay(read_word(net,PREDICTED),forecast,"forecast frozen")
        for label in (*PREDICTED,"veto"):
            erase(net,macros,label)
        c,third = reduce(net,order)
        result = read_word(net,STATE)
        check_replay(package_shape(net),(digest,size),"retained template")
        check_replay([net.cycles,len(net.nodes)],[0,size+12],"no detached cells")
        target = primitive.Net()
        for label,bit in zip(STATE,bits(result,4)):
            add_reference_ordinal(target,label,bit,2)
            check_replay(rooted(net,net.adj["F",label][0])[0],
                         rooted(target,target.adj["F",label][0])[0],"state graph")
        rows.append([forecast,veto,result,copies+a+b+c,max(peak,first,second,third),len(net.nodes)])
    return dict(template=digest,size=size,rows=rows)


def simulate(job):
    from .native_compact_forecast_reference import audit
    upstream,revision,name,start,stream = job
    mods = modules(upstream,revision,extra=("lafont_ic_macro_builder","ic_fast_reducer"))
    orders = {order:execute(mods,order,start,stream) for order in ("fifo","lifo")}
    result = dict(name=name,start=start,inputs=stream,orders=orders)
    audit(result)
    return result


def evidence(upstream):
    from concurrent.futures import ProcessPoolExecutor
    from .native_compact_forecast_reference import fixtures
    report = protocol(STUDY)
    jobs = [(upstream,report["plan"]["revision"],*case) for case in fixtures()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        report["runs"] = list(pool.map(simulate,jobs))
    return report


def verify(report,upstream):
    from .native_compact_forecast_reference import audit
    check_replay(len(report["runs"]),20,"all initial tables and receipt streams")
    for case in report["runs"]:
        audit(case)
    check_replay(report,evidence(upstream),"upstream replay")
    return sum(len(case["inputs"]) for case in report["runs"])
