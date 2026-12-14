"""Compile the whole five-cell paired task, edit gate and forecast into one IC template."""

from functools import reduce as fold
from itertools import chain

from .native_compact_forecast import Predictor, labels, PREDICTED, OLD, NEW, NOISE, STATE as LEVELS
from .native_joint_emergence import Circuit, move

STUDY = "native-compact-loop"
WIDTHS = (4,4,4)*5+(3,)*4
PROGRAM = labels("circuit",sum(WIDTHS))
GATE = labels("gate",8)
HISTORY = labels("history",17)
MEMORY = (*PROGRAM,*GATE,"held",*HISTORY,*LEVELS)
PROPOSAL = labels("edit",124)
BODY = labels("body",8)
INITIAL = (*BODY,*PROPOSAL,*NOISE,"drift")
LATE = tuple(labels(stage,2) for stage in ("q","g","nextq","nextg"))
AUDIT = (labels("before",44),labels("queried",40),
         (*OLD,"request","enabled",*PREDICTED,*labels("candidate",44),*labels("action",16)),
         labels("nextqueried",40),(*NEW,*labels("nextaction",16),"veto","keep"))


class Shared(Circuit):
    def __init__(self):
        super().__init__()
        self.cache = {}

    def mux(self, select, low, high):
        key = select,low,high
        if key not in self.cache:
            self.cache[key] = super().mux(*key)
        return self.cache[key]


def fields(word,n=5):
    start = 0
    for width in (4,)*(3*n)+(3,)*4:
        yield word[start:start+width]
        start += width


def evaluate(c, program, queries, goals, n=5):
    data = list(fields(program,n))
    socket, command, release, deploy = data[-4:]

    def read(values, address):
        return c.lookup([*values,*([0]*((1<<len(address))-len(values)))],address)

    def tick(state, reply=0, q=0, goal=0):
        sources = [0,reply,q,goal,*state]
        return [c.lookup(data[k+2],(read(sources,data[k+1]),read(sources,data[k])))
                for k in range(0,3*n,3)]

    frozen, pregoal, actions, outcomes, probes = [],[],[],[],[]
    for a,b in zip(BODY[::2],BODY[1::2]):
        receipt = c.invert(a)
        first = tick([0]*n,receipt)
        early = read(first,release)
        port = read(first,socket)
        route = read(first,command)
        second = c.invert(c.xor(route,c.mux(port,a,b)))
        last = tick(first,second)
        state = [c.mux(early,y,x) for x,y in zip(first,last)]
        ready = read(state,release)
        issued = c.invert(early)
        frozen.extend((receipt,early,c.both(issued,port),c.both(issued,route),
                       c.both(issued,second),ready,*(c.both(ready,x) for x in state)))
        probes.extend([receipt]*4)
        for q in queries:
            hidden = tick(tick(state,q=q),q=q)
            pregoal.extend(c.both(ready,x) for x in hidden)
            effect = c.xor("drift",c.mux(q,a,b))
            for g in goals:
                answer = read(tick(hidden,goal=g),deploy)
                actions.append(c.both(ready,answer))
                outcomes.append(c.both(ready,c.invert(c.xor(answer,c.xor(effect,g)))))
    return frozen,pregoal,actions,outcomes,probes


def decision(c, old, probes, proposals=PROPOSAL):
    gate = list(GATE[:4])
    h = "held"
    history = list(HISTORY)
    request = 0
    for success,receipt in zip(old,probes):
        same = 0
        options = []
        for i,past in enumerate(history):
            if i==0:
                same = c.invert(c.xor(receipt,past))
            else:
                same = c.either(same,c.invert(c.xor(receipt,past)))
            if i>=1:
                options.append(same)
        matched = c.lookup(options,GATE[4:])
        history = [receipt,*history[:-1]]
        for x in (success,matched):
            h = c.mux(request,c.lookup(gate,(x,h)),h)
            clear = c.both(c.invert(request),h)
            gate[2] = c.mux(c.both(clear,x),gate[2],0)
            gate[3] = c.mux(c.both(clear,c.invert(x)),gate[3],0)
            request = c.either(request,c.invert(h))
    # Both circuits start at zero and receive the same body schedule.
    for receipt in probes:
        history = [receipt,*history[:-1]]
    updated = [c.xor(x,c.both(request,y)) for x,y in zip((*gate,*GATE[4:]),proposals[-8:])]
    return request,updated,h,history


def edit(c,request,n=5,program=PROGRAM,proposals=PROPOSAL):
    updated = []
    offset = 0
    for k,word in enumerate(fields(program,n)):
        if k<3*n and k%3==2:
            updated.extend(c.xor(x,c.both(request,y)) for x,y in zip(word,proposals[offset:offset+4]))
            offset += 4
        else:
            count = n+3 if k<3*n else n-1
            choices = proposals[offset:offset+count]
            offset += count
            chosen = c.both(request,fold(c.either,choices))
            rank = [fold(c.either,(v for i,v in enumerate(choices) if i>>j&1),0)
                    for j in range(len(word))]
            value = c.add(rank,c.compare(rank,word,1))
            updated.extend(c.mux(chosen,x,y) for x,y in zip(word,value))
    enabled = c.both(request,fold(c.either,proposals[:-8]))
    return enabled,updated


def forecast(c,enabled,old,trial):
    # Inline the audited predictor DAG. Only its wiring is supplied by the host.
    graph,outputs = Predictor.graph()
    refs = dict(zip((*OLD,*NEW),(*old,*trial)))
    refs["enabled"] = enabled
    for key,args in graph.gates.items():
        refs[key] = c.mux(*(refs.get(x,x) for x in args))
    return [refs[outputs[k]] for k in (*PREDICTED,"veto",*labels("after",4))]


class Loop:
    width = 5
    program, proposals, initial, audit = PROGRAM, PROPOSAL, INITIAL, AUDIT
    state = MEMORY
    inputs = tuple("in."+x for x in MEMORY)
    ports = (*inputs,*MEMORY,*INITIAL,*chain.from_iterable(LATE),*chain.from_iterable(AUDIT))

    @classmethod
    def graph(cls):
        n,program = cls.width,cls.program
        c = Shared()
        before,hidden,actions,old,probes = evaluate(c,program,*LATE[:2],n)
        request,gate,h,history = decision(c,old,probes,cls.proposals)
        enabled,candidate = edit(c,request,n,program,cls.proposals)
        after,hidden2,actions2,new,_ = evaluate(c,candidate,*LATE[2:],n)
        result = forecast(c,enabled,old,new)
        veto = result[16]
        keep = c.both(request,c.invert(veto))
        retained = [c.mux(keep,x,y) for x,y in zip(program,candidate)]
        stages = (before,hidden,(*old,request,enabled,*result[:16],*after,*actions),
                  hidden2,(*new,*actions2,veto,keep))
        outputs = {}
        for names,values in zip(cls.audit,stages,strict=True):
            outputs.update(zip(names,values,strict=True))
        outputs.update(zip(labels("out",len(cls.state)),(*retained,*gate,h,*history,*result[17:]),strict=True))
        return c,outputs

    @classmethod
    def build(cls,net,macros):
        c,outputs = cls.graph()
        c.lower(net,macros,outputs)
        move(net,macros,labels("out",len(cls.state)),cls.state)


def schedule():
    # Seed 15's archived structure encoded as individual changes from zero.
    target = (3,5,6,6,7,9,7,2,2,8,1,9,7,8,9,4,3,0,0)
    edits = []
    for i,x in enumerate(target):
        if i==2 or not x:
            continue
        if i>=15:
            edits.append(100+4*(i-15)+x-1)
        elif i%3==2:
            edits.extend(20*(i//3)+16+j for j in range(4) if x>>j&1)
        else:
            edits.append(20*(i//3)+8*(i%3)+x-1)
    return ([(m,1,0) for m in edits+[18,17,120,121,122,123,119,117,0,0]]
            +[(0,0,1),(88,1,1),(0,1,1),(0,1,1)])


def input_bits(edit_id,noise,drift,count=124):
    from .native_joint_emergence import bits
    if not (0<=edit_id<count and 0<=noise<4096 and drift in (0,1)):
        raise ValueError("invalid exogenous input")
    return (0,0,0,1,1,0,1,1,*bits(1<<edit_id,count),*bits(noise,12),drift)


def execute(job, recipe=Loop):
    from .native_validation import modules
    from .native_rule_reuse import compile_once
    from .framework_native import packet
    from .framework_native_control import expose, supply
    from .framework_native_queue_control import unpack
    from .native_bounded import erase
    from .native_joint_emergence import reduce, read_word
    from .native_reusable_controller import WORK, copying_request, pairing_count, package_shape
    from .evidence import check_replay
    from .compact_loop_reference import blank, step

    upstream,revision,order,sequence = job
    _,_,_,macros,fast = modules(upstream,revision,extra=("lafont_ic_macro_builder","ic_fast_reducer"))
    net = compile_once(fast.FastNet,macros,recipe)
    signature,size = package_shape(net)
    copies = size+pairing_count(net)
    for name in recipe.state:
        expose(net,macros,packet(net,macros,0),name)
    records = []
    scalar = blank(recipe.width)
    for index,event in enumerate(sequence):
        copying_request(net,macros)
        peak = len(net.nodes)
        for _ in range(copies):
            pair = net.next_active() if order=="fifo" else next(reversed(net._active_pairs))
            net.reduce(*pair)
            peak = max(peak,len(net.nodes))
        net.check()
        check_replay(bool(net.active()),False,"completed copy")
        check_replay(len(net.nodes),2*size+3*len(recipe.state),"template and work graphs")
        opened = dict(zip(recipe.ports,unpack(net,macros,("F",WORK),len(recipe.ports)),strict=True))
        for name,label in zip(recipe.state,recipe.inputs):
            macros.macro_connect(net,("F",name),opened[label])
            expose(net,macros,opened[name],name)
        for label in chain(recipe.initial,*LATE,*recipe.audit):
            expose(net,macros,opened[label],label)
        observed = []
        costs = []
        for names,values,read in zip((recipe.initial,*LATE),(input_bits(*event,count=len(recipe.proposals)),*((0,1),)*4),recipe.audit,strict=True):
            for label,bit in zip(names,values,strict=True):
                supply(net,macros,label,bit)
            count,built = reduce(net,order)
            costs.append(count)
            peak = max(peak,built)
            observed.append(read_word(net,read))
        for name in chain.from_iterable(recipe.audit):
            erase(net,macros,name)
        count,built = reduce(net,order)
        costs.append(count)
        peak = max(peak,built)
        observed.append(read_word(net,recipe.state))
        net.next_active()  # discard exhausted scheduling entries in either order
        check_replay((net.cycles,len(net.nodes)),(0,size+3*len(recipe.state)),"cleanup")
        check_replay(package_shape(net),(signature,size),"sealed template")
        scalar,expected = step(scalar,*event)
        check_replay(observed,expected,f"pair {index+1} all ports")
        records.append(dict(ports=observed,steps=costs,peak=peak,remaining=len(net.nodes)))
    return dict(template=signature,cells=size,copy=copies,records=records)


def controls():
    """Bit-parallel DAG controls include disabled and previously unseen old wiring."""
    from .compact_loop_reference import blank,step

    state = blank()
    cases = [("blank",state,0)]
    for i,event in enumerate(schedule(),1):
        state,_ = step(state,*event)
        if i==21:
            cases.append(("formed",state,0))
        if i==29:
            cases.extend([("stable",state,0),("inverted",state,1)])
        if i==33:
            cases.extend([("restored",state,1),("returned",state,0)])
    return check_proposals(Loop,cases)


def check_proposals(recipe,cases):
    from hashlib import sha256
    from .compact_loop_reference import step,state_word,pack
    from .evidence import check_replay
    from .native_joint_emergence import bits
    from .validation import canonical_json

    c,outputs = recipe.graph()
    names = (*recipe.state,*recipe.initial,*chain.from_iterable(LATE))
    fields = (*recipe.audit,labels("out",len(recipe.state)))
    rows = []
    for name,source,drift in cases:
        trials = [(m,r,drift) for m in range(len(recipe.proposals)) for r in (0,4095)]
        states = bits(state_word(source),len(recipe.state))
        data = [(*states,*input_bits(*event,count=len(recipe.proposals)),0,1,0,1,0,1,0,1) for event in trials]
        values = {label:pack(column) for label,column in zip(names,zip(*data),strict=True)}
        values[0],values[1] = 0,(1<<len(trials))-1
        for key,(s,a,b) in c.gates.items():
            values[key] = values[a] ^ (values[s] & (values[a]^values[b]))
        answers = []
        for i,event in enumerate(trials):
            actual = [pack([values[outputs[wire]]>>i&1 for wire in group]) for group in fields]
            _,expected = step(source,*event)
            check_replay(actual,expected,f"{name} proposal {event}")
            answers.append(actual)
        rows.append(dict(name=name,cases=len(answers),sha256=sha256(canonical_json(answers)).hexdigest()))
    return rows


def assemble(orders):
    from .joint_emergence import protocol
    from .compact_loop_reference import blank,step
    from .evidence import check_replay
    stream = schedule()
    for order in ("fifo","lifo"):
        scalar = blank()
        rows = orders[order]["records"]
        check_replay(len(rows),len(stream),"complete paired lifetime")
        for event,row in zip(stream,rows):
            scalar,expected = step(scalar,*event)
            check_replay(row["ports"],expected,"complete scalar replay")
        for i in (27,28,31,32):
            ports = rows[i]["ports"]
            check_replay([ports[2]&131071,ports[4]&65535],[65535,65535],"stable suffix")
        check_replay(rows[29]["ports"][4]>>32,1,"drift veto")
        check_replay(rows[30]["ports"][4]>>32,2,"post-drift retention")
    check_replay(orders["fifo"]["template"],orders["lifo"]["template"],"same initial network")
    return dict(protocol(STUDY),events=list(map(list,stream)),controls=controls(),orders=orders)


def evidence(upstream):
    from concurrent.futures import ProcessPoolExecutor
    from .joint_emergence import protocol
    version = protocol(STUDY)["plan"]["revision"]
    names = ("fifo","lifo")
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = pool.map(execute,[(upstream,version,name,schedule()) for name in names])
        return assemble(dict(zip(names,runs,strict=True)))


def verify(report,upstream):
    from .evidence import check_replay
    check_replay(report,assemble(report["orders"]),"loop controls")
    check_replay(report,evidence(upstream),"upstream full loop")
    return len(report["events"])
