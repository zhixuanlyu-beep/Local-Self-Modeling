"""One sealed IC query register. Only physical success packets drive the update."""

from concurrent.futures import ProcessPoolExecutor
from functools import reduce as fold
from hashlib import sha256

from .active_cell_hold_reference import trial
from .compact_loop_reference import pack
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_queue_control import unpack
from .native_bounded import erase
from .native_compact_cost import compose, erase_cost
from .native_compact_loop import Shared, labels
from .native_compact_lowering import certify
from .native_joint_emergence import bits, move, read_word, reduce
from .native_reusable_controller import WORK, copying_request, package_shape, pairing_count
from .native_rule_reuse import compile_once
from .native_validation import modules
from .query_language import check_replay, protocol, root, tick, winners
from .query_ring import recursive

STUDY = "native-query-ring"
RECEIPTS = labels("receipt",8)
ISSUED = labels("issued",10)
AUDIT = (*ISSUED,"keep")


class Register:
    state = labels("word",10)
    inputs = tuple("in."+x for x in state)
    ports = (*inputs,*state,*RECEIPTS,*AUDIT)

    @classmethod
    def graph(cls):
        c = Shared()
        bits_in = cls.state
        outputs = dict(zip(ISSUED,bits_in))
        hold = fold(c.both,RECEIPTS)
        outputs["keep"] = hold
        # Higher sentinels override lower tentative length decodings.
        answer = [c.invert(bits_in[0]),*bits_in[1:]]
        for length in range(2,10):
            order = list(range(length))
            order[1],order[-1] = order[-1],order[1]
            odd = fold(c.xor,bits_in[:length])
            carry = odd
            branch = list(bits_in)
            for i,k in enumerate(order):
                if i==0:
                    flip = c.invert(odd)
                else:
                    prev = bits_in[order[i-1]]
                    flip = c.both(carry,prev)
                    carry = c.both(carry,c.invert(prev))
                branch[k] = c.xor(bits_in[k],flip)
            answer = [c.mux(bits_in[length],x,y) for x,y in zip(answer,branch)]
        # Test special vertices on the sentinel word, with no external phase.
        def exact(x):
            return fold(c.both,(v if x>>i&1 else c.invert(v) for i,v in enumerate(bits_in)))
        down = fold(c.either,(exact((1<<k)+2) for k in range(2,10)))
        up = fold(c.either,(exact(1<<k) for k in range(1,9)))
        for i,key in enumerate(labels("out",10)):
            value = c.mux(up,answer[i],bits_in[i-1] if i else 0)
            value = c.mux(down,value,bits_in[i+1] if i<9 else 0)
            outputs[key] = c.mux(hold,value,bits_in[i])
        return c,outputs

    @classmethod
    def build(cls,net,macros):
        graph,outputs = cls.graph()
        graph.lower(net,macros,outputs)
        move(net,macros,labels("out",10),cls.state)


def successor_map():
    seq = [int("1"+w,2) for w in recursive(9)]
    return dict(zip(seq,seq[1:]+seq[:1]))


def exhaustive():
    c,out = Register.graph()
    following = successor_map()
    size = 1022*256
    mask = (1<<size)-1
    values = {0:0,1:mask}
    for i,name in enumerate(Register.state):
        values[name] = int.from_bytes(b"".join(bytes([255*(k>>i&1)])*32 for k in range(2,1024)),"little")
    for i,name in enumerate(RECEIPTS):
        row = pack(bits(x,8)[i] for x in range(256)).to_bytes(32,"little")
        values[name] = int.from_bytes(row*1022,"little")
    for k,(s,x,y) in c.gates.items():
        values[k] = values[x] ^ (values[s] & (values[x]^values[y]))
    h = sha256()
    for i,label in enumerate((*ISSUED,"keep",*labels("out",10))):
        data = values[out[label]].to_bytes(size//8,"little")
        expected = bytearray()
        for code in range(2,1024):
            if i<10:
                lo = hi = code>>i & 1
            elif i==10:
                lo,hi = 0,1
            else:
                lo,hi = following[code]>>(i-11)&1,code>>(i-11)&1
            expected.extend(((lo*((1<<255)-1)) | (hi<<255)).to_bytes(32,"little"))
        check_replay(data,bytes(expected),label)
        h.update(data)
    return dict(cases=size,gates=len(c.gates),sha256=h.hexdigest())


def body(row,code,effect,audit=False):
    cells,wires = row["cells"],row["outputs"]
    word = bin(code)[3:]
    if not audit:
        state = root(row)
        for symbol in word:
            state = tick(cells,state,int(symbol))
        answers = [tick(cells,state,0,g)[wires[3]] for g in range(2)]
        return pack(int((answers[g]>>b&1)==(g^(effect>>b&1))) for b in range(4) for g in range(2))
    successes = []
    for b in range(4):
        frozen = trial(cells,wires,4*b,0)[1]["frozen"]
        for goal in range(2):
            old = frozen
            for q,g in [(int(s),0) for s in word]+[(0,goal)]:
                ports = [0,0,q,g]+old
                old = [t//(2**(ports[x]*2+ports[y]))%2 for x,y,t in cells]
            successes.append(int(old[wires[3]]^goal==(effect>>b&1)))
    return pack(successes)


def execute(job):
    upstream,revision,order,transfer = job
    _,_,_,macros,fast = modules(upstream,revision,extra=("lafont_ic_macro_builder","ic_fast_reducer"))
    net = compile_once(fast.FastNet,macros,Register)
    signature,size = package_shape(net)
    copies = size+pairing_count(net)
    for name,bit in zip(Register.state,bits(2,10)):
        expose(net,macros,packet(net,macros,bit),name)
    records = []
    def run(response):
        copying_request(net,macros)
        peak = len(net.nodes)
        for _ in range(copies):
            pair = net.next_active() if order=="fifo" else next(reversed(net._active_pairs))
            net.reduce(*pair)
            peak = max(peak,len(net.nodes))
        net.check()
        check_replay((bool(net.active()),len(net.nodes)),(False,2*size+30),"isolated copy")
        opened = dict(zip(Register.ports,unpack(net,macros,("F",WORK),len(Register.ports)),strict=True))
        for name,label in zip(Register.state,Register.inputs):
            macros.macro_connect(net,("F",name),opened[label])
            expose(net,macros,opened[name],name)
        for label in (*RECEIPTS,*AUDIT):
            expose(net,macros,opened[label],label)
        a,p = reduce(net,order)
        code = read_word(net,ISSUED)
        value = response(code)
        for name,bit in zip(RECEIPTS,bits(value,8)):
            supply(net,macros,name,bit)
        b,q = reduce(net,order)
        keep = read_word(net,("keep",))
        for name in AUDIT:
            erase(net,macros,name)
        c,r = reduce(net,order)
        after = read_word(net,Register.state)
        net.next_active()
        check_replay((net.cycles,len(net.nodes)),(0,size+30),"only template and register")
        check_replay(package_shape(net),(signature,size),"template invariant")
        records.append([code,value,keep,after,a,b,c,max(peak,p,q,r),len(net.nodes)])
        return value
    ends = []
    if transfer:
        row = next(x for x in winners() if len(x["cells"])==5 and x["seed"]==161)
        for effect in (6,9):
            streak = 0
            for _ in range(1023):
                value = run(lambda code:body(row,code,effect))
                streak = streak+1 if value==255 else 0
                if streak==2:
                    break
            ends.append(len(records))
    else:
        for i in range(1022):
            if i%64==0:
                run(lambda _:255)
            run(lambda _:i%255)
        ends.append(len(records))
    return dict(signature=signature,cells=size,copy=copies,ends=ends,records=records)


def inspect(data,cost,graph,transfer):
    following = successor_map()
    check_replay([data["signature"],data["cells"],data["copy"]],
                 [graph["digest"],graph["cells"],graph["copy"]],"template")
    code = 2
    index = 0
    def consume(response):
        nonlocal code,index
        before,value,keep,after,a,b,c,peak,left = data["records"][index]
        expected = code if response==255 else following[code]
        check_replay([before,value,keep,after],[code,response,int(response==255),expected],"transition")
        check_replay(a+b+c+data["copy"],cost["total"],"composed cost")
        check_replay(left,data["cells"]+30,"retained register")
        check_replay(peak>=2*data["cells"]+30,True,"two copies coexist")
        code = expected
        index += 1
    if transfer:
        row = next(x for x in winners() if len(x["cells"])==5 and x["seed"]==161)
        for effect,end in zip((6,9),data["ends"],strict=True):
            previous = False
            for _ in range(1023):
                value = body(row,code,effect,True)
                consume(value)
                if previous and value==255:
                    break
                previous = value==255
            check_replay(index,end,"epoch stop")
    else:
        for i in range(1022):
            if not i%64:
                consume(255)
            consume(i%255)
        check_replay(code,2,"cycle completed")
        check_replay(data["ends"],[index],"stress length")
    check_replay(index,len(data["records"]),"complete trace")


def evidence(upstream):
    graph = certify(protocol(STUDY),upstream,Register)
    version = graph["plan"]["revision"]
    erasures = erase_cost(upstream,version)
    costs = compose(graph,erasures,len(AUDIT))
    runs = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name,transfer in (("stress",False),("transfer",True)):
            orders = ("fifo","lifo")
            jobs = [(upstream,version,o,transfer) for o in orders]
            runs[name] = dict(zip(orders,pool.map(execute,jobs),strict=True))
            for o in orders:
                inspect(runs[name][o],costs[o],graph["orders"][o],transfer)
    return dict(graph,erasures=erasures,costs=costs,domain=exhaustive(),runs=runs)


def verify(report,upstream):
    check_replay(report,evidence(upstream),"complete native query lifecycle")
    return report["domain"]["cases"]
