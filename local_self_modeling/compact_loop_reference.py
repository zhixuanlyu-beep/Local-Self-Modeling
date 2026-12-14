"""Scalar reconstruction of every probe, hidden value, mutation and retention."""

from .active_cells_reference import change
from .native_compact_forecast_reference import update


def encode(numbers,widths):
    return [number>>k&1 for number,width in zip(numbers,widths,strict=True) for k in range(width)]


def pack(data):
    return sum(x<<i for i,x in enumerate(data))


def run_tasks(nodes,wires,drift):
    early,late,commands,successes = [],[],[],[]
    def tick(state,s=0,q=0,g=0):
        x = [0,s,q,g]+state
        return [table>>(x[a]*2+x[b])&1 for a,b,table in nodes]
    for body in ((0,0),(0,1),(1,0),(1,1)):
        first = int(body[0]==0)
        values = tick([0]*len(nodes),first)
        once = values[wires[2]]
        port = cmd = second = 0
        if not once:
            port,cmd = (values[i] for i in wires[:2])
            second = int(body[port]==cmd)
            values = tick(values,second)
        ready = values[wires[2]]
        early.extend([first,once,port,cmd,second,ready]+(values if ready else [0]*len(nodes)))
        for query in range(2):
            state = tick(tick(values,q=query),q=query)
            late.extend(state if ready else [0]*len(nodes))
            for goal in range(2):
                action = tick(state,g=goal)[wires[3]]
                commands.append(action if ready else 0)
                successes.append(int(ready and action^body[query]^drift==goal))
    return early,late,commands,successes


def blank(n=5):
    return [[0]*3 for _ in range(n)],[0]*4,[0]*8,0,[0]*17,0


def state_word(state):
    nodes,wires,gate,h,history,table = state
    return pack(encode(sum(nodes,[])+wires,[4]*(3*len(nodes))+[3]*4)+gate+[h]+history[::-1]+encode([table],[4]))


def step(state, move, noise, inverted):
    nodes,wires,gate,h,history,table = state
    gate = gate.copy()
    history = history.copy()
    before,hidden,action,a = run_tasks(nodes,wires,inverted)
    width = 2+pack(gate[4:])
    request = False
    for t in range(32):
        bit = int(t%16<8)
        match = int(bit in history[-width:])
        history = history[1:]+[bit]
        if t>=16 or request:
            continue
        for symbol in (a[t],match):
            h = gate[2*h+symbol]
            if not h:
                request = True
                break
            gate[3-symbol] = 0
    n = len(nodes)
    degree = 2*n*n+14*n-4
    enabled = request and move<degree
    trial = (nodes,wires)
    if enabled:
        trial = change(nodes,wires,move)
    elif request:
        gate[move-degree] ^= 1
    after,last,output,b = run_tasks(*trial,inverted)
    predicted,veto,level = update(table,enabled,pack(a),pack(b),noise)
    keep = int(request and not veto)
    if keep:
        nodes,wires = trial
    state = nodes,wires,gate,h,history,level
    stages = [pack(before),pack(hidden),
              pack(a+[int(request),int(enabled)]+encode([predicted],[16])+after+action),
              pack(last),pack(b+output+[veto,keep])]
    return state,stages+[state_word(state)]
