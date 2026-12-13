"""A cyclic single-edit controller hears only eight binary receipts per trial."""

from hashlib import sha256

from .query_language import check_replay, protocol, root, source, tick, winners

STUDY = "query-acquisition"


def cycle(audit=False):
    words = []
    for width in range(1,10):
        if audit:
            level = [""]
            for _ in range(width):
                level = ["0"+x for x in level]+["1"+x for x in reversed(level)]
            words.extend(level if width%2 else reversed(level))
        else:
            offset = int(words[-1]+"0",2) if words else 0
            words.extend(format((i^(i>>1))^offset,f"0{width}b") for i in range(1<<width))
    words.extend(words[-1][:k] for k in range(8,0,-1))
    for x,y in zip(words,words[1:]+words[:1]):
        check_replay(abs(len(x)-len(y))+sum(a!=b for a,b in zip(x,y)),1,"single edit")
    check_replay(len(set(words)),1022,"complete word set")
    return words


def responses(row,words):
    cells,wire = row["cells"],row["outputs"][3]
    states = {"":root(row)}
    out = []
    for word in words:
        state = tick(cells,states[word[:-1]],int(word[-1]))
        states[word] = state
        x,y = (tick(cells,state,0,g)[wire] for g in (0,1))
        out.append(x | y<<4)
    return out


def graph_responses(graph,words):
    out = []
    for word in words:
        index = 0
        for bit in word:
            index = graph[index][3+int(bit)]
        _,x,y,_,_ = graph[index]
        out.append(x+16*y)
    return out


def advance(phase,receipts,period):
    return phase if all(receipts) else (phase+1)%period


def scan(commands,start,effect,audit):
    length = len(commands)
    if audit:
        eligible = [(i-start)%length for i,x in enumerate(commands)
                    if x%16==effect and x//16==15-effect]
        if eligible:
            return min(eligible)+1,(start+min(eligible))%length
    else:
        phase = start
        for t in range(length):
            receipts = [int(((commands[phase]>>(4*g+b))&1) ^ ((effect>>b)&1) == g)
                        for b in range(4) for g in range(2)]
            after = advance(phase,receipts,length)
            if phase==after:
                return t+1,phase
            phase = after
    return length,None


def build(audit):
    words = cycle(audit)
    records = source("query-language")["runs"]
    last = source("query-language-residual")["result"]
    data,all_commands = [],[]
    for r,old in zip(winners(),records,strict=True):
        size = len(r["cells"])
        check_replay([size,r["seed"]],[old["size"],old["seed"]],"winner order")
        commands = graph_responses(old["graph"],words) if audit else responses(r,words)
        all_commands.append(commands)
        tests = []
        for f,w in enumerate((old if old["closed"] else last)["nonempty"]):
            cost,phase = scan(commands,0,f,audit)
            check_replay(phase is not None,w is not None and len(w)<=9,"within budget")
            recovery = None
            if phase is not None:
                trials,after = scan(commands,phase,15-f,audit)
                recovery = [trials,after]
            tests.append(dict(trials=cost,phase=phase,reversal=recovery,reachable=w is not None))
        data.append(dict(size=size,seed=r["seed"],sha256=sha256(bytes(commands)).hexdigest(),tests=tests))
    transfers = []
    for f in range(16):
        for n in (5,8):
            for m in (5,8):
                attempts = wins = 0
                for i,r in enumerate(data):
                    phase = r["tests"][f]["phase"]
                    if r["size"]!=n or phase is None:
                        continue
                    for j,target in enumerate(data):
                        if target["size"]!=m or i==j:
                            continue
                        attempts += 1
                        x = all_commands[j][phase]
                        if audit:
                            wins += all((x>>(4*g+b)&1)==((f>>b&1)^g)
                                        for g in (0,1) for b in range(4))
                        else:
                            wins += x==f+16*(15-f)
                transfers.append([f,n,m,wins,attempts])
    return dict(protocol(STUDY),words=words,runs=data,transfers=transfers)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"receipt-only selector search")
    return len(report["runs"])*16
