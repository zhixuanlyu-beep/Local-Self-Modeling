"""Independent phase table, recursive worst-case audit and indexed path checks."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rebuild(n, limit, mode):
    """Use arithmetic indexing. Signs are encoded as bits, 1 means increase."""
    def index(r, s, t, h, displacement):
        require(-h-1 <= displacement <= h and 0 <= h < n, "non-closed displacement")
        group = 4*r+2*s+t
        return group*n*(n+1)+(h+1)**2+displacement

    digits = []
    for r, s, t, h in product((0, 1), (0, 1), (0, 1), range(n)):
        for x in range(-1-h, h+1):
            require(2*index(r, s, t, h, x) == len(digits), "state order")
            for g in (0, 1):
                d = s ^ (r*g)
                inactive = d ^ ((1-r)*g)
                if h+1 < n:
                    flip = 1
                    target = index(r, s, t, h+1, x+(1 if inactive == t else -1))
                else:
                    if mode == "always_keep":
                        switch = False
                    elif mode == "always_reverse":
                        switch = True
                    elif mode == "omit_hold":
                        switch = x+limit < 0
                    else:
                        require(mode == "threshold", "unknown variant")
                        switch = x+limit < 0 or (x+limit == 0 and inactive != t)
                    direction = t ^ int(switch)
                    flip = int(direction == inactive)
                    target = index(1-r, direction, s, 0, 0 if flip else -1)
                digits.append(4*target+2*flip+d)
    return digits


def longest(n, digits, r):
    """Depth-first recursion on demand, including every possible initial height."""
    length = len(digits)//2*(n+1)
    rank = [-1]*length

    def visit(q, e):
        j = q*(n+1)+e
        if rank[j] == -2:
            raise ValueError("failure cycle")
        if rank[j] >= 0:
            return rank[j]
        rank[j] = -2
        best = 0
        for g in (0, 1):
            digit = digits[2*q+g]
            marker = e+(1 if digit & 1 != r*g else -1)
            if 0 <= marker <= n:
                step = marker if digit & 2 else e
                best = max(best, 1+visit(digit >> 2, step))
        rank[j] = best
        return best

    return max(visit(q, e) for q in range(len(digits)//2) for e in range(n+1))


def replay(n, digits, r, path):
    q, bits = path["q"], list(path["local"])
    require(r == path["r"] and len(bits) == n and all(v in (0, 1) for v in bits),
            "initial population")
    require(0 <= q < len(digits)//2, "initial state")
    for code in path["word"]:
        i, g = divmod(code, 2)
        require(0 <= i < n, "invalid question")
        digit = digits[2*q+g]
        truth = int(i > 0) ^ (r*g)
        require(bits[i] ^ (digit & 1) != truth, "successful step")
        bits[i] ^= (digit >> 1) & 1
        q = digit >> 2
    require(path["final"] == [q, bits], "endpoint")
    return len(path["word"])


def check(row):
    n, limit, mode = row["n"], row["limit"], row["mode"]
    rule = rebuild(n, limit, mode)
    require(8*n*(n+1) == row["states"] == len(rule)//2, "phase count")
    raw = json.dumps(rule, separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == row["digest"], "transition digest")
    expected = [2*n-1+limit, 3*n-1-limit]
    if mode != "threshold":
        expected = [2*n+(n+1)//2 if mode == "omit_hold" else 3*n-1]
    total = 0
    for r, paths in zip((0, 1), row["paths"], strict=True):
        sizes = [replay(n, rule, r, path) for path in paths]
        require(sizes == expected, "incomplete extremal histories")
        require(longest(n, rule, r) == max(sizes), "cost above reported maximum")
        total += sum(sizes)
    return 2*(n+1)*row["states"], total


def inequalities(n):
    # Maximize i+j directly when both spans are <= n. Each part has length <= n.
    count = 0
    for limit in range(1, n):
        max_sum = 0
        for hold in (0, 1):
            for displacement in range(-n, n):
                if displacement-hold >= -limit:
                    cap = n-displacement+hold
                else:
                    cap = n+min(n, n+displacement+1-hold)
                max_sum = max(max_sum, min(2*n, cap))
                count += 1
        require(max_sum == n+max(limit, n-limit), "wrong joint length cap")
    return count


def audit():
    name = "anonymous-overlap-law"
    raw = (ROOT/f"experiments/{name}.json").read_bytes()
    checks = (ROOT/"experiments/anonymous-overlap-checks.json").read_bytes()
    data = json.loads(gzip.decompress((ROOT/f"results/{name}.json.gz").read_bytes()))
    require(data["sha256"] == sha256(raw).hexdigest() and data["protocol"] == json.loads(raw),
            "protocol")
    result = data["result"]
    require(result["checks"] == sha256(checks).hexdigest(), "checks")
    require(result["arithmetic"] == [inequalities(n) for n in range(2, 129)], "arithmetic")
    targets = {(n, j, "threshold") for n in range(2, 15) for j in range(1, n)}
    targets.update((n, (n+1)//2, "threshold") for n in range(15, 33))
    for mode in ("omit_hold", "always_keep", "always_reverse"):
        targets.update((n, (n+1)//2, mode) for n in range(2, 15))
    vertices, errors = 0, 0
    for row in result["rows"]:
        key = (row["n"], row["limit"], row["mode"])
        require(key in targets, "missing or repeated condition")
        targets.remove(key)
        size, length = check(row)
        vertices += size
        errors += length
    require(not targets, "missing tables")
    print(f"Verified {len(result['rows'])} controllers, {vertices:,} starts, "
          f"{errors:,} indexed errors and {sum(result['arithmetic']):,} boundary cases.")


if __name__ == "__main__":
    audit()
