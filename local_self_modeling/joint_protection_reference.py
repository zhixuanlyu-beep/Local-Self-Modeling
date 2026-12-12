"""Check local distance equations without running any reverse searches."""

from base64 import b64encode
from struct import pack

from . import framework_reference as ports
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol
from .joint_emergence_reference import SIZE, edits, unpack


def masks_for(profile):
    result = []
    for encoder in range(SIZE//16):
        cases = []
        for task, context in enumerate(ports.CONTEXTS):
            bit, _ = ports.course(profile, encoder, context)
            actuator, goal = context[2:]
            cases.append((1 << task, 2**(bit*2+goal), context[actuator] ^ goal))
        for action in range(16):
            result.append(sum(flag for flag, address, required in cases if action//address%2 == required))
    return result


def check_rule(masks, row, prefix):
    win = unpack(row["shortest"], SIZE, ranks=True)
    trap = unpack(row["to_trap"], SIZE, ranks=True)
    following = [{}, {}]
    for site, current in enumerate(masks):
        required = current
        if prefix:
            required = 0
            for i in range(16):
                if not current & (1 << i):
                    break
                required += 1 << i
        children = [] if current == 65535 else [
            v for v in edits(site) if masks[v] & required == required]
        for index, (rank, root) in enumerate(((win, current == 65535), (trap, win[site] == -1))):
            if root:
                expected = 0
            else:
                best = min(((rank[v], v) for v in children if rank[v] >= 0), default=None)
                expected = -1 if best is None else best[0]+1
                if best is not None and expected <= rank[0]:
                    following[index][site] = best[1]
            if rank[site] != expected:
                raise EvidenceError(f"protection distance {index} at {site}")
    paths = []
    for index, rank in enumerate((win, trap)):
        trail = [0]
        for _ in range(rank[0]):
            trail.append(following[index][trail[-1]])
        paths.append(trail if rank[0] >= 0 else None)
    check_replay(row, dict(shortest=row["shortest"], to_trap=row["to_trap"],
                           possible=sum(d>=0 for d in win), almost_sure=sum(d<0 for d in trap),
                           success=paths[0], failure=paths[1]), "protection regions")


def verify(report):
    profiles = report["profiles"]
    check_replay(report, dict(protocol("joint-protection"), profiles=profiles), "joint protection")
    check_replay(sorted(profiles), ["blocked", "repaired", "standard"], "profiles")
    for profile, data in profiles.items():
        masks = masks_for(profile)
        encoded = b64encode(pack(f"<{SIZE}H", *masks)).decode("ascii")
        check_replay(data, dict(masks=encoded, veto=data["veto"], prefix=data["prefix"]), "receipts")
        for name in ("veto", "prefix"):
            check_rule(masks, data[name], name == "prefix")
    return SIZE*3
