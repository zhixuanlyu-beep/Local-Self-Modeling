"""Reproducible exhaustive IC executions, optionally resumed from checked shards."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import os
from pathlib import Path

from .evidence import check_replay
from .native_flag_ic import initial, tick
from .native_validation import modules
from .validation import canonical_json, read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"experiments/native-one-bit.json"
DOMAIN = tuple(product(range(512), range(4), range(2), range(2), range(2)))
SHARD = 64


def expected(state, b, g, z, relation):
    """Direct literal-cell specification, independent of IC routing formulas."""
    prior = [state >> i & 1 for i in range(9)]
    m, f = prior[b], prior[8]
    pos = 4+2*m+g
    a = prior[pos]
    desired = z ^ (relation*g)
    error = int(a != desired)
    digits = (5, 2, 2, 1, 6, 6, 1, 1, 1, 2, 2, 1, 3, 3, 6, 6)
    edit = digits[8*f+4*g+2*m+a] if error else 0
    changes = [edit >> j & 1 for j in range(3)]
    after = prior[:]
    for address, change in zip((b, pos, 8), changes):
        after[address] ^= change
    return prior+[b//2, b % 2, m, g, a]+after+[error]+changes


def certificate(upstream, revision, args, last):
    primitive, _, _, macros = modules(upstream, revision, extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    result = []
    for key in args:
        net = initial(Net, macros, key[0])
        row, lengths = tick(Net, macros, net, *key[1:], last)
        check_replay(row, expected(*key), f"native flag record {key}")
        result.append([list(key), row, lengths])
    return result


def signature():
    names = ("native_flag_ic", "native_flag_enumeration", "native_validation",
             "native_free_transfer", "native_goal_relation", "native_bounded",
             "native_admission_explore", "stationary_native", "causal_self_model",
             "framework_native", "framework_native_control", "framework_native_formation",
             "framework_native_noise", "framework_native_noise_study",
             "framework_native_exploration_study", "validation", "evidence")
    files = {name: sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()
             for name in names}
    files["protocol"] = sha256(PROTOCOL.read_bytes()).hexdigest()
    return sha256(canonical_json(files)).hexdigest()


def shard(offset, *, upstream, revision, last, digest, folder):
    part = DOMAIN[offset:offset+SHARD]
    path = folder/f"{offset:05d}.json.gz" if folder else None
    header = [digest, revision, last, offset]
    if path and path.exists():
        saved = read_validation(path)
        check_replay(saved["identity"], header, "checkpoint identity")
        rows = saved["rows"]
        check_replay(sha256(canonical_json(rows)).hexdigest(), saved["sha256"], "checkpoint hash")
        for key, (stored, row, lengths) in zip(part, rows, strict=True):
            check_replay(stored, list(key), "checkpoint order")
            check_replay(row, expected(*key), "checkpoint outputs")
            if len(lengths) != 6 or not all(type(v) is int and v > 0 for v in lengths):
                raise ValueError("invalid checkpoint lengths")
    else:
        rows = certificate(upstream, revision, part, last)
        if path:
            write_validation(path, dict(identity=header, rows=rows,
                                        sha256=sha256(canonical_json(rows)).hexdigest()))
    return rows


def enumerate_rows(upstream, revision, last, checkpoint=None, workers=4, progress=False):
    if not 1 <= workers <= 64:
        raise ValueError("workers must be in 1..64")
    modules(upstream, revision, extra=("lafont_ic_macro_builder",))
    digest = signature()
    folder = None
    if checkpoint:
        folder = Path(checkpoint)/digest/("last" if last else "first")
        folder.mkdir(parents=True, exist_ok=True)
    execute = partial(shard, upstream=upstream, revision=revision, last=last,
                      digest=digest, folder=folder)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(execute, range(0, len(DOMAIN), SHARD)):
            records.extend(batch)
            if progress and len(records) % 512 == 0:
                print("last" if last else "first", len(records), "of", len(DOMAIN), flush=True)
    check_replay(signature(), digest, "source snapshot at completion")
    return records


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--order", choices=("first", "last", "both"), default="both")
    args = parser.parse_args()
    revision = read_json(PROTOCOL.read_bytes())["revision"]
    hashes = []
    for last in (False, True):
        if args.order == "both" or last == (args.order == "last"):
            values = enumerate_rows(args.upstream, revision, last, args.checkpoint, args.workers, True)
            hashes.append(sha256(canonical_json(values)).hexdigest())
            print(hashes[-1], flush=True)
    if len(hashes) == 2:
        check_replay(hashes[0], hashes[1], "first and last entire native flag domains")
