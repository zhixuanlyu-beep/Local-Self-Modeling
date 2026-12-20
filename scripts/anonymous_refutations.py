"""Local, offline replay of sharded binary RUP proofs for anonymous controllers."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from shutil import copyfileobj
from subprocess import run
from tempfile import TemporaryDirectory
import lzma

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT/"scripts/check_anonymous_rup.cpp"
PIN = "1.9.dev27"
PARAMETERS = dict(elim=0, condition=0, block=0, cover=0, substitute=0, decompose=0,
                  factor=0, ternary=0, extend=0)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def compile_checker(path):
    run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror",
         str(CHECKER), "-o", str(path)], check=True)


def expand_archive(directory, spec, output):
    """Stream a single XZ member across shards. Never execute archive contents."""
    packed, raw = sha256(), sha256()
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=1 << 28)
    total = 0
    for part in spec["parts"]:
        path = Path(part["file"])
        require(not path.is_absolute() and ".." not in path.parts, "unsafe proof path")
        digest = sha256()
        source = directory/path
        require(source.stat().st_size == part["size"], f"wrong size for {path}")
        with source.open("rb") as inp:
            for chunk in iter(lambda: inp.read(1 << 17), b""):
                digest.update(chunk)
                packed.update(chunk)
                require(not decoder.eof, "bytes after XZ stream")
                while True:
                    decoded = decoder.decompress(chunk, 1 << 20)
                    total += len(decoded)
                    require(total <= spec["size"], "proof larger than declared")
                    raw.update(decoded)
                    output.write(decoded)
                    if decoder.needs_input or decoder.eof:
                        break
                    chunk = b""
        require(digest.hexdigest() == part["sha256"], f"corrupt shard {path}")
    require(decoder.eof and not decoder.unused_data, "truncated or concatenated stream")
    require(packed.hexdigest() == spec["xz_sha256"], "wrong compressed proof")
    require(total == spec["size"] and raw.hexdigest() == spec["sha256"], "wrong binary proof")


def generate(cnf, output):
    """Optional fresh solve. No package from this function is used by the checker."""
    require(version("python-sat") == PIN, f"generation uses python-sat=={PIN}")
    import pysolvers
    from pysat.solvers import Solver

    with Solver(name="cadical195", with_proof=True) as solver:
        solver.solver.configure(PARAMETERS)
        with cnf.open() as source:
            next(source)
            for row in source:
                solver.add_clause(list(map(int, row.split()[:-1])))
        require(solver.solve() is False, "solver did not return UNSAT")
        # The high-level get_proof() converts the whole proof to a list of
        # strings. Stream the original binary bytes using the pinned backend.
        pysolvers.flushpr(solver.solver.prfp)
        solver.solver.prfile.seek(0)
        copyfileobj(solver.solver.prfile, output, length=1 << 20)


def check_proof(exe, cnf, proof):
    verified = run([str(exe), str(cnf), str(proof), "--binary"], check=True,
                   text=True, stdout=-1)
    fields = verified.stdout.split()
    require(len(fields) == 5 and fields[0] == "VERIFIED", "missing checker verdict")
    return dict(zip(("variables", "clauses", "additions", "deletions"),
                    map(int, fields[1:]), strict=True))


def replay(cases, write_cnf, directory=None, regenerate=False):
    """write_cnf(index, output) computes the formula from controller semantics."""
    require((directory is not None) != regenerate, "choose an archive or fresh solve")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        exe, cnf, proof = (path/name for name in ("check", "formula.cnf", "proof.drup"))
        compile_checker(exe)
        for index, spec in enumerate(cases):
            with cnf.open("wb") as out:
                header = write_cnf(index, out)
            require(header == spec["formula"], "different problem instance")
            print(f'Checking {spec["name"]}', flush=True)
            with proof.open("wb") as stream:
                if regenerate:
                    generate(cnf, stream)
                else:
                    expand_archive(directory, spec, stream)
            stats = check_proof(exe, cnf, proof)
            require(all(stats[k] == header[k] for k in ("variables", "clauses")), "wrong header")
            if not regenerate:
                require(stats["additions"] == spec["additions"]
                        and stats["deletions"] == spec["deletions"], "proof length")
            print(stats, flush=True)



def manifest(data, expected):
    """Check the structure and order of the local manifest, without fetching data."""
    require(data["version"] == 1 and len(data["cases"]) == len(expected), "case count")

    def valid(hexstring, length=64):
        return len(hexstring) == length and all(t in "0123456789abcdef" for t in hexstring)

    require(valid(data["archive"]["commit"], 40), "unversioned archive")
    for base, spec in zip(expected, data["cases"], strict=True):
        require(spec["size"] > 0 and spec["additions"] > 0 and spec["deletions"] >= 0,
                "empty proof")
        require(valid(spec["sha256"]) and valid(spec["xz_sha256"]), "proof digests")
        parts = spec["parts"]
        require(bool(parts), "no parts")
        for index, part in enumerate(parts):
            require(part["file"] == f"{base}.drup.xz.{index:02d}", "part sequence")
            require(0 < part["size"] <= 32 << 20 and valid(part["sha256"]), "shard metadata")
            if index < len(parts)-1:
                require(part["size"] == 32 << 20, "short intermediate part")
