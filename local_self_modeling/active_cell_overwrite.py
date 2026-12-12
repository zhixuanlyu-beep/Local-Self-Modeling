"""Follow the directed 14-success subgraph with replacement latches."""

from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_components import compile_walk, sources
from .active_cell_locks import mask
from .active_cells import variant
from .joint_emergence import protocol


def evidence():
    searches = []
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder, "active_components.cpp")
        for rule, row in sources():
            code = bytes(sum(row["cells"], []) + row["outputs"])
            raw = check_output([binary, "overwrite"], input=code)
            kind = {"C": "closed", "?": "unknown", "W": "winner", "L": "retreat"}[chr(raw[2])]
            item = dict(rule=rule, seed=row["seed"], outcome=kind)
            searches.append(item)
            if kind == "closed":
                item.update(size=len(raw[3:])//19, sha256=sha256(raw[3:]).hexdigest())
                break
            if kind != "unknown":
                c, o = tuple(map(tuple, row["cells"])), tuple(row["outputs"])
                for move in raw[3:]:
                    c, o = variant(c, o, move)
                item.update(edits=list(raw[3:]), receipts=mask(dict(cells=c, outputs=o)))
    return dict(protocol("active-cell-overwrite"), searches=searches)
