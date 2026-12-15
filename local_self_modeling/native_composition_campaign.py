"""Resumable exhaustive parameter campaign using two IC reduction orders."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import os
from . import causal_composition as model, native_composition_bridge as bridge


def study(upstream, out):
    header = {"upstream": bridge.REV, "schema": "native-composition-campaign-v1",
              "bridge": sha256(Path(bridge.__file__).read_bytes()).hexdigest(),
              "oracle": sha256(Path(model.__file__).read_bytes()).hexdigest()}
    if not out.exists():
        out.write_text(json.dumps(header, sort_keys=True)+"\n")
    with out.open("a+", encoding="utf-8") as file:
        file.seek(0)
        metadata, *records = [json.loads(x) for x in file]
        if metadata != header:
            raise ValueError("checkpoint belongs to a different source revision")
        complete = {(r["family"],*r["bias"]) for r in records}
        if len(complete) != len(records) or any(
            r["cases"] != 64 or r["sham_unchanged"] != 16 or r["late_output_spoofs"] != r["true_port_changes"]
            for r in records
        ):
            raise ValueError("invalid checkpoint records")
        primitive, _, _, macros = bridge.modules(upstream, bridge.REV, extra=("lafont_ic_macro_builder",))
        for f, a, b in product(model.FAMILIES, model.S, model.S):
            if (f, a, b) in complete:
                continue
            ref = bridge.study_body(primitive.Net, macros, f, (a,b))
            other = bridge.study_body(primitive.Net, macros, f, (a,b), last=True)
            if ref != other:
                raise AssertionError((f,a,b,ref,other))
            file.write(json.dumps(dict(ref, family=f,bias=[a,b]),sort_keys=True)+"\n")
            file.flush()
            os.fsync(file.fileno())
    print("Verified 128 bodies, 16,384 total native trials across two scheduler choices")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--upstream", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    study(args.upstream, args.checkpoint)
