"""Audit a stutter-reduced sequence of actual compact forecast writes."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from struct import pack
from tempfile import TemporaryDirectory

from .evidence import check_replay
from .joint_emergence import protocol
from .native_compact_forecast import simulate
from .native_compact_forecast_reference import audit, compile_walk, recorded

STUDY = "native-compact-changes"


def select(binary,seed):
    digest = sha256()
    changes, inputs, expected, ends = [],[],[],[]
    table = skipped = 0
    for index,old,data,result,event in recorded(binary,seed,full=True):
        check_replay(old,table,"unchanged gap")
        if result[2]!=table:
            changes.append(index)
            inputs.append(data)
            expected.append(result)
            table = result[2]
        else:
            digest.update(pack("<IHB",index,data[3],table))
            digest.update(event)
            skipped += 1
        if index%131072==0:
            ends.append(table)
    check_replay(skipped+len(changes),262144,"complete stream")
    return dict(seed=seed,indices=changes,inputs=inputs,expected=expected,ends=ends,
                omitted=skipped,sha256=digest.hexdigest())


def evidence(upstream):
    report = protocol(STUDY)
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder,"active_paired_reference.cpp")
        records = [select(binary,seed) for seed in (15,0)]
    jobs = [(upstream,report["plan"]["revision"],str(r["seed"]),0,r["inputs"]) for r in records]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for record,case in zip(records,pool.map(simulate,jobs),strict=True):
            for order in case["orders"].values():
                actual = [row[:3] for row in order["rows"]]
                check_replay(actual,record["expected"],"complete change sequence")
                states = [0]+[row[2] for row in actual]
                first = sum(i<=131072 for i in record["indices"])
                check_replay([states[first],states[-1]],record["ends"],"epoch states")
            record.update(start=0,orders=case["orders"])
    return dict(report,runs=records)


def verify(report,upstream):
    check_replay([r["seed"] for r in report["runs"]],[15,0],"positive and negative controls")
    for case in report["runs"]:
        audit(case)
        check_replay(case["omitted"]+len(case["inputs"]),262144,"complete receipt count")
    check_replay(report,evidence(upstream),"compressed native replay")
    return sum(len(r["indices"]) for r in report["runs"])
