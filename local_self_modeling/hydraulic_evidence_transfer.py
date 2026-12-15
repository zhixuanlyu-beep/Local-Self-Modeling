"""Frozen test of cross-context diagnosis from three archived physical signals."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
import json
import zipfile

SOURCE = '24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2'
CHANNELS = ("PS1", "FS1", "EPS1")
MODES = ("distinct_clean", "distinct_unanimous", "distinct_flip", "copies_clean", "copies_flip")


def records(path):
    with path.open("rb") as raw:
        h = sha256()
        for block in iter(lambda: raw.read(1<<20), b""):
            h.update(block)
    if h.hexdigest() != SOURCE:
        raise ValueError("UCI hydraulic archive checksum mismatch")
    with zipfile.ZipFile(path) as z:
        pp = [tuple(map(int,line.split())) for line in z.read('profile.txt').splitlines()]
        if len(pp) != 2205 or any(len(p) != 5 for p in pp):
            raise ValueError("unexpected profile shape")
        selected = {i: (int(v==73),(c,p,a)) for i,(c,v,p,a,s) in enumerate(pp)
                    if v in (73,100) and s==0}
        columns = []
        for name,n in zip(CHANNELS,(6000,600,6000)):
            means = {}
            count = 0
            with z.open(name+'.txt') as fp:
                for i,line in enumerate(fp):
                    count += 1
                    if i in selected:
                        v = list(map(float,line.split()))
                        if len(v)!=n or not all(map(isfinite,v)):
                            raise ValueError(f"invalid waveform at {name}:{i+1}")
                        means[i] = fsum(v)/n
            if count != len(pp):
                raise ValueError("channel row count does not match profile")
            columns.append(means)
    return [(i+1,y,group,tuple(m[i] for m in columns))
            for i,(y,group) in selected.items()]


def fit(rows):
    means = [tuple(fsum(x[i] for x in vecs)/len(vecs) for i in range(3))
             for y in (0,1) if (vecs := [x for _,t,_,x in rows if t==y])]
    if len(means)!=2:
        raise ValueError("training requires both target labels")
    return lambda x: tuple(int(abs(v-b)<abs(v-a)) for v,a,b in zip(x,*means))


def majority(votes):
    return int(sum(votes)>=2)


def update(c,y,o):
    c[f"{y}->{o if o is not None else 'abstain'}"] += 1


def balanced(c):
    return sum(Fraction(c[f"{y}->{y}"],sum(c[f"{y}->{o}"] for o in (0,1,"abstain")))
               for y in (0,1))/2


def study(path):
    rows = records(path)
    groups = defaultdict(list)
    for row in rows:
        groups[row[2]].append(row)
    overall = {m:Counter() for m in MODES}
    folds = []
    wrong = None
    clean_policy_disagreements = 0
    for g,test in sorted(groups.items()):
        train = [r for r in rows if r[2]!=g]
        result = dict(context=g,clean_labels=Counter(r[1] for r in test))
        folds.append(result)
        if any(len({r[1] for r in s}) != 2 for s in (train,test)):
            result["status"] = "missing_class"
            continue
        predict = fit(train)
        each = [Counter() for _ in CHANNELS]
        for _,y,_,x in train:
            for c,b in zip(each,predict(x)):
                update(c,y,b)
        best = max(range(3),key=lambda i:balanced(each[i]))
        local = {m:Counter() for m in MODES}
        for i,y,_,x in test:
            votes = predict(x)
            combined = majority(votes)
            clean_policy_disagreements += combined != votes[best]
            if len(set(votes)) == 1 and combined != y and wrong is None:
                wrong = dict(cycle=i,label=y,context=g,votes=votes,cycle_means=x)
            update(local["distinct_clean"],y,combined)
            update(local["distinct_unanimous"],y,combined if len(set(votes))==1 else None)
            update(local["copies_clean"],y,votes[best])
            copies = (votes[best],)*3
            for j in range(3):
                for name,vs in (("distinct_flip",votes),("copies_flip",copies)):
                    update(local[name],y,majority(tuple(b ^ (k==j) for k,b in enumerate(vs))))
        for m,c in local.items():
            overall[m].update(c)
        result.update(status="scored", training_selected=CHANNELS[best], outcomes=local)
    return dict(archive_sha256=SOURCE, eligible_rows=len(rows), folds=folds,
                totals=overall, clean_policy_disagreements=clean_policy_disagreements, unanimous_wrong_example=wrong)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("archive",type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--verify",action="store_true")
    a=p.parse_args()
    out=Path(__file__).resolve().parents[1]/"results/hydraulic-evidence-transfer.json"
    result=json.dumps(study(a.archive),sort_keys=True,indent=2)+"\n"
    if a.write:
        out.write_text(result)
    elif out.read_text()!=result:
        raise SystemExit("hydraulic evidence replay mismatch")
    else:
        print("Verified hydraulic physical-record replay")
