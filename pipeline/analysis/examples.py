"""Qualitative examples (appendix): items drawn at random (study.examples.seed) among public-benchmark items of
Qwen3.5-4B's sample that show one behaviour each:

- shared:   the base is wrong; the shared offset and the offsets of most regular releases are right;
- specific: the base and H2O-Lightning-4B's own offset are wrong, H2O-Lightning-4B is right, and at most
            study.examples.max_others other regular releases are right;
- skew:     an item of a position-skewed benchmark on which a release's answer changes position with the order.
Each example carries the item text and every variant's answer and label probability.

python -m pipeline.analysis.examples   ->  results/analysis/examples.{json,md}
"""
import json
import random

import numpy as np

from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import load, save
from pipeline.common import LABELS


def picks(path, cfgs):
    out = {}
    for r in evals._read(str(path)):
        if r["cfg"] in cfgs:
            p = np.exp(np.array(r["lp"]))
            p = p / p.sum()
            out.setdefault(r["cfg"], {})[r["id"]] = (int(np.argmax(p)), float(p.max()), int(r["gold"]))
    return out


def compute():
    cfg = config.load()
    ex = cfg["study"]["examples"]
    var = cfg["study"]["offset_variant"]
    d = config.stage_dir("qwen4b")
    exc = set(load("releases")["exceptions"])
    regs = [e for b, e in config.models("releases", cfg) if b == "qwen4b" and e["name"] not in exc]
    P = {e["name"]: picks(d / f"A_split_{config.slug(e['repo'])}.jsonl", {"base", var, "full"}) for e in regs}
    sh = picks(d / cfg["shared_offset"]["qwen4b"]["file"], {"base", cfg["shared_offset"]["qwen4b"]["mean"]})
    mean = cfg["shared_offset"]["qwen4b"]["mean"]
    h = "H2O-Lightning-4B"
    ids = [i for i in P[h]["base"] if not i.endswith("~flip")]
    bench = {r["id"]: r["bench"] for r in evals._read(str(d / f"A_split_{config.slug(regs[0]['repo'])}.jsonl"))}
    public = [i for i in ids if evals.group_of(bench[i]) in ("di", "jev")]

    def ok(p, i):
        return p[i][0] == p[i][2]
    shared = [i for i in public if not ok(P[h]["base"], i) and ok(sh[mean], i)
              and sum(ok(P[n][var], i) for n in P) >= len(P) - ex["max_others"]]
    specific = [i for i in public if not ok(P[h]["base"], i) and not ok(P[h][var], i) and ok(P[h]["full"], i)
                and sum(ok(P[n]["full"], i) for n in P if n != h) <= ex["max_others"]]
    flips = [i for i in ids if i + "~flip" in P[h]["full"] and evals.group_of(bench[i]) == "di"]
    skew = [i for i in flips if P[h]["base"][i][0] == P[h]["base"][i + "~flip"][0]]  # base answers by position
    rng = random.Random(ex["seed"])
    chosen = {"shared": rng.sample(sorted(shared), min(ex["per_kind"], len(shared))),
              "specific": rng.sample(sorted(specific), min(ex["per_kind"], len(specific))),
              "skew": rng.sample(sorted(skew), min(1, len(skew)))}
    items = {}
    want = {i.replace("~flip", "") for v in chosen.values() for i in v}
    with open(config.path("items")) as fh:
        for line in fh:
            x = json.loads(line)
            if x["id"] in want:
                items[x["id"]] = {k: x[k] for k in ("bench", "state", "question", "options", "gold")}
    out = []
    for kind, v in chosen.items():
        for i in v:
            row = {"kind": kind, "id": i, **items[i], "answers": {}}
            for n in (h,) + tuple(n for n in P if n != h):
                for c in ("base", var, "full"):
                    if n != h and c == "base":
                        continue
                    a = P[n][c][i]
                    row["answers"][f"{n}/{c}"] = {"label": LABELS[a[0]], "p": a[1], "correct": a[0] == a[2]}
                    if kind == "skew":
                        f = P[n][c][i + "~flip"]
                        row["answers"][f"{n}/{c}/reversed"] = {"label": LABELS[f[0]], "p": f[1], "correct": f[0] == f[2]}
            a = sh[mean][i]
            row["answers"]["shared"] = {"label": LABELS[a[0]], "p": a[1], "correct": a[0] == a[2]}
            out.append(row)
    return {"pool_sizes": {"shared": len(shared), "specific": len(specific), "skew": len(skew)}, "examples": out}


def render(res):
    print("pool sizes:", res["pool_sizes"])
    for e in res["examples"]:
        a = e["answers"]
        print(f"[{e['kind']}] {e['bench']} gold {LABELS[e['gold']]}: base {a['H2O-Lightning-4B/base']['label']} "
              f"shared {a['shared']['label']} H2O offset {a['H2O-Lightning-4B/offset2']['label']} "
              f"H2O {a['H2O-Lightning-4B/full']['label']} | {e['question'][:90]}")


if __name__ == "__main__":
    save("examples", compute(), render)
