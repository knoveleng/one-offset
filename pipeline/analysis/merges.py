"""Own-model merges and polish (docs/09): macro accuracy per group on the DEV and TEST halves of the items. Halves are
fixed by an md5 hash of the item id (a reversed copy stays with its item); candidates are chosen on DEV, reported on
TEST. DI here averages all 39 benchmarks (study.merges.di_includes_trained).

python -m pipeline.analysis.merges   ->  results/analysis/merges.{json,md}
"""
import hashlib

import numpy as np

from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import save

GROUPS = ("di", "jev", "topic", "tax")


def half(item_id):
    return int(hashlib.md5(item_id.replace(evals.FLIP, "").encode()).hexdigest(), 16) % 2  # 0 = DEV, 1 = TEST


def compute():
    st = config.load()["study"]["merges"]
    out = []
    for rel in st["files"]:
        p = config.path("runs") / rel
        if not p.exists():
            continue
        sc = evals.scores(p)
        g = evals.groups(sc)
        if st["di_includes_trained"]:
            g["di"] = sorted(g.get("di", []) + g.get("trained", []))
        hv = np.array([half(i) for i in sc.items])
        res = {"file": rel, "n_items": len(sc.items), "halves": {}}
        for h, lab in ((0, "dev"), (1, "test")):
            res["halves"][lab] = {c: {k: float(np.mean([sc.val[c][sc.by_bench[b][hv[sc.by_bench[b]] == h]].mean()
                                                       for b in g[k]])) for k in GROUPS if k in g} for c in sc.cfgs}
        out.append(res)
    return {"unit": "accuracy fractions", "files": out, "paper": [paper_block(b) for b in st["paper"]]}


def paper_block(b):
    """Merges on every item of the sample with the paper's DI (36 held-out benchmarks) and paired intervals:
    single releases and uniform averages against the best single release (`best`); a second release added at half
    weight in one half of the layers against the release kept at full weight (`full`)."""
    sc = evals.scores(config.path("runs") / b["file"])
    g = evals.groups(sc)
    cfgs = ["base"] + b["singles"] + b["averages"] + b["halves"]
    out = {"base": b["base"], "file": b["file"], "n_evals": sc.n_evals(), "best": b["best"], "full": b["full"],
           "singles": b["singles"], "averages": b["averages"], "halves": b["halves"], "rows": {}}
    for k in ("di", "jev"):
        bt = sc.boot(g[k], cfgs)
        for c in cfgs:
            ref = b["full"] if c in b["halves"] else b["best"]
            out["rows"].setdefault(c, {})[k] = {"level": sc.macro(c, g[k]), "gain": evals.contrast(sc, g[k], c, "base", bt),
                                                "vs_ref": evals.contrast(sc, g[k], c, ref, bt), "ref": ref}
        out["n_" + k] = len(g[k])
    return out


def render(res):
    for f in res["files"]:
        print(f"== {f['file']} ({f['n_items']} items)")
        for lab, rows in f["halves"].items():
            print(f"-- {lab.upper():4s}" + " " * 18 + "".join(f"{g:>8s}" for g in GROUPS) + "   DI gain")
            base = next(iter(rows.values()))
            for c, m in rows.items():
                print(f"{c:28s}" + "".join(f"{100 * m.get(g, float('nan')):8.1f}" for g in GROUPS) + f"   {100 * (m['di'] - base['di']):+.1f}")


if __name__ == "__main__":
    save("merges", compute(), render)
