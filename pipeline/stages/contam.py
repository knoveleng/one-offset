"""How much of our evaluation set appears in the public decision-training corpus? (2026-11-17, docs/06 R11)
For every audit item (gap-map DI items, JevBench, in-house): does any row of tasksource/tasksource-jev-typed-decisions
(default, train: 1M rows) share a 13-gram with it? Reports the share of items hit per benchmark and the corpus sources
responsible. Text only (state + question + options), same 13-gram rule as the training-data decontamination."""
import collections
import json

from pipeline.common import JEVBENCH, ROOT, RUNS, read_jsonl
from pipeline.stages.train import grams, item_text
from pipeline.stages.inhouse import items as ih_items

if __name__ == "__main__":
    from datasets import load_dataset
    evs = read_jsonl(RUNS / "gapmap" / "items.jsonl")
    ih = ih_items(read_jsonl(ROOT / "data" / "in-house" / "decision.jsonl"), ["topic", "taxtype"])
    for x in ih:
        x["bench"] = "INHOUSE-" + x["task"]
    evs += ih
    g2i = collections.defaultdict(set)
    for k, x in enumerate(evs):
        for g in grams(item_text(x)):
            g2i[g].add(k)
    print("eval items", len(evs), "13-grams", len(g2i), flush=True)
    ds = load_dataset("tasksource/tasksource-jev-typed-decisions", "default", split="train")
    hit = collections.defaultdict(collections.Counter)  # eval item -> corpus source counts
    for n, r in enumerate(ds):
        t = " ".join([str(r["state"] or ""), r["question"]] + [str(o) for o in r["options"]])
        for g in grams(t):
            if g in g2i:
                for k in g2i[g]:
                    hit[k][r["source"]] += 1
        if n % 200000 == 0:
            print("rows", n, "eval items hit", len(hit), flush=True)
    tot, got, srcs = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for k, x in enumerate(evs):
        tot[x["bench"]] += 1
        if k in hit:
            got[x["bench"]] += 1
            srcs[x["bench"]].update(hit[k].keys())
    rows = [{"bench": b, "n": tot[b], "hit": got[b], "share": got[b] / tot[b], "sources": dict(srcs[b].most_common(5))} for b in sorted(tot)]
    json.dump({"rows": rows, "hit_ids": {evs[k]["id"]: dict(c.most_common(3)) for k, c in hit.items()}},
              open(RUNS / "ctrl" / "contamination_tasksource.json", "w"))
    for r in sorted(rows, key=lambda r: -r["share"]):
        if r["hit"]:
            print(f"{r['bench'][:38]:38s} {r['hit']:4d}/{r['n']:4d} = {100 * r['share']:5.1f}%  {r['sources']}", flush=True)
    print("CONTAM DONE: items hit", sum(got.values()), "of", sum(tot.values()), flush=True)
