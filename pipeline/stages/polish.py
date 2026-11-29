"""Selected-data polish for a merged model (2026-11-20, docs/09 M5).

label : run the merged model and each ingredient alone on a pool of clean public training items (train_K32c: 668
        source tasks, no DI benchmark families, no 13-gram overlap with any evaluation item) and store their answers.
select: keep an item only if the dataset label agrees with at least half of the ingredient models (label-noise
        filter); take first the items the merged model gets wrong or answers with probability < 0.6 (it can learn
        from them), then fill with other agreeing items; at most --cap per source task; --n items in total.
        Writes runs/ctrl{TAG}/train_<arm>.jsonl for  s1.ctrl train --arm <arm> --init-merge "<spec>".
python -m pipeline.cli polish --set run.base=qwen2b label --merge "<spec>" --ingredients repo repo [--pool 16000]
python -m pipeline.cli polish --set run.base=qwen2b select --arm P8 [--n 8000]
"""
import argparse

from pipeline.cli import args_for
import collections
import random
import time

import torch
from transformers import AutoTokenizer

from pipeline.models import backbone as bb, hf
from pipeline.common import RUNS, read_jsonl, write_jsonl
from pipeline.stages.merge import apply_merge, load_deltas, parse_spec

OUT = RUNS / f"ctrl{bb.TAG}"


def label(a):
    tok = AutoTokenizer.from_pretrained(bb.BASE)
    lm = hf.load(bb.BASE)
    P = dict(lm.named_parameters())
    W0 = {n: p.detach().cpu().clone() for n, p in P.items()}
    cfgs = [("merged", parse_spec(a.merge))] + [(r, parse_spec(f"{r}:1")) for r in a.ingredients]
    D = load_deltas(sorted({it[0] for _, sp in cfgs for it in sp}), P, W0)
    pool = read_jsonl(RUNS / "ctrl" / "train_K32c.jsonl")[:a.pool]
    enc = [(hf.encode(tok, x), hf.lids_for(tok, x)) for x in pool]
    t0 = time.time()
    for name, spec in cfgs:
        apply_merge(P, W0, D, spec)
        ok = 0
        with torch.no_grad():
            for x, (ids, lids) in zip(pool, enc):
                lp, _ = hf.run(lm, ids, lids)
                pr = lp[0].exp()
                x.setdefault("ans", {})[name] = (int(pr.argmax()), round(float(pr.max()), 4))
                ok += int(pr.argmax()) == x["gold"]
        print(f"POLISH label {name}: agrees with the dataset label on {ok / len(pool):.3f} t {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "polish_pool.jsonl", pool)
    print("POLISH LABEL DONE", flush=True)


def select(a):
    rng = random.Random(0)
    pool = read_jsonl(OUT / "polish_pool.jsonl")
    ing = [k for k in pool[0]["ans"] if k != "merged"]
    good = [x for x in pool if 2 * sum(x["ans"][k][0] == x["gold"] for k in ing) >= len(ing)]
    hard = [x for x in good if x["ans"]["merged"][0] != x["gold"] or x["ans"]["merged"][1] < 0.6]
    easy = [x for x in good if x not in hard]
    rng.shuffle(hard); rng.shuffle(easy)
    cnt, out = collections.Counter(), []
    for x in hard + easy:
        if len(out) >= a.n:
            break
        if cnt[x["dataset"]] < a.cap:
            cnt[x["dataset"]] += 1
            out.append({k: x[k] for k in ("id", "dataset", "state", "question", "options", "gold")})
    nh = sum(1 for x in out if any(x["id"] == h["id"] for h in hard[:len(out)])) if len(out) < 2000 else None
    rng.shuffle(out)
    write_jsonl(OUT / f"train_{a.arm}.jsonl", out)
    print(f"POLISH select: pool {len(pool)}, label-supported {len(good)}, of which hard for the merge {len(hard)}; "
          f"written {len(out)} items from {len(cnt)} tasks to train_{a.arm}.jsonl", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "select"])
    ap.add_argument("--merge")
    ap.add_argument("--ingredients", nargs="*")
    ap.add_argument("--pool", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--n", type=int)
    ap.add_argument("--cap", type=int)
    a = args_for(ap, "polish")
    {"label": label, "select": select}[a.cmd](a)
