"""A model-independent decision offset? (2026-11-18, docs/06 R14)

Each released model's offset is one output-bias vector per changed matrix (s1.split --save-bias). Here the base model
gets, with NO other change:
  mean<k>      : the average of the offsets of k released models (matrix by matrix; answer-position / other-token means)
  loo:<model>  : the average offset of the OTHER models, for comparison with <model>'s own offset (leave-one-out)
  own:<model>  : that model's own offset (re-evaluated here on the same items)
Items: the s1.split sample. Output runs/pilots{TAG}/A_uoffset.jsonl.
python -m pipeline.cli uoffset --set run.base=qwen4b --models <repo> ... [--loo <repo> ...]"""
import argparse

from pipeline.cli import args_for
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from pipeline.models import backbone as bb, hf
from pipeline import config
from pipeline.common import RUNS, write_jsonl
from pipeline.stages.split import items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--loo", nargs="*")
    ap.add_argument("--kcurve", action="store_true")
    ap.add_argument("--scaled", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--per", type=int)
    ap.add_argument("--ih", type=int)
    ap.add_argument("--maxtok", type=int)
    a = args_for(ap, "uoffset")
    if not config.active()["run"]["force"]:
        if (RUNS / f"pilots{bb.TAG}" / a.out).exists():
            print("uoffset: outputs exist, nothing to do (--set run.force=true to recompute)", flush=True)
            return
    tok = AutoTokenizer.from_pretrained(bb.BASE)
    lm = hf.load(bb.BASE)
    B = {m: torch.load(RUNS / f"bias{bb.TAG}" / f"{m.replace('/', '--')}.pt") for m in a.models}
    names = sorted(set.union(*[set(b) for b in B.values()]))
    cur = {}

    def avg(ms):
        out = {}
        for n in names:
            vs = [B[m][n] for m in ms if n in B[m]]
            if not vs:  # a matrix none of these models changed
                continue
            out[n] = (torch.stack([v[1] for v in vs]).sum(0) / len(ms), torch.stack([v[2] for v in vs]).sum(0) / len(ms))
        return out

    def mk(n):
        def hook(mod, inp, out):
            if n not in cur:
                return None
            last, rest = cur[n]
            b = rest.to(out.device, out.dtype).expand_as(out).clone()
            b[:, -1] = last.to(out.device, out.dtype)
            return out + b
        return hook
    for n in names:
        lm.get_submodule(n[:-len(".weight")]).register_forward_hook(mk(n))
    enc = [(x, hf.encode(tok, x), hf.lids_for(tok, x)) for x in items(tok, a)]
    cfgs = [("base", None), (f"mean{len(a.models)}", a.models)]
    if a.kcurve:  # average of k randomly chosen models, 3 draws each (how many models does the shared offset need?)
        import random
        rng = random.Random(0)
        for k in (1, 2, 4):
            for d in range(3):
                cfgs.append((f"k{k}_draw{d}", rng.sample(a.models, k)))
    for m in a.loo:
        cfgs += [("loo:" + m.split("/")[-1], [k for k in a.models if k != m]), ("own:" + m.split("/")[-1], [m])]
    for spec in a.scaled:  # "<repo>@<scale>": that model's own offset multiplied by scale (overshoot test)
        m, sc = spec.rsplit("@", 1)
        cfgs.append((f"own:{m.split('/')[-1]}@{sc}", [m], float(sc)))
    cfgs = [c if len(c) == 3 else (*c, 1.0) for c in cfgs]
    rows, t0 = [], time.time()
    for tag, ms, sc in cfgs:
        cur.clear()
        if ms:
            cur.update({n: (a_ * sc, b_ * sc) for n, (a_, b_) in avg(ms).items()})
        res = []
        with torch.no_grad():
            for x, ids, lids in enc:
                lp, _ = hf.run(lm, ids, lids)
                res.append({"id": x["id"], "bench": x["bench"], "gold": x["gold"], "cfg": tag,
                            "lp": lp[0].cpu().numpy().round(4).tolist()})
        accJ = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if z["bench"].startswith("JevBench")])
        accD = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if not z["bench"].startswith("JevBench")])
        print(f"UOFFSET {tag:34s} [{', '.join(m.split('/')[-1][:10] for m in (ms or []))}] JevBench {100 * accJ:.1f} DI {100 * accD:.1f} t {time.time() - t0:.0f}s", flush=True)
        rows += res
        write_jsonl(RUNS / f"pilots{bb.TAG}" / a.out, rows)
    print("UOFFSET DONE", flush=True)


if __name__ == "__main__":
    main()
