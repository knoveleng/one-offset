"""Own models by merging permissively licensed releases (2026-11-19, docs/09).

Insight used (docs/06 R6): the input-dependent parts of different releases help different benchmarks, so a weight
merge may keep several models' strengths. A merge is  theta = base + sum_i w_i (theta_i - base)  over every
text-model tensor the release has (matrices, norms, embeddings). Each --cfg is "name=repo:w,repo:w,...";
an entry may be restricted to a layer window and/or a module family: repo:w@lo-hi@mlp|attn|linattn (hi exclusive).
Evaluated on the s1.split item sample with our prompt and readout. Selection must use the DEV half of the items
only (s1.mergerep splits by a hash of the item id); the TEST half is for the final report.
Output runs/pilots{TAG}/A_merge.jsonl (appended per configuration).
python -m pipeline.cli merge --set run.base=qwen4b --cfg "avg2=h2oai/h2o-lightning-4b:0.5,vllm-sr/d3-mini:0.5" ...
"""
import argparse

from pipeline.cli import args_for
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from pipeline.models import backbone as bb, hf
from pipeline import config
from pipeline.common import RUNS, read_jsonl, write_jsonl
from pipeline.stages.lora import family
from pipeline.stages.split import items, release_tensors


def parse_spec(spec):
    """'repo:w[@lo-hi][@family],...' -> [(repo, w, lo, hi, family)]. A repo of the form 'lora=<path>' is one of our
    own adapters (factors saved by s1.ctrl), added on top like any other delta."""
    out = []
    for s in spec.split(","):
        parts = s.split("@")
        r, w = parts[0].rsplit(":", 1)
        lo, hi, fam = 0, 10 ** 6, None
        for q in parts[1:]:
            if q[0].isdigit():
                lo, hi = (int(v) for v in q.split("-"))
            else:
                fam = q
        out.append((r, float(w), lo, hi, fam))
    return out


def load_deltas(repos, P, W0):
    D = {}
    for r in repos:
        if r.startswith("lora="):
            fac = torch.load(r[5:])
            D[r] = {n: (B.float() @ A.float()).to(torch.bfloat16) for n, (B, A) in fac.items() if n in P}
        else:
            rel, lora = release_tensors(r, set(P))
            assert not lora, "merge handles merged checkpoints only"
            D[r] = {n: (t.float() - W0[n].float()).to(torch.bfloat16) for n, t in rel.items()
                    if t.shape == W0[n].shape and not torch.equal(t.to(W0[n].dtype), W0[n])}
        print(f"MERGE loaded {r}: {len(D[r])} changed tensors", flush=True)
    return D


def apply_merge(P, W0, D, spec):
    """Write base + sum_i w_i * delta_i (restricted per entry to its layer window / module family) into the model."""
    with torch.no_grad():
        for n, p in P.items():
            w = W0[n].float()
            for r, wt, lo, hi, fam in spec:
                if n not in D[r]:
                    continue
                if n.startswith("layers."):
                    if not lo <= int(n.split(".")[1]) < hi or (fam and (W0[n].dim() != 2 or family(n) != fam)):
                        continue
                elif (lo, hi, fam) != (0, 10 ** 6, None):
                    continue  # embeddings / final norm only in unrestricted merges
                w = w + wt * D[r][n].float()
            p.copy_(w.to(hf.DEV, p.dtype))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", nargs="+")
    ap.add_argument("--per", type=int)
    ap.add_argument("--ih", type=int)
    ap.add_argument("--maxtok", type=int)
    ap.add_argument("--out")
    a = args_for(ap, "merge")
    if not config.active()["run"]["force"]:
        out0 = RUNS / f"pilots{bb.TAG}" / a.out
        have = {r["cfg"] for r in read_jsonl(out0)} if out0.exists() else set()
        if {"base"} | {c.split("=", 1)[0] for c in a.cfg} <= have:
            print("merge: every requested configuration is already in the output (--set run.force=true to recompute)", flush=True)
            return
    tok = AutoTokenizer.from_pretrained(bb.BASE)
    lm = hf.load(bb.BASE)
    P = dict(lm.named_parameters())
    W0 = {n: p.detach().cpu().clone() for n, p in P.items()}
    cfgs = [(c.split("=", 1)[0], parse_spec(c.split("=", 1)[1])) for c in a.cfg]
    D = load_deltas(sorted({it[0] for _, sp in cfgs for it in sp}), P, W0)
    enc = [(x, hf.encode(tok, x), hf.lids_for(tok, x)) for x in items(tok, a)]
    out = RUNS / f"pilots{bb.TAG}" / a.out
    rows = read_jsonl(out) if out.exists() else []
    done = {r["cfg"] for r in rows}
    t0 = time.time()
    for name, spec in [("base", [])] + cfgs:
        if name in done:
            continue
        apply_merge(P, W0, D, spec)
        res = []
        with torch.no_grad():
            for x, ids, lids in enc:
                lp, _ = hf.run(lm, ids, lids)
                res.append({"id": x["id"], "bench": x["bench"], "gold": x["gold"], "cfg": name,
                            "lp": lp[0].cpu().numpy().round(4).tolist()})
        accJ = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if z["bench"].startswith("JevBench")])
        accD = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if not z["bench"].startswith("JevBench")])
        print(f"MERGE {name:16s} {spec} JevBench {100 * accJ:.1f} DI {100 * accD:.1f} t {time.time() - t0:.0f}s", flush=True)
        rows += res
        write_jsonl(out, rows)
    print("MERGE DONE", flush=True)


if __name__ == "__main__":
    main()
