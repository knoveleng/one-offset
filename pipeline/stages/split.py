"""Offset vs input-dependent split of ANY released decision model on the current base (2026-11-16, docs/06).

Generalises s1.repair (low-rank only) to dense fine-tunes and LoRA adapter repos. For every text-model 2-D matrix W
that the release changes (dW = W_rel - W_base), the release adds x @ dW^T to the matrix output. With x_bar = mean
input of that matrix over calibration tokens (release active):
  base      : the base model
  nonmat    : base matrices + the release's non-matrix parameters (norms, embeddings, 1-D/3-D tensors)
  full      : the release (all text-model tensors), read with OUR prompt and label readout (s1.hf.run)
  offset    : nonmat + a fixed bias dW @ x_bar per matrix          (no input dependence)
  offset2   : as offset, with separate means for the answer position (last token) and for the other tokens
  centered  : full - that bias                                     (the input-dependent part)
Calibration: 300 training items of arm C. Items: per benchmark up to --per audit items (all JevBench, --ih in-house
items per task), single-class slices excluded, gold-position-skewed benchmarks also with options reversed (~flip).
Output runs/pilots{TAG}/A_split_<repo>.jsonl.     python -m pipeline.cli split --set run.base=qwen4b <repo> [<repo> ...]
"""
import argparse

from pipeline.cli import args_for
import collections
import glob
import random
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from pipeline.models import backbone as bb, hf
from pipeline import config
from pipeline.common import HUB, RUNS, read_jsonl, write_jsonl
from pipeline.stages.lora import SKEWED, audit_items

DEG = set(config.active()["study"]["groups"]["single_class"])


def release_tensors(repo, names):
    """{text-model parameter name: tensor} of the release, for the names it has. Handles merged checkpoints (any key
    prefix; mtp.* and vision keys ignored) and PEFT LoRA repos (dW = alpha/r * B @ A added to the base later)."""
    files = sorted(glob.glob(f"{HUB}/models--{repo.replace('/', '--')}/snapshots/*/*.safetensors"))
    out, lora = {}, {}
    for f in files:
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if "language_model" not in k or k.startswith("mtp."):
                    continue
                if ".lora_A." in k or ".lora_B." in k:
                    i = k.find("layers.")
                    if i >= 0:
                        nm = k[i:].replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".weight")
                        lora.setdefault(nm, {})["A" if ".lora_A." in k else "B"] = s.get_tensor(k)
                    continue
                i = k.find("layers.")
                nm = k[i:] if i >= 0 else k.split("language_model.")[-1]
                if nm in names:
                    out[nm] = s.get_tensor(k)
    return out, lora


def items(tok, a):
    rng = random.Random(0)
    by = collections.defaultdict(list)
    for x in audit_items(tok, a.maxtok):
        if x["bench"] not in DEG:
            by[x["bench"]].append(x)
    its = []
    for b, xs in sorted(by.items()):
        n = len(xs) if b.startswith("JevBench") else a.ih if b.startswith("INHOUSE") else a.per
        its += rng.sample(xs, min(n, len(xs)))
    its += [dict(x, id=x["id"] + "~flip", options=x["options"][::-1], gold=len(x["options"]) - 1 - x["gold"])
            for x in its if x["bench"] in SKEWED]
    return its


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+")
    ap.add_argument("--per", type=int)
    ap.add_argument("--ih", type=int)
    ap.add_argument("--ncal", type=int)
    ap.add_argument("--maxtok", type=int)
    ap.add_argument("--scale", type=float, help="LoRA repos: alpha/r (0 = read adapter_config.json)")
    ap.add_argument("--modes")
    ap.add_argument("--tag", help="suffix of the output file, e.g. full (with --per/--ih 100000: all items)")
    ap.add_argument("--save-bias", action="store_true", help="no evaluation: save each model's offset (bias vectors) to "
                    "runs/bias{TAG}/<repo>.pt for s1.uoffset")
    ap.add_argument("--shift", action="store_true", help="no evaluation: save the mean last-token residual state per "
                    "layer for base / offset / offset2 / full on 96 held-back training prompts (train_C[300:396]) to "
                    "runs/shift{TAG}/<repo>.npz, to compare the direction of the offset across models")
    a = args_for(ap, "split")
    if not (a.save_bias or a.shift or config.active()["run"]["force"]):
        a.repos = [r for r in a.repos if not (RUNS / f"pilots{bb.TAG}" / f"A_split{a.tag}_{r.replace('/', '--')}.jsonl").exists()]
        if not a.repos:
            print("split: outputs exist, nothing to do (--set run.force=true to recompute)", flush=True)
            return
    tok = AutoTokenizer.from_pretrained(bb.BASE)
    lm = hf.load(bb.BASE)
    P = dict(lm.named_parameters())
    W0 = {n: p.detach().cpu().clone() for n, p in P.items()}
    its = items(tok, a)
    enc = [(x, hf.encode(tok, x), hf.lids_for(tok, x)) for x in its]
    cal = [x for x in read_jsonl(RUNS / "ctrl" / "train_C.jsonl")[:a.ncal]]
    print("items", len(enc), flush=True)
    for repo in a.repos:
        t0 = time.time()
        rel, lora = release_tensors(repo, set(P))
        if lora:
            import json
            cfg = json.load(open(glob.glob(f"{HUB}/models--{repo.replace('/', '--')}/snapshots/*/adapter_config.json")[0]))
            sc = a.scale or cfg["lora_alpha"] / cfg["r"]
            for n, ab in lora.items():
                if n in P and "A" in ab and "B" in ab:
                    rel[n] = (W0[n].float() + sc * ab["B"].float() @ ab["A"].float()).to(W0[n].dtype)
        W1 = {n: rel[n].to(W0[n].dtype) for n in rel if rel[n].shape == W0[n].shape}
        mats = [n for n in W1 if W1[n].dim() == 2 and "embed" not in n and not torch.equal(W1[n], W0[n])]
        other = [n for n in W1 if n not in mats and not torch.equal(W1[n], W0[n])]
        print(f"SPLIT {repo}: {len(W1)} of {len(P)} tensors found; {len(mats)} matrices and {len(other)} other tensors "
              f"changed", flush=True)
        rec = {n: dict(sa=None, na=0, sl=None, nl=0) for n in mats}
        bias = {}  # name -> (b_all, b_last, b_rest), output-dim vectors
        state = {"mode": "none"}

        def mk(n):
            r = rec[n]

            def hook(mod, inp, out):
                m = state["mode"]
                if m == "cal":
                    x = inp[0].float()
                    s, sl = x.sum((0, 1)), x[:, -1].sum(0)
                    r["sa"] = s if r["sa"] is None else r["sa"] + s
                    r["sl"] = sl if r["sl"] is None else r["sl"] + sl
                    r["na"] += x.shape[0] * x.shape[1]; r["nl"] += x.shape[0]
                    return None
                if m in ("offset", "centered"):
                    b = bias[n][0].to(out.dtype)
                    return out + b if m == "offset" else out - b
                if m in ("offset2", "centered2"):
                    b = bias[n][2].to(out.dtype).expand_as(out).clone()
                    b[:, -1] = bias[n][1].to(out.dtype)
                    return out + b if m == "offset2" else out - b
                return None
            return hook

        hs = [lm.get_submodule(n[:-len(".weight")]).register_forward_hook(mk(n)) for n in mats]

        def setw(which):  # 'base' | 'full' | 'nonmat'
            with torch.no_grad():
                for n, p in P.items():
                    if n in mats:
                        w = W1[n] if which == "full" else W0[n]
                    elif n in other:
                        w = W0[n] if which == "base" else W1[n]
                    else:
                        continue
                    p.copy_(w.to(hf.DEV))

        setw("full")
        state["mode"] = "cal"
        with torch.no_grad():
            for x in cal:
                ids = hf.encode(tok, x)
                if len(ids) <= a.maxtok:
                    hf.run(lm, ids, hf.lids_for(tok, x))
            for n in mats:
                r = rec[n]
                d = (W1[n].to(hf.DEV).float() - W0[n].to(hf.DEV).float())
                bias[n] = (d @ (r["sa"] / r["na"]), d @ (r["sl"] / r["nl"]), d @ ((r["sa"] - r["sl"]) / (r["na"] - r["nl"])))
                del d
        print(f"calibrated {time.time() - t0:.0f}s", flush=True)
        if a.save_bias:  # the offset itself: one output-bias vector per changed matrix (all / answer position / rest)
            (RUNS / f"bias{bb.TAG}").mkdir(parents=True, exist_ok=True)
            torch.save({n: tuple(v.float().cpu() for v in b) for n, b in bias.items()},
                       RUNS / f"bias{bb.TAG}" / f"{repo.replace('/', '--')}.pt")
            print(f"SPLIT {repo} bias saved ({len(bias)} matrices)", flush=True)
            for h in hs:
                h.remove()
            setw("base")
            state["mode"] = "none"
            continue
        if a.shift:
            cap = {}
            lh = [L.register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, (o[0] if isinstance(o, tuple) else o)[:, -1].float()))
                  for k, L in enumerate(lm.layers)]
            pr = [x for x in read_jsonl(RUNS / "ctrl" / "train_C.jsonl")[300:396] if len(hf.encode(tok, x)) <= a.maxtok]
            out = {}
            for mode in ("base", "offset", "offset2", "full"):
                setw({"base": "base", "full": "full"}.get(mode, "nonmat"))
                state["mode"] = mode
                acc_ = []
                with torch.no_grad():
                    for x in pr:
                        hf.run(lm, hf.encode(tok, x), hf.lids_for(tok, x))
                        acc_.append(torch.stack([cap[k][0] for k in range(len(lm.layers))]).cpu())
                out[mode] = torch.stack(acc_).numpy().astype(np.float32)  # [prompts, layers, H]
            for h in lh:
                h.remove()
            (RUNS / f"shift{bb.TAG}").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(RUNS / f"shift{bb.TAG}" / f"{repo.replace('/', '--')}.npz", **out)
            print(f"SPLIT {repo} shift saved ({len(pr)} prompts) t {time.time() - t0:.0f}s", flush=True)
            for h in hs:
                h.remove()
            setw("base")
            state["mode"] = "none"
            continue
        rows = []
        for mode in a.modes.split(","):
            setw({"base": "base", "nonmat": "nonmat", "full": "full", "offset": "nonmat", "offset2": "nonmat",
                  "centered": "full", "centered2": "full"}[mode])
            state["mode"] = mode
            res = []
            with torch.no_grad():
                for x, ids, lids in enc:
                    lp, _ = hf.run(lm, ids, lids)
                    res.append({"id": x["id"], "bench": x["bench"], "gold": x["gold"], "cfg": mode,
                                "lp": lp[0].cpu().numpy().round(4).tolist()})
            accJ = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if z["bench"].startswith("JevBench")])
            accD = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if not z["bench"].startswith("JevBench")])
            print(f"SPLIT {repo} {mode:9s} JevBench {100 * accJ:.1f} DI {100 * accD:.1f} t {time.time() - t0:.0f}s", flush=True)
            rows += res
            write_jsonl(RUNS / f"pilots{bb.TAG}" / f"A_split{a.tag}_{repo.replace('/', '--')}.jsonl", rows)
        for h in hs:
            h.remove()
        setw("base")
        state["mode"] = "none"
        del W1, rel, bias, rec
        torch.cuda.empty_cache()
    print("SPLIT DONE", flush=True)


if __name__ == "__main__":
    main()
