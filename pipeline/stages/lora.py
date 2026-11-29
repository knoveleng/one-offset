"""Pilot A3: H2O-Lightning-4B = Qwen3.5-4B + an exactly rank-64 update on every linear layer (verified: singular values
of dW drop ~60x after index 64). Recover the update per matrix by SVD (top 64) and evaluate edited Qwen models:
  scale  : W = Wq + alpha * dW
  rank   : W = Wq + top-r SVD part of dW (per matrix)
  module : only the update of one module family (mlp / full attention / linear attention)
  layers : update only in a layer range (complements the module-swap grafts)
Items: the Pilot A subset. Output runs/pilots/A_lora.jsonl (label log-probs per item and config).
python -m pipeline.cli lora --per 60
"""
import argparse

from pipeline.cli import args_for
import glob
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from pipeline.models import backbone as bb, hf
from pipeline import config
from pipeline.common import HUB, RUNS, write_jsonl


def subset(per, seed=0):
    """The pilot item subset (copied from the pilot phase): up to `per` items per benchmark of runs/pilots/items_A.jsonl."""
    import collections
    import random
    its = read_jsonl(RUNS / "pilots" / "items_A.jsonl")
    by = collections.defaultdict(list)
    for x in its:
        by[x["bench"]].append(x)
    rng = random.Random(seed)
    out = []
    for b in sorted(by):
        xs = by[b][:]
        rng.shuffle(xs)
        out += xs[:per] if per else xs
    return out


Q = bb.BASE  # base model of the backbone (S1_BB); "h2o" = that backbone's third-party decision model
PIL = RUNS / f"pilots{bb.TAG}"

R = 64


OTHER = {"h2o": bb.OTHER_REPO.replace("/", "--"), "intern": "internlm--Intern-Decision-4B"}
OTHER.update({f"ctrl{a}": f"runs/ctrl{bb.TAG}/lora_{a}.pt" for a in ("T", "C", "C_s1", "R", "T_s1", "D6", "S", "S_s1",
                                                                    "R_s1", "T_r1", "T_r4", "C_r1", "C_r4")})  # ctrl*: our own LoRA factors (s1.ctrl)
_FAC = {}


def delta(name, p):
    """Update of matrix `name` (language-model parameter name) of the decision-tuned model relative to Qwen, fp32 GPU."""
    if WHICH[0].startswith("ctrl"):
        if not _FAC:
            _FAC.update(torch.load(RUNS.parent / OTHER[WHICH[0]]))
        if name not in _FAC:
            return torch.zeros(1, device=hf.DEV)
        B, A = _FAC[name]
        return B.to(hf.DEV) @ A.to(hf.DEV)
    return h2o_tensor(bb.KEY + name).to(hf.DEV).float() - p.float()
WHICH = ["h2o"]


def h2o_tensor(k):
    """Tensor k of the decision-tuned model (H2O by default; WHICH[0] = 'intern' for Intern-Decision-4B)."""
    for f in sorted(glob.glob(f"{HUB}/models--{OTHER[WHICH[0]]}/snapshots/*/*.safetensors")):
        with safe_open(f, "pt") as s:
            if k in s.keys():
                return s.get_tensor(k)
    raise KeyError(k)


def family(name):
    """mlp / attn (full attention) / linattn (Gated DeltaNet on Qwen3.5, Mamba-2 on Nemotron-H)."""
    if ".mlp." in name or name.split(".")[-2] in ("up_proj", "down_proj", "gate_proj"):
        return "mlp"
    if ".self_attn." in name or name.split(".")[-2] in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return "attn"
    return "linattn"


def configs():
    c = [("scale", a, None, None, None) for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)]
    c += [("rank", 1.0, r, None, None) for r in (1, 2, 4, 8, 16, 32)]
    c += [("module", 1.0, None, f, None) for f in ("mlp", "attn", "linattn")]
    c += [("layers", 1.0, None, None, (lo, hi)) for lo, hi in ((0, 8), (8, 16), (16, 24), (24, 32), (0, 16), (16, 32))]
    return c


# Benchmarks whose gold option position is skewed in the audit set (majority position >= 60% of items; BRIGHT and
# ToolRet 100%): accuracy there partly measures a position preference.
SKEWED = set(config.active()["study"]["groups"]["skewed"])


def audit_items(tok, maxtok):
    """All gap-map items with prompt <= maxtok tokens + the in-house set (topic, tax type; evaluation only)."""
    from pipeline.common import ROOT, read_jsonl
    from pipeline.stages.inhouse import items as ih_items
    qtok = tok if bb.BB == "qwen" else AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")  # same item set on every backbone
    its = [x for x in read_jsonl(RUNS / "gapmap" / "items.jsonl") if len(hf.encode(qtok, x)) <= maxtok]
    ih = ih_items(read_jsonl(ROOT / "data" / "in-house" / "decision.jsonl"), ["topic", "taxtype"])
    for x in ih:
        x["bench"] = "INHOUSE-" + x["task"]
    return its + ih


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int)
    ap.add_argument("--audit", action="store_true", help="spectral audit: all gap-map items + in-house, few configs")
    ap.add_argument("--maxtok", type=int)
    ap.add_argument("--other", help="h2o | intern | ctrl<arm+tag> (runs/ctrl*/lora_<arm+tag>.pt)")
    ap.add_argument("--R", type=int)
    ap.add_argument("--flip", action="store_true", help="audit only the gold-position-skewed benchmarks, options in "
                    "reversed order (2026-11-12 position-bias control; average with the normal order)")
    ap.add_argument("--ablate", action="store_true", help="with --audit: scale, module-family and layer-window ablations "
                    "of the full update on the audit items -> A_lora_<other>_ablate.jsonl (2026-11-13)")
    ap.add_argument("--ranks", help="comma list: run scale0 + these ranks + full (rank R) on --per items + in-house")
    a = args_for(ap, "lora")
    global R
    WHICH[0], R = a.other, a.R
    if a.other.startswith("ctrl"):
        OTHER.setdefault(a.other, f"runs/ctrl{bb.TAG}/lora_{a.other[4:]}.pt")
    tok = AutoTokenizer.from_pretrained(Q)
    if a.ranks and a.audit:
        its = audit_items(tok, a.maxtok)
    elif a.ranks:
        from pipeline.common import ROOT, read_jsonl
        from pipeline.stages.inhouse import items as ih_items
        its = subset(a.per)
        ih = ih_items(read_jsonl(ROOT / "data" / "in-house" / "decision.jsonl"), ["topic", "taxtype"])
        for x in ih:
            x["bench"] = "INHOUSE-" + x["task"]
        its += ih
    else:
        its = audit_items(tok, a.maxtok) if a.audit else subset(a.per)
    if a.flip:
        its = [dict(x, options=x["options"][::-1], gold=len(x["options"]) - 1 - x["gold"]) for x in its
               if x["bench"] in SKEWED]
    m = hf.load(Q)
    mats = []  # (name, param, W_qwen (bf16, gpu), U*S [m,R] fp32, Vh [R,n] fp32, layer)
    t0 = time.time()
    for name, p in m.named_parameters():
        if p.dim() != 2 or "embed" in name:
            continue
        d = delta(name, p)
        if d.abs().max() == 0:
            continue
        U, S, Vh = torch.linalg.svd(d, full_matrices=False)
        del d
        mats.append((name, p, p.detach().cpu().pin_memory(), (U[:, :R] * S[:R]).contiguous(), Vh[:R].contiguous(),
                     int(name.split(".")[1])))
    print(f"factors for {len(mats)} matrices {time.time() - t0:.0f}s", flush=True)
    enc = [(x, hf.encode(tok, x), hf.lids_for(tok, x)) for x in its]
    rows = []
    cl = [("scale", 0.0, None, None, None), ("rank", 1.0, 1, None, None), ("rank", 1.0, 4, None, None),
          ("rank", 1.0, 16, None, None), ("scale", 1.0, None, None, None)] if a.audit else configs()
    outname = "A_lora_audit.jsonl" if a.audit else "A_lora.jsonl"
    if a.ranks:
        cl = ([] if a.audit else [("scale", 0.0, None, None, None)]) + \
             [("rank", 1.0, int(r), None, None) for r in a.ranks.split(",")]
        outname = f"A_lora_{a.other}_{'audit' if a.audit else 'ranks'}.jsonl"
    if a.flip:
        outname = outname.replace(".jsonl", "_flip.jsonl")
    if a.ablate:
        q = bb.NL // 4
        cl = [("scale", x, None, None, None) for x in (0.5, 1.0, 1.5, 2.0)] + \
             [("module", 1.0, None, f, None) for f in sorted({family(n) for n, *_ in mats})] + \
             [("layers", 1.0, None, None, w) for w in ((0, q), (q, 2 * q), (2 * q, 3 * q), (3 * q, bb.NL), (0, 2 * q),
                                                       (2 * q, bb.NL))]
        outname = f"A_lora_{a.other}_ablate.jsonl"
    print("items", len(its), flush=True)
    for kind, alpha, r, fam, lr in cl:
        name_cfg = {"scale": f"scale{alpha}", "rank": f"rank{r}", "module": f"only_{fam}",
                    "layers": f"layers{lr}"}[kind]
        with torch.no_grad():
            for name, p, W0, US, Vh, L in mats:
                use = (fam is None or family(name) == fam) and (lr is None or lr[0] <= L < lr[1])
                if not use:
                    p.copy_(W0.to(hf.DEV, non_blocking=True))
                    continue
                k = r or R
                p.copy_((W0.to(hf.DEV).float() + alpha * (US[:, :k] @ Vh[:k])).to(p.dtype))
        res = []
        for x, ids, lids in enc:
            lp, _ = hf.run(m, ids, lids)
            res.append({"id": x["id"], "bench": x["bench"], "gold": x["gold"], "cfg": name_cfg,
                        "lp": lp[0].cpu().numpy().round(4).tolist()})
        accJ = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if z["bench"].startswith("JevBench")])
        accD = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if not z["bench"].startswith("JevBench")])
        print(f"LORA {name_cfg:16s} JevBench {100 * accJ:.1f} DI {100 * accD:.1f} t {time.time() - t0:.0f}s", flush=True)
        rows += res
        write_jsonl(PIL / outname, rows)


if __name__ == "__main__":
    main()
