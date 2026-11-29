"""Repair a third-party decision model with its own offset (2026-11-15).

docs/04 §7: most of a trained rank-1 adapter's held-out gain is a fixed, input-independent offset. Does the same hold
for a released third-party update, and does the offset leave the update's regressions behind? Then "base + offset of
the third-party update" is a repaired model: transfer kept, regressions dropped.

The third-party update of each matrix, dW = US @ Vh (exact rank 64 for the H2O models; top-R SVD), adds
US @ z(x), z(x) = Vh @ x, to the matrix output. With z_bar = mean of z over calibration tokens (full update active):
  full     : + US @ z(x)                (= the third-party model)
  offset   : + US @ z_bar               (a bias per matrix, no input dependence)
  offset2  : as offset, separate means for the answer position (last token) and the other tokens
  centered : + US @ (z(x) - z_bar)      (the input-dependent part only)
  rank<r>  : + US[:, :r] @ z(x)[:r]     (top-r truncation, docs/02)
Calibration: training items of arm C (runs/ctrl/train_C.jsonl), never evaluation items.
Items: the audit set without the single-class slices (BRIGHT, ToolRet, ACOS) + every gold-position-skewed item again
with options reversed (id suffix "~flip"; average both orders, docs/04 §5).
Output runs/pilots{TAG}/A_repair.jsonl.   S1_BB=qwen|nemo python -m pipeline.cli repair [--limit n]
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
from pipeline.stages.lora import SKEWED, audit_items, delta

DEG = set(config.active()["study"]["groups"]["single_class"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int)
    ap.add_argument("--ncal", type=int)
    ap.add_argument("--maxtok", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--other", help="h2o (third-party) | ctrl<arm+tag>: our own adapter (any rank)")
    ap.add_argument("--modes")
    a = args_for(ap, "repair")
    from pipeline.stages import lora as _lora
    _lora.WHICH[0] = a.other
    if a.other.startswith("ctrl"):
        _lora.OTHER.setdefault(a.other, f"runs/ctrl{bb.TAG}/lora_{a.other[4:]}.pt")
    tok = AutoTokenizer.from_pretrained(bb.BASE)
    lm = hf.load(bb.BASE)
    t0 = time.time()
    mods = {}  # module name -> dict(m, US [out,R], Vh [R,in], sum_all, n_all, sum_last, n_last)
    for name, p in lm.named_parameters():
        if p.dim() != 2 or "embed" in name:
            continue
        d = delta(name, p)
        if d.abs().max() == 0:
            continue
        U, S, Vh = torch.linalg.svd(d, full_matrices=False)
        del d
        mn = name[:-len(".weight")]
        k = min(a.R, S.numel())  # some matrices have fewer than R components (e.g. Qwen in_proj_a/b: 32 outputs)
        mods[mn] = dict(m=lm.get_submodule(mn), US=(U[:, :k] * S[:k]).to(p.dtype), Vh=Vh[:k].to(p.dtype),
                        sa=torch.zeros(k, device=hf.DEV), na=0, sl=torch.zeros(k, device=hf.DEV), nl=0)
        del U, S, Vh
    print(f"factors for {len(mods)} matrices (rank {a.R}) {time.time() - t0:.0f}s", flush=True)
    state = {"mode": "base"}

    def mk(rec):
        def hook(mod, inp, out):
            mode = state["mode"]
            if mode == "base":
                return None
            z = inp[0] @ rec["Vh"].T  # [B, T, R]
            if mode == "cal":
                zf = z.float()
                rec["sa"] += zf.sum((0, 1)); rec["na"] += zf.shape[0] * zf.shape[1]
                rec["sl"] += zf[:, -1].sum(0); rec["nl"] += zf.shape[0]
            elif mode.startswith("rank"):
                r = int(mode[4:])
                z = torch.cat([z[..., :r], torch.zeros_like(z[..., r:])], -1)
            elif mode != "full":
                zb = (rec["sa"] / rec["na"]).to(z.dtype).expand_as(z).clone()
                if mode == "offset2":
                    zb[:, -1] = (rec["sl"] / rec["nl"]).to(z.dtype)
                    zb[:, :-1] = ((rec["sa"] - rec["sl"]) / (rec["na"] - rec["nl"])).to(z.dtype)
                z = zb if mode.startswith("offset") else z - zb
            return out + z @ rec["US"].T
        return hook

    hs = [rec["m"].register_forward_hook(mk(rec)) for rec in mods.values()]
    state["mode"] = "cal"
    with torch.no_grad():
        for x in read_jsonl(RUNS / "ctrl" / "train_C.jsonl")[:a.ncal]:
            ids = hf.encode(tok, x)
            if len(ids) <= a.maxtok:
                hf.run(lm, ids, hf.lids_for(tok, x))
    print(f"calibrated {time.time() - t0:.0f}s", flush=True)
    its = [x for x in audit_items(tok, a.maxtok) if x["bench"] not in DEG]
    its += [dict(x, id=x["id"] + "~flip", options=x["options"][::-1], gold=len(x["options"]) - 1 - x["gold"])
            for x in its if x["bench"] in SKEWED]
    if a.limit:
        its = its[::max(1, len(its) // a.limit)][:a.limit]
    enc = [(x, hf.encode(tok, x), hf.lids_for(tok, x)) for x in its]
    print("items", len(enc), flush=True)
    rows, out = [], RUNS / f"pilots{bb.TAG}" / ("A_repair.jsonl" if a.other == "h2o" else f"A_repair_{a.other}.jsonl")
    for mode in a.modes.split(","):
        state["mode"] = mode
        res = []
        with torch.no_grad():
            for x, ids, lids in enc:
                lp, _ = hf.run(lm, ids, lids)
                res.append({"id": x["id"], "bench": x["bench"], "gold": x["gold"], "cfg": mode,
                            "lp": lp[0].cpu().numpy().round(4).tolist()})
        accJ = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if z["bench"].startswith("JevBench")] or [0])
        accD = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if not z["bench"].startswith("JevBench")])
        print(f"REPAIR {mode:9s} JevBench {100 * accJ:.1f} DI {100 * accD:.1f} t {time.time() - t0:.0f}s", flush=True)
        rows += res
        if not a.limit:
            write_jsonl(out, rows)
    for h in hs:
        h.remove()
    print("REPAIR DONE", flush=True)


if __name__ == "__main__":
    main()
