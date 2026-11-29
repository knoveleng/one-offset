"""Is a trained rank-1 adapter a fixed offset or an input-dependent map? (2026-11-13, mechanism step 1)

A rank-1 LoRA adds u * (v . x) to the output of each adapted matrix: a fixed write direction u times an
input-dependent scalar g(x) = v . x. Split g into its mean c and the rest:
  const    : output += u * c            (input-independent: a bias per matrix = pure steering)
  const2   : as const, but separate means for the last token (the answer position) and for all other tokens
  centered : output += u * (g(x) - c)   (the input-dependent part only)
  full     : output += u * g(x)         (the adapter; must equal the merged-weight audit)
The means c are measured with the full adapter active, on training items of arm C (never on evaluation items).
Evaluation: the s1.lora audit items. Output runs/pilots{TAG}/A_const_<arm>.jsonl.
python -m pipeline.cli const --set run.base=qwen4b --arm T_r1_lr10 [--layers 0,16] [--ncal 300]
"""
import argparse

from pipeline.cli import args_for
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from pipeline.models import backbone as bb, hf
from pipeline.common import RUNS, read_jsonl, write_jsonl
from pipeline.stages.lora import audit_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--ncal", type=int)
    ap.add_argument("--maxtok", type=int)
    ap.add_argument("--layers", help="lo,hi: only adapt layers lo..hi-1 (others stay base)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--spans", action="store_true", help="instead: the full adapter active only on a token span "
                    "(pre = chat header + state + question, options, tail = instruction + answer prefix)")
    a = args_for(ap, "const")
    tok = AutoTokenizer.from_pretrained(bb.BASE)
    lm = hf.load(bb.BASE)
    if a.arm.startswith("offset_"):  # trained offset-only arm (s1.ctrl train --offset): evaluate base + offsets
        off = torch.load(RUNS / f"ctrl{bb.TAG}" / f"{a.arm}.pt")
        for name, b in off.items():
            m = lm.get_submodule(name[:-len(".weight")])
            m.register_forward_hook(lambda mod, i, o, b=b.to(hf.DEV): o + b.to(o.dtype))
        its = audit_items(tok, a.maxtok)
        res = []
        with torch.no_grad():
            for x in its:
                lp, _ = hf.run(lm, hf.encode(tok, x), hf.lids_for(tok, x))
                res.append({"id": x["id"], "bench": x["bench"], "gold": x["gold"], "cfg": "offset",
                            "lp": lp[0].cpu().numpy().round(4).tolist()})
        write_jsonl(RUNS / f"pilots{bb.TAG}" / f"A_{a.arm}.jsonl", res)
        accJ = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if z["bench"].startswith("JevBench")])
        accD = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if not z["bench"].startswith("JevBench")])
        print(f"CONST offset JevBench {100 * accJ:.1f} DI {100 * accD:.1f}; CONST DONE", flush=True)
        return
    fac = torch.load(RUNS / f"ctrl{bb.TAG}" / f"lora_{a.arm}.pt")
    lo, hi = (int(x) for x in a.layers.split(",")) if a.layers else (0, 10 ** 6)
    mods = {}  # module name -> [module, u (out), v (in), sum_all, n_all, sum_last, n_last]
    for name, (B, A) in fac.items():
        assert B.shape[1] == 1, "rank-1 adapters only"
        if not lo <= int(name.split(".")[1]) < hi:
            continue
        mn = name[:-len(".weight")]
        m = lm.get_submodule(mn)
        mods[mn] = [m, B[:, 0].to(hf.DEV, m.weight.dtype), A[0].to(hf.DEV, m.weight.dtype), 0.0, 0, 0.0, 0]
    print(f"{len(mods)} adapted matrices (layers {lo}..{hi})", flush=True)
    state = {"mode": "base"}

    def mk(mn):
        def hook(mod, inp, out):
            mode = state["mode"]
            if mode == "base":
                return None
            rec = mods[mn]
            g = inp[0] @ rec[2]  # [..., T]
            if mode == "cal":
                gf = g.float()
                rec[3] += gf.sum().item(); rec[4] += gf.numel()
                rec[5] += gf[..., -1].sum().item(); rec[6] += gf[..., -1].numel()
                s = g
            elif mode == "full":
                s = g
            elif mode.startswith("span"):
                s = g * state["mask"].to(g.dtype)
            else:
                c = torch.full_like(g, rec[3] / rec[4])
                if mode in ("const2", "centered2"):
                    c[..., -1] = rec[5] / rec[6]
                    c[..., :-1] = (rec[3] - rec[5]) / (rec[4] - rec[6])
                s = c if mode.startswith("const") else g - c
            return out + s.unsqueeze(-1) * rec[1]
        return hook

    hs = [rec[0].register_forward_hook(mk(mn)) for mn, rec in mods.items()]
    t0 = time.time()
    cal = read_jsonl(RUNS / "ctrl" / "train_C.jsonl")[:a.ncal]
    state["mode"] = "cal"
    with torch.no_grad():
        for x in cal:
            ids = hf.encode(tok, x)
            if len(ids) <= a.maxtok:
                hf.run(lm, ids, hf.lids_for(tok, x))
    print(f"calibrated on {len(cal)} training items {time.time() - t0:.0f}s", flush=True)
    its = audit_items(tok, a.maxtok)
    if a.limit:
        its = its[::max(1, len(its) // a.limit)][:a.limit]
    enc = [(x, hf.encode(tok, x), hf.lids_for(tok, x)) for x in its]
    rows = []
    from pipeline.models.prompt import INSTR, prefix

    def span_ids(x, n):
        """Token class per position: 0 pre (header, state, question), 1 options, 2 tail (instruction, answer prefix)."""
        t = prefix(tok, x, False)
        o = tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        assert len(o) == n
        c1, c2 = t.rindex("\n\nOptions:\n"), t.rindex("\n\n" + INSTR)
        return torch.tensor([0 if e <= c1 else 1 if e <= c2 else 2 for _, e in o], device=hf.DEV)

    SPANS = {"span_pre": (0,), "span_options": (1,), "span_tail": (2,), "span_opt+tail": (1, 2), "span_pre+opt": (0, 1)}
    out = RUNS / f"pilots{bb.TAG}" / f"A_const_{a.arm}{'_L' + a.layers.replace(',', '-') if a.layers else ''}.jsonl"
    if a.spans:
        out = out.with_name(out.name.replace("A_const_", "A_span_"))
    for mode in (tuple(SPANS) if a.spans else ("base", "full", "const", "const2", "centered", "centered2")):
        state["mode"] = mode
        res = []
        with torch.no_grad():
            for x, ids, lids in enc:
                if a.spans:
                    cls = span_ids(x, len(ids))
                    state["mask"] = sum((cls == k) for k in SPANS[mode]).bool()
                lp, _ = hf.run(lm, ids, lids)
                res.append({"id": x["id"], "bench": x["bench"], "gold": x["gold"], "cfg": mode,
                            "lp": lp[0].cpu().numpy().round(4).tolist()})
        accJ = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if z["bench"].startswith("JevBench")] or [0])
        accD = np.mean([np.argmax(z["lp"]) == z["gold"] for z in res if not z["bench"].startswith("JevBench")])
        print(f"CONST {mode:10s} JevBench {100 * accJ:.1f} DI {100 * accD:.1f} t {time.time() - t0:.0f}s", flush=True)
        rows += res
        if not a.limit:
            write_jsonl(out, rows)
    for h in hs:
        h.remove()
    print("CONST DONE", flush=True)


if __name__ == "__main__":
    main()
