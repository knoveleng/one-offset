"""Mechanism of a label-only adapter (RQ3 ablations), on the three bases of the earlier phase (Qwen3.5-4B,
Nemotron-3-Nano-4B, LFM3-VL-2B): rank 1 against rank 64; the offset and remainder of the rank-1 adapter; the
token span it must act on; layers, modules and strength (Qwen3.5-4B); offsets trained directly (bias vectors only).
All on the 6,551-item audit set in the original option order; groups: trained tasks, DI, JevBench.

python -m pipeline.analysis.mechanism   ->  results/analysis/mechanism.{json,md}
"""
from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import save

WHICH = ("trained", "di", "jev")


def compute():
    cfg = config.load()
    runs = config.path("runs", cfg)
    out = {}
    for key, m in cfg["mechanism"].items():
        d = runs / m["dir"]
        lr = m["lr_tag"]
        const = d / f"A_const_T_r1_{lr}.jsonl"
        spec = {"base": (const, "base"), "r1": (const, "full"), "r64": (d / "A_lora_ctrlT_audit.jsonl", "rank64"),
                "r1_rate64": (d / "A_lora_ctrlT_r1_audit.jsonl", "rank1"),
                "r1_seed1": (d / "A_lora_ctrlT_r1_s1_audit.jsonl", "rank1"),
                "offset": (const, "const"), "offset2": (const, "const2"), "remainder": (const, "centered"),
                "trained_offset": (d / f"A_offset_T_{m['offset_lr_tag']}.jsonl", "offset"),
                "trained_offset_seed1": (d / "A_offset_T_s1.jsonl", "offset")}
        span = d / f"A_span_T_r1_{lr}.jsonl"
        for s in ("span_pre", "span_options", "span_tail", "span_opt+tail", "span_pre+opt"):
            spec[s] = (span, s)
        abl = d / f"A_lora_ctrlT_r1_{lr}_ablate.jsonl"
        if abl.exists():
            for c in ("scale0.5", "scale1.5", "scale2.0", "only_attn", "only_linattn", "only_mlp", "layers(0, 8)",
                      "layers(8, 16)", "layers(0, 16)", "layers(16, 32)"):
                spec[c] = (abl, c)
        spec = {k: v for k, v in spec.items() if v[0].exists()}
        sc = evals.merged(spec)
        cfgs = [c for c in sc.cfgs if c != "base"]
        res = {"name": m["name"], "lr": m["lr"], "offset_lr": m["offset_lr"], "n_evals": sc.n_evals(),
               "summary": evals.summary(sc, cfgs, share_of={c: "r1" for c in cfgs if c != "r1"}, which=WHICH)}
        res["r1_minus_r64"] = {g: evals.contrast(sc, bs, "r1", "r64") for g, bs in evals.groups(sc).items() if g in WHICH}
        out[key] = res
    return {"unit": "accuracy fractions; shares of the rank-1 adapter's gain", "bases": out}


def render(res):
    for key, r in res["bases"].items():
        s = r["summary"]
        print(f"== {r['name']} (rank-1 lr {r['lr']}, n={r['n_evals']})")
        for g in WHICH:
            lv = s[g]["level"]
            print(f"  {g:8s} base {100 * lv['base']['est']:.1f} r64 {100 * lv['r64']['est']:.1f} r1 {100 * lv['r1']['est']:.1f}; "
                  f"r1-r64 {100 * r['r1_minus_r64'][g]['est']:+.1f} [{100 * r['r1_minus_r64'][g]['lo']:+.1f},{100 * r['r1_minus_r64'][g]['hi']:+.1f}]")
        for c in ("offset", "offset2", "remainder", "span_opt+tail", "span_pre", "trained_offset", "trained_offset_seed1"):
            if c in s["di"]["share"]:
                print(f"  share of r1 gain {c:22s} " + "  ".join(f"{g} {100 * s[g]['share'][c]['est']:5.0f}%" for g in WHICH if s[g]["share"].get(c)))


if __name__ == "__main__":
    save("mechanism", compute(), render)
