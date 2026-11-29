"""Our own label-only LoRA adapters on Qwen3.5-4B (RQ3), and the full-item-set check of the headline releases.

adapters: the offset split of each adapter (and of H2O-Lightning-4B as a reference) on the full item set.
fullset:  the same split of seven headline releases on the full item set, next to their sample values.

python -m pipeline.analysis.adapters   ->  results/analysis/adapters.{json,md}
"""
import glob

from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import save

VARIANTS = ["full", "offset", "offset2", "centered"]
SHARES = {"offset2": "full", "offset": "full", "centered": "full"}


def compute():
    cfg = config.load()
    rows = []
    for key, a in cfg["adapters"].items():
        sc = evals.scores(config.stage_dir("qwen4b") / a["file"])
        rows.append({"key": key, "name": a["name"], "data": a["data"], "n_evals": sc.n_evals(),
                     "groups": evals.summary(sc, VARIANTS, share_of=SHARES),
                     "bench": {c: sc.bench_acc(c) for c in sc.cfgs}})
    names = {config.slug(e["repo"]): (b, e["name"]) for b, e in config.models("releases", cfg)}
    full = []
    for base in config.audit_bases(cfg):
        for f in sorted(glob.glob(str(config.stage_dir(base) / "A_splitfull_*.jsonl"))):
            s = f.split("A_splitfull_")[-1][:-len(".jsonl")]
            sc = evals.scores(f)
            full.append({"base": base, "name": names[s][1], "n_evals": sc.n_evals(),
                         "groups": evals.summary(sc, VARIANTS, share_of=SHARES, which=("di", "jev"))})
    return {"unit": "accuracy fractions", "adapters": rows, "fullset": full}


def render(res):
    for r in res["adapters"] + res["fullset"]:
        d = r["groups"]["di"]
        g, s = d["gain"], d["share"]["offset2"]
        print(f"{r['name']:18s} n={r['n_evals']:5d} base {100 * d['level']['base']['est']:.1f}  release {100 * g['full']['est']:+.1f} "
              f"[{100 * g['full']['lo']:+.1f},{100 * g['full']['hi']:+.1f}]  offset {100 * g['offset2']['est']:+.1f} "
              f"[{100 * g['offset2']['lo']:+.1f},{100 * g['offset2']['hi']:+.1f}]  share {100 * s['est']:.0f}% "
              f"[{100 * s['lo']:.0f},{100 * s['hi']:.0f}]  remainder {100 * g['centered']['est']:+.1f}")


if __name__ == "__main__":
    save("adapters", compute(), render)
