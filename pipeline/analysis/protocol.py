"""Evaluation protocol (setup and appendix): how answer-position skew and single-class slices manufacture
regressions, and how much text the public training corpus shares with the evaluation items.

- position skew: per release, benchmarks on which the release falls at least study.regression_points below the
  base, counted in the original option order and with the two orders averaged;
- single-class slices: share of the most frequent gold label on the excluded benchmarks;
- corpus overlap: share of evaluation items sharing a 13-word sequence with the public training corpus, and the
  remainder gain (release minus offset) of each regular release on high-overlap benchmarks against the others;
- distillation check: does LoRA-Distill's per-benchmark gain over LoRA-Clean follow H2O-Lightning-4B's remainder?

python -m pipeline.analysis.protocol   ->  results/analysis/protocol.{json,md}
"""
import collections
import json

import numpy as np

from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import load, save


def compute():
    cfg = config.load()
    st = cfg["study"]
    thr = st["regression_points"] / 100
    rel = load("releases")
    exc = set(rel["exceptions"])
    var = rel["variant"]
    sc0 = evals.scores(config.stage_dir("qwen4b") / "A_split_h2oai--h2o-lightning-4b.jsonl")
    skewed = sorted({sc0.bench_of[i] for i, f in zip(sc0.items, sc0.has_flip) if f})
    di = set(evals.groups(sc0)["di"]) | {st["groups"]["topic"], st["groups"]["taxtype"]}
    regress = []
    for r in rel["rows"]:
        if r["kind"] != "releases":
            continue
        b, f = r["bench"], r["bench_orig"]
        orig = [x for x in di if f["full"][x] - f["base"][x] <= -thr]
        avg = [x for x in di if b["full"][x] - b["base"][x] <= -thr]
        flip_only = {x: 2 * b["full"][x] - f["full"][x] - (2 * b["base"][x] - f["base"][x]) for x in skewed}
        regress.append({"name": r["name"], "base": r["base"], "orig": sorted(orig), "averaged": sorted(avg),
                        "skewed_gain": {x: {"orig": f["full"][x] - f["base"][x], "reversed": flip_only[x],
                                            "averaged": b["full"][x] - b["base"][x]} for x in skewed}})
    # single-class slices, from the earlier audit item set (they are excluded from every later item set)
    gold = collections.defaultdict(collections.Counter)
    with open(config.path("runs") / "pilots" / "A_const_T_r1_lr10.jsonl") as fh:
        for line in fh:
            row = json.loads(line)
            if row["cfg"] == "base" and row["bench"] in st["groups"]["single_class"]:
                gold[row["bench"]][row["gold"]] += 1
    single = {b: {"n": sum(c.values()), "top_share": max(c.values()) / sum(c.values())} for b, c in gold.items()}
    # corpus overlap
    cont = json.loads(config.path("contamination").read_text())
    share = {x["bench"]: x["share"] for x in cont["rows"]}
    hi = sorted(b for b, s in share.items() if s >= st["overlap_share"] and b in sc0.by_bench)
    lo = sorted(b for b in sc0.by_bench if evals.group_of(b) in ("di", "trained") and b not in hi)
    by_rem = []
    for r in rel["rows"]:
        if r["kind"] != "releases" or r["name"] in exc:
            continue
        rem = {x: r["bench"]["full"][x] - r["bench"][var][x] for x in hi + lo}
        by_rem.append({"name": r["name"], "base": r["base"], "overlap": float(np.mean([rem[x] for x in hi])),
                       "other": float(np.mean([rem[x] for x in lo]))})
    # distillation check
    ad = {a["key"]: a for a in load("adapters")["adapters"]}
    h2o = next(r for r in rel["rows"] if r["name"] == "H2O-Lightning-4B")
    bs = evals.groups(sc0)["di"]
    dg = np.array([ad["K32h"]["bench"]["full"][x] - ad["K32c"]["bench"]["full"][x] for x in bs])
    hr = np.array([h2o["bench"]["full"][x] - h2o["bench"][var][x] for x in bs])
    changed = [r for r in regress if r["orig"] != r["averaged"]]
    flips = {"releases_changed": len(changed),
             "removed": sum(len(set(r["orig"]) - set(r["averaged"])) for r in regress),
             "added": sum(len(set(r["averaged"]) - set(r["orig"])) for r in regress),
             "total_orig": sum(len(r["orig"]) for r in regress), "total_averaged": sum(len(r["averaged"]) for r in regress),
             "n_releases": len(regress)}
    d = np.array([r["overlap"] - r["other"] for r in by_rem])
    ov = {"n_releases": len(by_rem), "n_higher_on_overlap": int((d > 0).sum()), "mean_diff": float(d.mean()),
          "mean_overlap": float(np.mean([r["overlap"] for r in by_rem])),
          "mean_other": float(np.mean([r["other"] for r in by_rem]))}
    return {"unit": "differences of accuracy fractions", "skewed": skewed, "regressions": regress, "verdicts": flips,
            "overlap_summary": ov,
            "single_class": single, "overlap": {"share": share, "high": hi, "threshold": st["overlap_share"],
                                                "items_hit": len(cont["hit_ids"]), "remainder": by_rem},
            "distill_vs_h2o_remainder_r": float(np.corrcoef(dg, hr)[0, 1]), "n_bench": len(bs),
            "distill": {"bench": bs, "distill_minus_clean": dg, "h2o_extra": hr}}


def render(res):
    n_o = sum(len(r["orig"]) for r in res["regressions"])
    n_a = sum(len(r["averaged"]) for r in res["regressions"])
    v, ov = res["verdicts"], res["overlap_summary"]
    print(f"verdicts changed by averaging orders: {v['releases_changed']} of {v['n_releases']} releases; "
          f"{v['removed']} regressions removed, {v['added']} added")
    print(f"remainder higher on overlap benchmarks for {ov['n_higher_on_overlap']} of {ov['n_releases']} regular releases; "
          f"mean {100 * ov['mean_overlap']:+.1f} vs {100 * ov['mean_other']:+.1f}")
    print(f"skewed benchmarks (both orders): {', '.join(res['skewed'])}")
    print(f"regressions >= threshold over all releases: original order {n_o}, orders averaged {n_a}")
    for r in res["regressions"]:
        if r["orig"] != r["averaged"]:
            print(f"  {r['name']:20s} orig {r['orig']}  averaged {r['averaged']}")
    print("single-class slices:", {b: f"{100 * v['top_share']:.0f}% of {v['n']}" for b, v in res["single_class"].items()})
    o = res["overlap"]
    print(f"overlap >= {100 * o['threshold']:.0f}%: " + ", ".join(f"{b} {100 * o['share'][b]:.0f}%" for b in o["high"]))
    for r in o["remainder"]:
        print(f"  {r['name']:20s} remainder gain on overlap benchmarks {100 * r['overlap']:+5.1f}, others {100 * r['other']:+5.1f}")
    print(f"distillation gain profile vs H2O remainder profile: r = {res['distill_vs_h2o_remainder_r']:.2f} over {res['n_bench']} benchmarks")


if __name__ == "__main__":
    save("protocol", compute(), render)
