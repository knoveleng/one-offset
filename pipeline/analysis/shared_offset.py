"""Shared offset (RQ2): the base plus the average of several releases' offsets; each tested release's own offset
against the average of the others' (leave-one-out); the number of releases averaged (Qwen3.5-4B); the scaled
offsets of the two large-update exceptions (Qwen3.5-2B). Paired intervals within each run.

python -m pipeline.analysis.shared_offset   ->  results/analysis/shared_offset.{json,md}
"""
from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import save


def compute():
    cfg = config.load()
    names = {e["repo"].split("/")[-1]: e["name"] for _, e in config.models("releases", cfg)}
    out = {}
    for base, spec in cfg["shared_offset"].items():
        d = config.stage_dir(base)
        sc = evals.scores(d / spec["file"])
        g = evals.groups(sc)
        res = {"mean_cfg": spec["mean"], "n_models": int(spec["mean"].replace("mean", "")), "n_evals": sc.n_evals()}
        res["summary"] = evals.summary(sc, [c for c in sc.cfgs if c != "base"])
        swaps = []
        for c in sc.cfgs:
            if c.startswith("own:"):
                m = c[4:]
                row = {"model": m, "name": names.get(m, m)}
                for grp in ("di", "jev"):
                    bs = g[grp]
                    bt = sc.boot(bs, ["base", c, "loo:" + m])
                    row[grp] = {"own": evals.contrast(sc, bs, c, "base", bt),
                                "others": evals.contrast(sc, bs, "loo:" + m, "base", bt),
                                "others_minus_own": evals.contrast(sc, bs, "loo:" + m, c, bt)}
                swaps.append(row)
        res["swaps"] = swaps
        if "kcurve" in spec:
            kc = evals.scores(d / spec["kcurve"])
            res["kcurve"] = evals.summary(kc, [c for c in kc.cfgs if c != "base"], which=("di", "jev"))
            import random
            rng = random.Random(spec["kcurve_seed"])  # the draws the stage made, reproduced to name their members
            res["kcurve_draws"] = {f"k{k}_draw{i}": [names.get(m.split("/")[-1], m) for m in rng.sample(spec["models"], k)]
                                   for k in spec["kcurve_k"] for i in range(3)}
        if "scaled" in spec:
            ss = evals.scores(d / spec["scaled"])
            res["scaled"] = evals.summary(ss, [c for c in ss.cfgs if c.startswith("own:")], which=("di", "jev"))
        out[base] = res
    return {"unit": "differences of accuracy fractions", "bases": out}


def render(res):
    for base, r in res["bases"].items():
        s = r["summary"]["di"]["gain"][r["mean_cfg"]]
        j = r["summary"]["jev"]["gain"][r["mean_cfg"]]
        print(f"{base}: base + average offset of {r['n_models']} releases: DI {100 * s['est']:+.1f} "
              f"[{100 * s['lo']:+.1f}, {100 * s['hi']:+.1f}], JevBench {100 * j['est']:+.1f} [{100 * j['lo']:+.1f}, {100 * j['hi']:+.1f}]")
        for w in r["swaps"]:
            o, a, dd = (w["di"][k] for k in ("own", "others", "others_minus_own"))
            print(f"   {w['name']:20s} own {100 * o['est']:+5.1f}  others {100 * a['est']:+5.1f}  "
                  f"others-own {100 * dd['est']:+5.1f} [{100 * dd['lo']:+5.1f},{100 * dd['hi']:+5.1f}]")
        for key in ("kcurve", "scaled"):
            if key in r:
                print(f"   {key}: " + "; ".join(f"{c} DI {100 * v['est']:+.1f} / Jev {100 * r[key]['jev']['gain'][c]['est']:+.1f}"
                                            for c, v in r[key]["di"]["gain"].items()))


if __name__ == "__main__":
    save("shared_offset", compute(), render)
