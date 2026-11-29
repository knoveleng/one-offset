"""Per-benchmark profiles (RQ2, "same benchmarks"): does the offset of one release help the same benchmarks as
the offset of another, as much as one release agrees with itself on other items?

For a release i and benchmark b: offset profile o_i(b) = acc(offset) - acc(base); remainder profile
r_i(b) = acc(release) - acc(offset) (the paper's "extra gain"). Two references: the release profile
acc(release) - acc(base) and the Remainder model's profile acc(remainder model) - acc(base). A naive correlation of two releases' profiles is inflated by the base model's
sampling error, which every profile shares (appendix, shared-base bias). The split-half estimator evaluates release i
on one random half of every benchmark's items and release j on the other half (each against the base on its own
half); i = j gives the reliability of one profile. Averaged over study.split_half.n random splits; an item and its
reversed copy stay together.

python -m pipeline.analysis.profiles   ->  results/analysis/profiles.{json,md}
"""
import numpy as np

from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import load, save


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def compute():
    cfg = config.load()
    st, var = cfg["study"]["split_half"], cfg["study"]["offset_variant"]
    exc = set(load("releases")["exceptions"])
    out = {}
    for base in config.audit_bases(cfg):
        ms = [e for b, e in config.models("releases", cfg) if b == base]
        S = [evals.scores(config.stage_dir(base) / f"A_split_{config.slug(e['repo'])}.jsonl") for e in ms]
        items = S[0].items
        assert all(s.items == items for s in S), "split-half needs the same items for every release"
        benches = evals.groups(S[0])["di"]
        ix = {b: S[0].by_bench[b] for b in benches}
        prof = {"offset": [(s.val[var], s.val["base"]) for s in S], "remainder": [(s.val["full"], s.val[var]) for s in S],
                "release": [(s.val["full"], s.val["base"]) for s in S],          # reference: whole releases
                "remainder_model": [(s.val["centered"], s.val["base"]) for s in S]}
        rng = np.random.default_rng(st["seed"])
        n = len(ms)
        R = {k: np.zeros((n, n)) for k in prof}
        for _ in range(st["n"]):
            halves = {}
            for b in benches:
                p = rng.permutation(ix[b])
                halves[b] = (p[: len(p) // 2], p[len(p) // 2:])
            for k, pr in prof.items():
                H = np.array([[[a[halves[b][h]].mean() - z[halves[b][h]].mean() for b in benches] for h in (0, 1)]
                              for a, z in pr])  # [model, half, bench]
                for i in range(n):
                    for j in range(n):
                        R[k][i, j] += corr(H[i, 0], H[j, 1])
        res = {"models": [e["name"] for e in ms], "n_bench": len(benches), "splits": st["n"]}
        for k, pr in prof.items():
            M = R[k] / st["n"]
            M = (M + M.T) / 2  # model i on half 1 with j on half 2, and the reverse
            rel = np.diag(M).copy()
            naive = np.array([[corr(np.array([pr[i][0][ix[b]].mean() - pr[i][1][ix[b]].mean() for b in benches]),
                                    np.array([pr[j][0][ix[b]].mean() - pr[j][1][ix[b]].mean() for b in benches]))
                               for j in range(n)] for i in range(n)])
            iu = np.triu_indices(n, 1)
            ceil = np.sqrt(np.outer(np.clip(rel, 1e-9, None), np.clip(rel, 1e-9, None)))
            res[k] = {"split_half": M, "reliability": rel, "naive": naive, "ceiling": ceil}
            for sub, keep in (("all", [True] * n), ("regular", [e["name"] not in exc for e in ms])):
                ok = [i for i in range(n) if keep[i] and rel[i] >= cfg["study"]["min_reliability"]]
                pairs = [(i, j) for a, i in enumerate(ok) for j in ok[a + 1:]]
                cross = np.array([M[i, j] for i, j in pairs])
                cl = np.array([ceil[i, j] for i, j in pairs])
                nv = np.array([naive[i, j] for i, j in pairs])
                res[k][sub] = {"models": [ms[i]["name"] for i in ok], "n_pairs": len(pairs),
                               "cross_mean": float(cross.mean()), "cross_min": float(cross.min()),
                               "cross_max": float(cross.max()), "ceiling_mean": float(cl.mean()),
                               "ratio": float(cross.mean() / cl.mean()), "naive_mean": float(nv.mean()),
                               "naive_min": float(nv.min()), "naive_max": float(nv.max()),
                               "rel_min": float(min(rel[i] for i in ok)), "rel_max": float(max(rel[i] for i in ok))}
        mo = np.array([[s.bench_acc(var)[b] - s.bench_acc("base")[b] for b in benches] for s in S])
        res["bench_offset_gain_mean"] = dict(zip(benches, mo.mean(0)))
        out[base] = res
    return {"unit": "Pearson r over benchmarks", "bases": out}


def render(res):
    for base, r in res["bases"].items():
        print(f"== {base}: {len(r['models'])} releases, {r['n_bench']} benchmarks, {r['splits']} splits")
        for k in ("offset", "remainder", "release", "remainder_model"):
            for sub in ("all", "regular"):
                d = r[k][sub]
                print(f"  {k:9s} {sub:7s} {len(d['models']):2d} releases: reliability {d['rel_min']:.2f}..{d['rel_max']:.2f}, "
                      f"cross-release {d['cross_mean']:.2f} ({d['cross_min']:.2f}..{d['cross_max']:.2f}) vs ceiling "
                      f"{d['ceiling_mean']:.2f}: ratio {d['ratio']:.2f}; naive {d['naive_mean']:.2f}")
        top = sorted(r["bench_offset_gain_mean"].items(), key=lambda kv: -kv[1])[:8]
        print("  benchmarks the offset helps most: " + ", ".join(f"{b} {100 * v:+.0f}" for b, v in top))


if __name__ == "__main__":
    save("profiles", compute(), render)
