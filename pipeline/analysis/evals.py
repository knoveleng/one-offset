"""pipeline/analysis/evals.py — the one implementation of scoring and statistics on stage outputs.

A stage output is a JSONL file with one row per (item, variant): {"id", "bench", "gold", "cfg", "lp"}. Items of
benchmarks with a skewed gold position also appear with the options reversed (id + "~flip").

- An item's score is its correctness, averaged over the two option orders when the reversed copy exists.
- A benchmark's accuracy is the mean item score; a group's accuracy (DI, JevBench, ...) is the macro average over
  its benchmarks.
- Intervals are paired bootstraps: items resampled with replacement within each benchmark (an item and its reversed
  copy together), the same resample for every variant of a file, percentiles 2.5 / 97.5.
All values are fractions (accuracy 0..1; differences in fractions); tables and figures convert to percent / points.
"""
import collections
import json
from functools import lru_cache

import numpy as np

from pipeline import config

FLIP = "~flip"


class Scores:
    """Per-item scores of every variant in one stage-output file."""

    def __init__(self, rows):
        corr = collections.defaultdict(dict)
        bench = {}
        for r in rows:
            corr[r["cfg"]][r["id"]] = float(int(np.argmax(r["lp"])) == r["gold"])
            bench[r["id"].replace(FLIP, "")] = r["bench"]
        self.cfgs = list(corr)
        self.items = sorted(bench)
        self.bench_of = bench
        self.by_bench = collections.defaultdict(list)
        for k, i in enumerate(self.items):
            self.by_bench[bench[i]].append(k)
        self.by_bench = {b: np.array(ix) for b, ix in sorted(self.by_bench.items())}
        self.orig = {c: np.array([corr[c][i] for i in self.items]) for c in self.cfgs}
        self.flip = {c: np.array([corr[c].get(i + FLIP, np.nan) for i in self.items]) for c in self.cfgs}
        self.val = {c: np.where(np.isnan(self.flip[c]), self.orig[c], (self.orig[c] + self.flip[c]) / 2)
                    for c in self.cfgs}
        self.has_flip = ~np.isnan(self.flip[self.cfgs[0]])

    @property
    def benches(self):
        return list(self.by_bench)

    def n_evals(self):
        """Evaluations per variant: items plus reversed copies."""
        return int(len(self.items) + self.has_flip.sum())

    def bench_acc(self, cfg, kind="val"):
        v = getattr(self, kind)[cfg]
        return {b: float(np.mean(v[ix])) for b, ix in self.by_bench.items()}

    def macro(self, cfg, benches, kind="val"):
        a = self.bench_acc(cfg, kind)
        return float(np.mean([a[b] for b in benches]))

    def boot(self, benches, cfgs=None, n=None, seed=None):
        """{cfg: array[n]} of bootstrap macro accuracies over `benches`, paired across cfgs."""
        st = config.load()["study"]["bootstrap"]
        n, seed = n or st["n"], st["seed"] if seed is None else seed
        cfgs = cfgs or self.cfgs
        rng = np.random.default_rng(seed)
        out = {c: np.zeros(n) for c in cfgs}
        for b in benches:
            ix = self.by_bench[b]
            draw = ix[rng.integers(0, len(ix), size=(n, len(ix)))]
            for c in cfgs:
                out[c] += self.val[c][draw].mean(1)
        return {c: v / len(benches) for c, v in out.items()}


@lru_cache(maxsize=None)
def _read(path):
    with open(path) as f:
        return tuple(json.loads(line) for line in f if line.strip())


def scores(path):
    return Scores(_read(str(path)))


def merged(spec):
    """One Scores object from variants of several files that share an item set: {new_cfg: (path, cfg)}. Lets
    contrasts between runs stored in different files stay paired."""
    rows = []
    for new, (p, c) in spec.items():
        rows += [{**r, "cfg": new} for r in _read(str(p)) if r["cfg"] == c]
    return Scores(rows)


# ---- benchmark groups -----------------------------------------------------------------------------------------

def group_of(bench, study=None):
    g = (study or config.load()["study"])["groups"]
    if bench in g["single_class"]:
        return "excluded"
    if bench.startswith(g["jevbench_prefix"]):
        return "jev"
    if bench == g["topic"]:
        return "topic"
    if bench == g["taxtype"]:
        return "tax"
    if bench in g["trained"]:
        return "trained"
    return "di"


def groups(sc):
    """{group: [benchmarks]} present in a Scores object."""
    out = collections.defaultdict(list)
    for b in sc.benches:
        out[group_of(b)].append(b)
    return dict(out)


# ---- estimates -------------------------------------------------------------------------------------------------

def est(point, samples):
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if point is None or not np.isfinite(point) or len(s) < 0.9 * len(np.asarray(samples)):
        return None  # undefined (a share of a gain that is zero in some resamples)
    return {"est": float(point), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5)),
            "se": float(np.std(s, ddof=1))}


def contrast(sc, benches, a, b, boot=None):
    """Macro accuracy of variant a minus variant b, with its paired interval."""
    boot = boot or sc.boot(benches, [a, b])
    return est(sc.macro(a, benches) - sc.macro(b, benches), boot[a] - boot[b])


def share(sc, benches, part, whole, ref="base", boot=None):
    """(part - ref) / (whole - ref): the share of `whole`'s gain that `part` reaches."""
    boot = boot or sc.boot(benches, [part, whole, ref])
    whole_gain = sc.macro(whole, benches) - sc.macro(ref, benches)
    pt = (sc.macro(part, benches) - sc.macro(ref, benches)) / whole_gain if abs(whole_gain) > 1e-9 else None
    den = boot[whole] - boot[ref]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(np.abs(den) > 1e-9, (boot[part] - boot[ref]) / den, np.nan)
    return est(pt, s)


def summary(sc, cfgs, ref="base", share_of=None, which=("di", "jev", "topic", "tax")):
    """Levels and gains (with intervals) of each cfg per group; optional shares of share_of's gain."""
    g = groups(sc)
    out = {}
    for name in which:
        if name not in g:
            continue
        bs = g[name]
        bt = sc.boot(bs, [c for c in {ref, *cfgs, *(share_of or {}).values()} if c in sc.cfgs])
        d = {"n_bench": len(bs), "n_items": int(sum(len(sc.by_bench[b]) for b in bs)),
             "level": {c: est(sc.macro(c, bs), bt[c]) for c in bt}}
        d["gain"] = {c: contrast(sc, bs, c, ref, bt) for c in cfgs if c in sc.cfgs and c != ref}
        if share_of:
            d["share"] = {p: share(sc, bs, p, w, ref, bt) for p, w in share_of.items() if p in sc.cfgs}
        out[name] = d
    return out
