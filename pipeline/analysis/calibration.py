"""Is the offset an output-level calibration? (RQ2 baselines, and the redundancy of the two parts.)

Output-level baselines act on the base's label log-probabilities only, with no change inside the network:
  prior        subtract the mean log-probability of each label position (label-free), one vector per option count
  bias         add a bias per label position fitted on gold labels (maximum likelihood), one vector per option count
  prior_bench  the label-free correction estimated per benchmark (uses the benchmark's identity)
  bias_bench   the fitted bias per benchmark
Each is estimated on one half of the evaluation items (by a hash of the item id) and applied to the other half.
They are compared, paired on the same items, with the Shared Offset run of each base.

Label skew: total-variation distance between a model's predicted-label histogram and the gold histogram of a
benchmark, averaged over DI benchmarks.

Redundancy (every release): of the DI items the base gets wrong, which the Offset model, the Remainder model and
the release get right; the release minus the Remainder model (what removing the offset costs the release).

python -m pipeline.analysis.calibration   ->  results/analysis/calibration.{json,md}
"""
import collections
import json
import zlib

import numpy as np

from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import save

BASELINES = ["prior", "bias", "prior_bench", "bias_bench"]


def _fold(i):
    return zlib.crc32(i.replace(evals.FLIP, "").encode()) % 2


def _fit_bias(lp, gold, steps=2000):
    c = np.zeros(lp.shape[1])
    target = np.bincount(gold, minlength=lp.shape[1]) / len(gold)
    for _ in range(steps):  # concave log-likelihood; plain gradient ascent
        z = lp + c
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        c += target - p.mean(0)
    return c


def baseline_rows(base_rows):
    """Rows of the four output-level baselines from the base's rows (cross-fitted on two halves)."""
    keys = {"prior": lambda r: len(r["lp"]), "bias": lambda r: len(r["lp"]),
            "prior_bench": lambda r: (r["bench"], len(r["lp"])), "bias_bench": lambda r: (r["bench"], len(r["lp"]))}
    out = []
    for name, key in keys.items():
        fit = {}
        for f in (0, 1):
            grp = collections.defaultdict(list)
            for r in base_rows:
                if _fold(r["id"]) != f:
                    grp[key(r)].append(r)
            for k, rs in grp.items():
                lp = np.array([r["lp"] for r in rs])
                fit[f, k] = (-lp.mean(0) if name.startswith("prior")
                             else _fit_bias(lp, np.array([r["gold"] for r in rs])))
        for r in base_rows:
            c = fit.get((_fold(r["id"]), key(r)))
            lp = np.array(r["lp"]) + (c if c is not None else 0.0)
            out.append({**r, "cfg": name, "lp": lp.tolist()})
    return out


def label_skew(rows, benches):
    by = collections.defaultdict(list)
    for r in rows:
        if r["bench"] in benches:
            by[r["bench"]].append(r)
    tv = []
    for rs in by.values():
        k = max(len(r["lp"]) for r in rs)
        p = np.bincount([int(np.argmax(r["lp"])) for r in rs], minlength=k) / len(rs)
        g = np.bincount([r["gold"] for r in rs], minlength=k) / len(rs)
        tv.append(0.5 * np.abs(p - g).sum())
    return float(np.mean(tv))


def shared(cfg):
    out = {}
    for base, spec in cfg["shared_offset"].items():
        rows = list(evals._read(str(config.stage_dir(base) / spec["file"])))
        b = [r for r in rows if r["cfg"] == "base"]
        s = [{**r, "cfg": "shared"} for r in rows if r["cfg"] == spec["mean"]]
        extra = baseline_rows(b)
        # the label-free per-benchmark correction applied on top of the Shared Offset model
        on_top = [{**r, "cfg": "shared+prior_bench"} for r in baseline_rows(s) if r["cfg"] == "prior_bench"]
        sc = evals.Scores(b + s + extra + on_top)
        di = evals.groups(sc)["di"]
        cfgs = BASELINES + ["shared", "shared+prior_bench"]
        bt = sc.boot(di, ["base"] + cfgs)
        res = {"n_evals": sc.n_evals(), "base_level": sc.macro("base", di),
               "gain": {c: evals.contrast(sc, di, c, "base", bt) for c in cfgs},
               "shared_minus": {c: evals.contrast(sc, di, "shared", c, bt) for c in BASELINES},
               "label_skew": {"base": label_skew(b, set(di)), "shared": label_skew(s, set(di))}}
        out[base] = res
    return out


def redundancy(cfg):
    rows_out = []
    for base, e in config.models("releases", cfg):
        f = config.stage_dir(base) / f"A_split_{config.slug(e['repo'])}.jsonl"
        sc = evals.scores(f)
        di = evals.groups(sc)["di"]
        v = cfg["study"]["offset_variant"]
        ix = np.concatenate([sc.by_bench[b] for b in di])
        wrong = sc.val["base"][ix] < 1
        fix = {c: (sc.val[c][ix] > sc.val["base"][ix]) & wrong for c in (v, "centered", "full")}
        raw = list(evals._read(str(f)))
        row = {"base": base, "name": e["name"],
               "n_base_wrong": int(wrong.sum()),
               "fixed": {c: int(m.sum()) for c, m in fix.items()},
               "offset_fixed_also_remainder": int((fix[v] & fix["centered"]).sum()),
               "offset_fixed_also_release": int((fix[v] & fix["full"]).sum()),
               "release_minus_remainder": evals.contrast(sc, di, "full", "centered"),
               "label_skew": {c: label_skew([r for r in raw if r["cfg"] == c], set(di))
                              for c in ("base", v, "centered", "full")}}
        rows_out.append(row)
    return rows_out


def compute():
    cfg = config.load()
    return {"unit": "differences of accuracy fractions; label skew as a total-variation distance (0..1)",
            "shared": shared(cfg), "releases": redundancy(cfg), "variant": cfg["study"]["offset_variant"]}


def render(res):
    print("Output-level baselines on the base against the Shared Offset (DI gain, points)\n")
    for base, r in res["shared"].items():
        g = r["gain"]
        print(f"{base}: " + "  ".join(f"{c} {100 * g[c]['est']:+.1f} [{100 * g[c]['lo']:+.1f},{100 * g[c]['hi']:+.1f}]" for c in g))
        print("   shared minus: " + "  ".join(f"{c} {100 * e['est']:+.1f} [{100 * e['lo']:+.1f},{100 * e['hi']:+.1f}]"
                                              for c, e in r["shared_minus"].items()))
        print(f"   label skew: base {r['label_skew']['base']:.3f}  shared {r['label_skew']['shared']:.3f}")
    v = res["variant"]
    print("\nRedundancy per release (DI items the base gets wrong)\n")
    print(f"{'base':7s} {'release':20s} {'wrong':>6s} {'off':>5s} {'rem':>5s} {'rel':>5s} {'off&rem':>8s} {'rel-rem':>20s}  skew base/off/rem/rel")
    for r in res["releases"]:
        d = r["release_minus_remainder"]
        k = r["label_skew"]
        print(f"{r['base']:7s} {r['name'][:20]:20s} {r['n_base_wrong']:6d} {r['fixed'][v]:5d} {r['fixed']['centered']:5d} "
              f"{r['fixed']['full']:5d} {r['offset_fixed_also_remainder']:8d} {100 * d['est']:+6.1f} [{100 * d['lo']:+5.1f},{100 * d['hi']:+5.1f}]"
              f"  {k['base']:.2f}/{k[v]:.2f}/{k['centered']:.2f}/{k['full']:.2f}")


if __name__ == "__main__":
    save("calibration", compute(), render)
