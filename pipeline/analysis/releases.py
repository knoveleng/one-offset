"""Offset split of every released model and control (RQ1, RQ3): gains of the release, its offset and its
remainder over the base, with paired intervals, on the 3,557-item sample; per-benchmark accuracies for the
profile and protocol analyses; weight-change statistics from the survey stage.

python -m pipeline.analysis.releases   ->  results/analysis/releases.{json,md}
"""
import json

from pipeline import config
from pipeline.analysis import evals
from pipeline.analysis._output import save

VARIANTS = ["full", "offset", "offset2", "centered", "nonmat"]


def survey(repo):
    p = config.path("survey") / f"{config.slug(repo)}.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())["summary"]
    return {"kind": s["kind"], "rel_median": s["rel_median"], "changed_matrices": s["changed_2d"],
            "changed_other": s["changed_other"], "energy_top": {k: s[f"e{k}"] for k in (1, 4, 16, 64)}}


def one(base, entry, kind, prefix="A_split_"):
    f = config.stage_dir(base) / f"{prefix}{config.slug(entry['repo'])}.jsonl"
    sc = evals.scores(f)
    shares = {v: "full" for v in ("offset", "offset2", "centered", "nonmat")}
    row = {"base": base, "repo": entry["repo"], "name": entry["name"], "kind": kind, "n_evals": sc.n_evals(),
           "groups": evals.summary(sc, VARIANTS, share_of=shares),
           "bench": {c: sc.bench_acc(c) for c in sc.cfgs},
           "bench_orig": {c: sc.bench_acc(c, "orig") for c in ("base", "full")},
           "survey": survey(entry["repo"])}
    for k in ("reason", "purpose"):
        if k in entry:
            row[k] = entry[k]
    return row


def exceptions(res=None):
    """Names of the releases off the ceiling: offset gain below study.ceiling.fraction x min(release gain,
    study.ceiling.points) on the DI average."""
    from pipeline.analysis._output import load
    c = config.load()["study"]
    res = res or load("releases")
    out = []
    for r in res["rows"]:
        if r["kind"] != "releases":
            continue
        g = r["groups"]["di"]["gain"]
        if g[res["variant"]]["est"] < c["ceiling"]["fraction"] * min(g["full"]["est"], c["ceiling"]["points"]):
            out.append(r["name"])
    return out


def compute():
    cfg = config.load()
    rows = [one(b, e, kind) for kind in ("releases", "excluded", "controls") for b, e in config.models(kind, cfg)]
    res = {"unit": "accuracy as a fraction; gains as differences of fractions", "rows": rows,
           "variant": cfg["study"]["offset_variant"]}
    res["exceptions"] = exceptions(res)
    return res


def render(res):
    v = res["variant"]
    print(f"Offset split (offset = {v}); DI = macro over its benchmarks; points.\n")
    print(f"{'base':7s} {'kind':9s} {'model':20s} {'DI base':>7s} {'release':>18s} {'offset':>18s} {'remainder':>18s}"
          f" {'share':>13s} {'Jev rel/off':>12s} {'relchg':>7s}")
    for r in res["rows"]:
        d = r["groups"]["di"]
        g = d["gain"]

        def f(e):
            return f"{100 * e['est']:+5.1f} [{100 * e['lo']:+5.1f},{100 * e['hi']:+5.1f}]"
        s = d["share"][v]
        sh = f"{100 * s['est']:4.0f} [{100 * s['lo']:.0f},{100 * s['hi']:.0f}]" if s and g["full"]["lo"] > 0.01 else "n/a"
        j = r["groups"]["jev"]["gain"]
        rc = f"{100 * r['survey']['rel_median']:.2f}%" if r["survey"] else "-"
        print(f"{r['base']:7s} {r['kind']:9s} {r['name'][:20]:20s} {100 * d['level']['base']['est']:7.1f} {f(g['full'])}"
              f" {f(g[v])} {f(g['centered'])} {sh:>13s} {100 * j['full']['est']:+5.1f}/{100 * j[v]['est']:+5.1f} {rc:>7s}")


    print("\nexceptions (offset below the ceiling rule):", ", ".join(res["exceptions"]))


if __name__ == "__main__":
    save("releases", compute(), render)
