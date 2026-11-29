"""pipeline/cli.py — the one entry point for every stage, and the one override mechanism.

    python -m pipeline.cli <stage> [--set dotted.path=value ...]
    python -m pipeline.cli show-config [--set ...]

Every setting lives in config/default.yaml. A stage reads its parameters from `defaults.<stage>`; `run` holds what
applies to every stage (which base, the device, cache_only, force). Examples:

    python -m pipeline.cli split --set run.base=gemma --set "defaults.split.repos=[h2oai/h2o-lightning-e4b]"
    python -m pipeline.cli uoffset --set run.base=qwen2b --set defaults.uoffset.kcurve=true

Stages (GPU unless marked CPU):
  survey (CPU)    weight-difference statistics of releases          -> runs/survey/<repo>.json
  split           offset split of releases (also --save-bias, --shift)-> runs/pilots<tag>/A_split_<repo>.jsonl
  uoffset         shared offset, swaps, k-curve, scaled offsets       -> runs/pilots<tag>/A_uoffset*.jsonl
  repair          offset split of our own adapters                    -> runs/pilots<tag>/A_repair_<arm>.jsonl
  const           mechanism of a rank-1 adapter (offset, spans)       -> runs/pilots<tag>/A_const_*.jsonl, A_span_*
  lora            audits of adapters (ranks, flips, ablations)        -> runs/pilots<tag>/A_lora_*.jsonl
  train           training data and LoRA / offset training            -> runs/ctrl<tag>/
  bigdata, tsdata, contam (CPU)   data pools, the public-corpus mixes, the overlap scan -> runs/ctrl/
  merge, polish   own-model weight merges and their polish             -> runs/pilots<tag>/A_merge*.jsonl, runs/ctrl<tag>/
  gapmap, inhouse item construction and vLLM runs                     -> runs/gapmap/, runs/inhouse/
Analyses are separate (CPU, no model): python -m pipeline.analysis.<name>.
"""
import argparse
import datetime
import importlib
import json
import sys

import yaml

from pipeline import config

STAGES = ["survey", "split", "uoffset", "repair", "const", "lora", "train", "bigdata", "tsdata", "contam", "merge",
          "polish", "gapmap", "inhouse"]


def args_for(ap, stage):
    """The stage's parameters as an argparse-style namespace, all taken from config defaults.<stage>. The parser only
    documents names and types; it is never given command-line values (one override mechanism: --set)."""
    d = config.active()["defaults"][stage]
    ns = argparse.Namespace()
    for act in ap._actions:
        if act.dest == "help":
            continue
        if act.dest not in d:
            raise KeyError(f"defaults.{stage}.{act.dest} missing in config/default.yaml")
        v = d[act.dest]
        if v is None and (act.required or act.nargs in ("+",) or not act.option_strings):
            raise ValueError(f"set defaults.{stage}.{act.dest} (required), e.g. --set defaults.{stage}.{act.dest}=...")
        if act.choices and v not in act.choices:
            raise ValueError(f"defaults.{stage}.{act.dest}={v!r} not in {act.choices}")
        setattr(ns, act.dest, v)
    extra = set(d) - {a.dest for a in ap._actions}
    if extra:
        raise KeyError(f"defaults.{stage} has unknown keys {sorted(extra)}")
    return ns


def record(stage, cfg):
    """The resolved config of every invocation, next to the logs (the stage outputs themselves are the record that
    the work happened)."""
    d = config.path("runs", cfg) / "logs" / "run_configs"
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    (d / f"{stamp}_{stage}_{cfg['run']['base']}.json").write_text(json.dumps(
        {"stage": stage, "argv": sys.argv, "run": cfg["run"], "defaults": cfg["defaults"].get(stage, {})}, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=STAGES + ["show-config"])
    p.add_argument("--set", dest="overrides", action="append", default=[])
    a = p.parse_args(argv)
    cfg = config.load(a.overrides)
    if cfg["run"]["base"] not in cfg["bases"]:
        raise ValueError(f"run.base={cfg['run']['base']!r} not in bases {list(cfg['bases'])}")
    config.set_active(cfg)  # before any stage module is imported: they read it at import time
    if a.stage == "show-config":
        print(yaml.safe_dump(cfg, sort_keys=False))
        return
    record(a.stage, cfg)
    importlib.import_module(f"pipeline.stages.{a.stage}").main()


if __name__ == "__main__":
    main()
