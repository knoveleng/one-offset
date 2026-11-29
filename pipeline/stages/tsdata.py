"""Exposure experiment data (2026-11-17, docs/06 R10): two 32k label-only mixes from the public corpus that released
decision models train on (tasksource/tasksource-jev-typed-decisions, config default, split train; 751 source tasks).

  train_K32c ("clean")   : 32k items, round-robin over the source tasks that are NOT Decision Index benchmark families
  train_K32x ("exposed") : the same items with 6k replaced by train items of the DI benchmark families the corpus
                           contains (ANLI, WinoGrande, HellaSwag, BANKING77, CLINC150, ARC, HoVer, ContractNLI,
                           RAGTruth, iSarcasmEval, Humicroedit, Amazon ESCI, NLI4CT), ~equal per family
Same size, same recipe; they differ only in exposure to the benchmark families. Rules as in s1.ctrl data: hard label
(choice / noul rows, max target probability >= 0.7), 2..26 options, <= 1,600 Qwen tokens, no 13-gram shared with
the gap-map (DI), JevBench or in-house items. Excluded sources: UltraFeedback, ToolACE (user rule), anything named
after an LLM vendor. Evaluation rows are never used: only the corpus's train split, decontaminated.
python -m pipeline.cli tsdata
"""
import collections
import random
import re

from transformers import AutoTokenizer

from pipeline.models import hf
from pipeline.common import RUNS, write_jsonl
from pipeline.stages.train import MAXTOK, eval_grams, grams, item_text

OUT = RUNS / "ctrl"
EXPOSED = {"ANLI": r"^anli/", "WinoGrande": r"^winogrande", "HellaSwag": r"^hellaswag", "BANKING77": r"^banking77",
           "CLINC150+OOS": r"^clinc_oos", "ARC": r"^ai2_arc", "HoVer claim verification": r"^hover",
           "ContractNLI": r"^contract-nli", "RAGTruth response-level hallucination": r"^ragtruth",
           "iSarcasmEval": r"sarcasm", "Humicroedit": r"^humicroedit", "Amazon ESCI": r"^esci", "NLI4CT": r"^nli4ct"}
BANNED = r"ultrafeedback|toolace|claude|anthropic|opus|sonnet|haiku|gpt|openai|gemini"


def family(src):
    for f, p in EXPOSED.items():
        if re.search(p, src, re.I):
            return f
    return None


def main():
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    eg = eval_grams()
    ds = load_dataset("tasksource/tasksource-jev-typed-decisions", "default", split="train")
    rng = random.Random(0)
    order = list(range(len(ds)))
    rng.shuffle(order)
    by, cap, drop = collections.defaultdict(list), 700, collections.Counter()
    for i in order:
        r = ds[i]
        src = r["source"]
        if len(by[src]) >= cap:
            continue
        if re.search(BANNED, src, re.I):
            drop["banned source"] += 1; continue
        if r["kind"] not in ("choice", "noul") or not 2 <= len(r["options"]) <= 26 or max(r["target"]) < 0.7:
            drop["kind/options/soft"] += 1; continue
        x = {"id": "ts-" + r["id"], "dataset": src, "state": r["state"] or "{}", "question": r["question"],
             "options": [str(o) for o in r["options"]], "gold": max(range(len(r["target"])), key=lambda k: r["target"][k])}
        if not all(x["options"]) or len(hf.encode(tok, x)) > MAXTOK:
            drop["long/empty"] += 1; continue
        if grams(item_text(x)) & eg:
            drop["13-gram overlap with eval"] += 1; continue
        by[src].append(x)
    print("sources kept", len(by), "dropped", dict(drop), flush=True)
    clean = {s: v for s, v in by.items() if family(s) is None}
    expo = collections.defaultdict(list)
    for s, v in by.items():
        if family(s):
            expo[family(s)] += v
    rr = []
    pools = {s: list(v) for s, v in clean.items()}
    while len(rr) < 32000 and any(pools.values()):
        for s in sorted(pools):
            if pools[s] and len(rr) < 32000:
                rr.append(pools[s].pop())
    K32c = list(rr)
    per = 6000 // len(expo)
    ex = []
    for f in sorted(expo):
        rng.shuffle(expo[f])
        ex += expo[f][:per]
    K32x = rr[:32000 - len(ex)] + ex   # rr is round-robin ordered: dropping its tail removes ~equally from every source
    for name, z in (("K32c", K32c), ("K32x", K32x)):
        z = list(z)
        rng.shuffle(z)
        write_jsonl(OUT / f"train_{name}.jsonl", z)
        print(name, len(z), "sources", len({x["dataset"] for x in z}), flush=True)
    print("exposed items per family:", {f: min(per, len(v)) for f, v in sorted(expo.items())}, "total", len(ex), flush=True)
    print("TSDATA DONE", flush=True)


if __name__ == "__main__":
    main()
