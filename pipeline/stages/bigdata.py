"""Larger and more varied label-only training pool (2026-11-16), for the "two regimes" test (docs/06):
does a decision adapter move from offset-like (docs/04 §7) to an input-dependent map (as the released H2O updates,
§8) when the training data grows in size and task variety?

Pool: public TRAIN splits only, loaded from the Hub (parquet datasets), up to --cap items per task. None of these is a
Decision Index / JevBench / in-house benchmark; every item is 13-gram checked against the gap-map items, JevBench and
the in-house set, and cut at 1,600 Qwen tokens (same rules as s1.ctrl data). Excluded on purpose: tasks that are DI
benchmarks or their direct siblings (irony/sarcasm, FEVER/HoVer, SWAG, intent sets), UltraFeedback, ToolACE, any
LLM-generated data.

Mixes written to runs/ctrl (shared by all backbones), nested so that only scale / variety grows:
  train_V16 = train_T (8k)  + 8k  new varied items
  train_V32 = train_V16     + 16k new varied items
  train_V64 = train_V32     + 32k new varied items
  train_S16 = train_T (8k)  + 8k  more items from the SAME 11 filler sources as arm C (size-only control)
python -m pipeline.cli bigdata pool ; python -m pipeline.cli bigdata mix
"""
import argparse

from pipeline.cli import args_for
import collections
import json
import random
import re

from transformers import AutoTokenizer

from pipeline.models import hf
from pipeline.common import RUNS, read_jsonl, write_jsonl
from pipeline.stages.train import ARCH, FILL, MAXTOK, eval_grams, grams, item_text

OUT = RUNS / "ctrl"
YN = ["yes", "no"]


def _clean(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def _cls(name, rows, text, label, names, question, state=None):
    """Classification: fixed label list as options."""
    out = []
    for r in rows:
        y = r[label]
        if not isinstance(y, int) or not 0 <= y < len(names):
            continue
        out.append({"dataset": name, "state": _clean(state(r)) if state else "{}",
                    "question": question + "\n" + text(r), "options": list(names), "gold": y})
    return out


def loaders():
    from datasets import load_dataset as L
    nli = ["entailment: the hypothesis follows from the premise", "neutral: the hypothesis may or may not be true",
           "contradiction: the hypothesis contradicts the premise"]
    pair = lambda a, b, la="Sentence 1", lb="Sentence 2": (lambda r: f"{la}: {_clean(r[a])}\n{lb}: {_clean(r[b])}")
    yield "mnli", lambda: _cls("mnli", L("nyu-mll/multi_nli", split="train"), pair("premise", "hypothesis", "Premise", "Hypothesis"),
                               "label", nli, "What is the relationship between the premise and the hypothesis?")
    yield "snli", lambda: _cls("snli", L("stanfordnlp/snli", split="train"), pair("premise", "hypothesis", "Premise", "Hypothesis"),
                               "label", nli, "Does the premise entail, contradict, or leave open the hypothesis?")
    yield "qnli", lambda: _cls("qnli", L("nyu-mll/glue", "qnli", split="train"), pair("question", "sentence", "Question", "Sentence"),
                               "label", ["yes: the sentence answers the question", "no: the sentence does not answer it"],
                               "Does the sentence contain the answer to the question?")
    yield "rte", lambda: _cls("rte", L("nyu-mll/glue", "rte", split="train"), pair("sentence1", "sentence2", "Text", "Claim"),
                              "label", ["yes: the claim follows from the text", "no: the claim does not follow"],
                              "Does the claim follow from the text?")
    yield "mrpc", lambda: _cls("mrpc", L("nyu-mll/glue", "mrpc", split="train"), pair("sentence1", "sentence2"),
                               "label", ["no: different meaning", "yes: same meaning"], "Do the two sentences mean the same thing?")
    yield "qqp", lambda: _cls("qqp", L("nyu-mll/glue", "qqp", split="train"), pair("question1", "question2", "Question 1", "Question 2"),
                              "label", ["no: not duplicates", "yes: duplicates"], "Are these two questions asking the same thing?")
    yield "cola", lambda: _cls("cola", L("nyu-mll/glue", "cola", split="train"), lambda r: _clean(r["sentence"]),
                               "label", ["no: not acceptable", "yes: acceptable"], "Is this sentence grammatically acceptable English?")
    yield "sst2", lambda: _cls("sst2", L("nyu-mll/glue", "sst2", split="train"), lambda r: _clean(r["sentence"]),
                               "label", ["negative", "positive"], "What is the sentiment of this review snippet?")
    yield "paws", lambda: _cls("paws", L("google-research-datasets/paws", "labeled_final", split="train"), pair("sentence1", "sentence2"),
                               "label", ["no: not paraphrases", "yes: paraphrases"], "Are the two sentences paraphrases of each other?")
    yield "ag_news", lambda: _cls("ag_news", L("fancyzhx/ag_news", split="train"), lambda r: _clean(r["text"]),
                                  "label", ["World", "Sports", "Business", "Sci/Tech"], "Which news category fits this article?")
    yield "dbpedia", lambda: _cls("dbpedia", L("fancyzhx/dbpedia_14", split="train"), lambda r: _clean(r["title"]) + ". " + _clean(r["content"]),
                                  "label", ["Company", "Educational institution", "Artist", "Athlete", "Office holder",
                                            "Mean of transportation", "Building", "Natural place", "Village", "Animal", "Plant",
                                            "Album", "Film", "Written work"], "Which category does this entry belong to?")
    yield "emotion", lambda: _cls("emotion", L("dair-ai/emotion", "split", split="train"), lambda r: _clean(r["text"]),
                                  "label", ["sadness", "joy", "love", "anger", "fear", "surprise"], "Which emotion does the message express?")
    yield "imdb", lambda: _cls("imdb", L("stanfordnlp/imdb", split="train"), lambda r: "(see the review)",
                               "label", ["negative", "positive"], "Is this film review negative or positive?",
                               state=lambda r: "Review: " + r["text"])
    yield "yelp", lambda: _cls("yelp", L("Yelp/yelp_review_full", split="train"), lambda r: "(see the review)",
                               "label", ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"], "How many stars did the reviewer give?",
                               state=lambda r: "Review: " + r["text"])
    for cfg, names, q in (("sentiment", ["negative", "neutral", "positive"], "What is the sentiment of this post?"),
                          ("hate", ["no: not hateful", "yes: hateful"], "Is this post hateful?"),
                          ("offensive", ["no: not offensive", "yes: offensive"], "Is this post offensive?")):
        yield f"tweet_{cfg}", (lambda cfg=cfg, names=names, q=q: _cls(f"tweet_{cfg}", L("cardiffnlp/tweet_eval", cfg, split="train"),
                                                                     lambda r: _clean(r["text"]), "label", names, q))
    yield "trec", lambda: _cls("trec", L("CogComp/trec", split="train"), lambda r: _clean(r["text"]), "coarse_label",
                               ["abbreviation", "entity", "description or definition", "human or group", "location", "numeric value"],
                               "What kind of answer does this question ask for?")

    def race():
        out = []
        for r in L("ehovy/race", "all", split="train"):
            out.append({"dataset": "race", "state": "Passage: " + r["article"], "question": _clean(r["question"]),
                        "options": [_clean(o) for o in r["options"]], "gold": "ABCD".index(r["answer"])})
        return out
    yield "race", race

    def mcq(name, repo, cfg, q, ch, ans, state=None, split="train"):
        def f():
            out = []
            for r in (L(repo, cfg, split=split) if cfg else L(repo, split=split)):
                labels, texts = ch(r)
                a = ans(r)
                if a not in labels or not 2 <= len(texts) <= 8:
                    continue
                out.append({"dataset": name, "state": _clean(state(r)) if state else "{}", "question": _clean(q(r)),
                            "options": [_clean(t) for t in texts], "gold": labels.index(a)})
            return out
        return f
    yield "openbookqa", mcq("openbookqa", "allenai/openbookqa", "main", lambda r: r["question_stem"],
                            lambda r: (r["choices"]["label"], r["choices"]["text"]), lambda r: r["answerKey"])
    yield "qasc", mcq("qasc", "allenai/qasc", None, lambda r: r["question"],
                      lambda r: (r["choices"]["label"], r["choices"]["text"]), lambda r: r["answerKey"],
                      state=lambda r: "Facts: " + r["fact1"] + " " + r["fact2"])

    def sciq():
        out, rng = [], random.Random(1)
        for r in L("allenai/sciq", split="train"):
            opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
            order = list(range(4)); rng.shuffle(order)
            out.append({"dataset": "sciq", "state": _clean(r["support"]) or "{}", "question": _clean(r["question"]),
                        "options": [_clean(opts[i]) for i in order], "gold": order.index(0)})
        return out
    yield "sciq", sciq

    def cosmos():
        out = []
        for r in L("allenai/cosmos_qa", split="train"):
            out.append({"dataset": "cosmos_qa", "state": "Context: " + r["context"], "question": _clean(r["question"]),
                        "options": [_clean(r[f"answer{i}"]) for i in range(4)], "gold": int(r["label"])})
        return out
    yield "cosmos_qa", cosmos

    def piqa():
        return [{"dataset": "piqa", "state": "{}", "question": "Which solution achieves the goal?\nGoal: " + _clean(r["goal"]),
                 "options": [_clean(r["sol1"]), _clean(r["sol2"])], "gold": int(r["label"])}
                for r in L("ybisk/piqa", split="train")]
    yield "piqa", piqa

    def siqa():
        return [{"dataset": "social_i_qa", "state": "Context: " + r["context"], "question": _clean(r["question"]),
                 "options": [_clean(r["answerA"]), _clean(r["answerB"]), _clean(r["answerC"])], "gold": int(r["label"]) - 1}
                for r in L("allenai/social_i_qa", split="train")]
    yield "social_i_qa", siqa

    def logiqa():
        out = []
        for r in L("lucasmccabe/logiqa", split="train"):
            out.append({"dataset": "logiqa", "state": "Context: " + r["context"], "question": _clean(r["query"]),
                        "options": [_clean(o) for o in r["options"]], "gold": int(r["correct_option"])})
        return out
    yield "logiqa", logiqa

    def quail():
        return [{"dataset": "quail", "state": "Passage: " + r["context"], "question": _clean(r["question"]),
                 "options": [_clean(o) for o in r["answers"]], "gold": int(r["correct_answer_id"])}
                for r in L("textmachinelab/quail", split="train")]
    yield "quail", quail

    def medmcqa():
        return [{"dataset": "medmcqa", "state": "{}", "question": _clean(r["question"]),
                 "options": [_clean(r[k]) for k in ("opa", "opb", "opc", "opd")], "gold": int(r["cop"])}
                for r in L("openlifescienceai/medmcqa", split="train") if r["choice_type"] == "single" and 0 <= int(r["cop"]) <= 3]
    yield "medmcqa", medmcqa

    def wic():
        return _cls("wic", L("aps/super_glue", "wic", split="train"),
                    lambda r: f"Word: {r['word']}\nSentence 1: {_clean(r['sentence1'])}\nSentence 2: {_clean(r['sentence2'])}",
                    "label", ["no: different senses", "yes: the same sense"], "Is the word used in the same sense in both sentences?")
    yield "wic", wic

    def scitail():
        m = {"entails": 0, "neutral": 1}
        return [{"dataset": "scitail", "state": "{}", "question": "Does the premise support the hypothesis?\n"
                 f"Premise: {_clean(r['premise'])}\nHypothesis: {_clean(r['hypothesis'])}",
                 "options": ["yes: the premise supports it", "no: the premise does not support it"], "gold": m[r["label"]]}
                for r in L("allenai/scitail", "tsv_format", split="train") if r["label"] in m]
    yield "scitail", scitail


def pool(a):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    eg = eval_grams()
    print("eval 13-grams", len(eg), flush=True)
    rng = random.Random(0)
    out, stat = [], {}
    for name, fn in loaders():
        try:
            rows = fn()
        except Exception as e:  # dataset not loadable from the Hub in this environment: skipped and reported
            stat[name] = f"FAILED {type(e).__name__}: {str(e)[:80]}"
            print(name, stat[name], flush=True)
            continue
        rng.shuffle(rows)
        keep, golds = [], collections.Counter()
        for x in rows:
            if len(keep) >= a.cap:
                break
            if not all(x["options"]) or not x["question"]:
                continue
            if len(hf.encode(tok, x)) > MAXTOK or (grams(item_text(x)) & eg):
                continue
            x["id"] = f"{name}-{len(keep)}"
            keep.append(x)
            golds[x["gold"]] += 1
        stat[name] = f"{len(keep)} of {len(rows)}; gold positions {dict(sorted(golds.items()))}"
        print(name, stat[name], flush=True)
        out += keep
        write_jsonl(OUT / "pool_varied.jsonl", out)
    print("POOL DONE", len(out), "items from", sum(not s.startswith("FAILED") for s in stat.values()), "tasks", flush=True)


def mix(a):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    rng = random.Random(0)
    T = read_jsonl(OUT / "train_T.jsonl")
    pl = read_jsonl(OUT / "pool_varied.jsonl")
    by = collections.defaultdict(list)
    for x in pl:
        by[x["dataset"]].append(x)
    order = []  # round-robin over tasks, so every prefix is balanced across tasks
    while any(by.values()):
        for d in sorted(by):
            if by[d]:
                order.append(by[d].pop())
    for n, k in (("V16", 8000), ("V32", 24000), ("V64", 56000)):
        if len(order) < k:
            print(f"{n}: pool too small ({len(order)} < {k}), skipped", flush=True)
            continue
        z = T + order[:k]
        rng.shuffle(z)
        write_jsonl(OUT / f"train_{n}.jsonl", z)
        print(n, len(z), "tasks", len({x["dataset"] for x in z}), flush=True)
    # size-only control: 8k more items from the same filler sources as arm C, not already in T or C
    used = {x["id"] for x in T} | {x["id"] for x in read_jsonl(OUT / "train_C.jsonl")}
    eg = eval_grams()
    more = []
    for f in ("mix_train.jsonl", "mix2_train.jsonl"):
        for x in read_jsonl(f"{ARCH}/{f}"):
            if x["dataset"] in FILL and "contract_nli" not in json.dumps(x.get("slice", "")) + x["id"] and x["id"] not in used:
                if isinstance(x["gold"], int) and 2 <= len(x["options"]) <= 26:
                    x = {k: x[k] for k in ("id", "dataset", "state", "question", "options", "gold")}
                    if not (grams(item_text(x)) & eg) and len(hf.encode(tok, x)) <= MAXTOK:
                        more.append(x)
    rng.shuffle(more)
    print("same-source items left:", len(more), flush=True)
    if len(more) >= 6000:  # 7,075 left on 2026-11-16: S15 = train_T + 7,000 (the V mixes are built above; unchanged)
        k = min(8000, len(more) // 1000 * 1000)
        z = T + more[:k]
        rng.shuffle(z)
        write_jsonl(OUT / f"train_S{(8000 + k) // 1000}.jsonl", z)
        print(f"S{(8000 + k) // 1000}", len(z), flush=True)
    print("MIX DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "mix"])
    ap.add_argument("--cap", type=int)
    a = args_for(ap, "bigdata")
    {"pool": pool, "mix": mix}[a.cmd](a)
