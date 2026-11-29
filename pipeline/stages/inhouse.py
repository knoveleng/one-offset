"""In-house taxpayer-enquiry routing set (data/in-house; EVALUATION ONLY, never trained on, no split used for fitting).

797 enquiries (split: 638 train / 159 test; we only evaluate), labels: topic (55), complexity (3), tax type (2).
Topic determines complexity (797/797) and the default tax type (788/797), so topic routing is the core task.

Tasks (same prompt and label readout as every s1 evaluation, src/s1/prompt.py; options labelled A-Z, a-z, 0-9):
  topic      : 55 topic names.
  taxtype    : IIT / CLR, each described by the topics that default to it (from decision_labels.json).
  complexity : simple / mid / high, each described by its topics.
Also reported: complexity and tax type read off the predicted topic ("via topic").
Modes: onepass (all 797) and think (test split; <= --budget thought tokens, then the label distribution).
Latency (--latency N): N single requests in sequence (batch 1), topic task, one pass; vLLM, model load excluded.

python -m pipeline.cli inhouse run --model Qwen/Qwen3.5-4B --tag qwen4b --mode onepass --latency 100
python -m pipeline.cli inhouse report
"""
import argparse

from pipeline.cli import args_for
import collections
import json
import time

import numpy as np

from pipeline.common import GPU_UTIL, ROOT, RUNS, read_jsonl, write_jsonl

D = ROOT / "data" / "in-house"
OUT = RUNS / "inhouse"
STATE = "Taxpayer enquiry received by the tax authority's contact centre:\n{text}"
Q = {"topic": "Which enquiry topic does this enquiry belong to?",
     "taxtype": "Which tax-type team should handle this enquiry?",
     "complexity": "What is the complexity level of this enquiry?"}


def label_space():
    L = json.load(open(D / "decision_labels.json"))
    topics = L["topics"]
    by = lambda key, val: "; ".join(t["topic"] for t in topics if t[key] == val)
    return {"topic": ([t["topic_id"] for t in topics], [t["topic"] for t in topics]),
            "taxtype": (L["tax_type"], [f"{v}: the team for topics such as {by('tax_type_default', v)}" for v in L["tax_type"]]),
            "complexity": (L["complexity"], [f"{v}: topics such as {by('complexity', v)}" for v in L["complexity"]])}, \
        {t["topic_id"]: t for t in topics}


def items(rows, tasks):
    sp, _ = label_space()
    gold_key = {"topic": "topic_id", "taxtype": "tax_type", "complexity": "complexity"}
    out = []
    for r in rows:
        for t in tasks:
            keys, opts = sp[t]
            out.append({"id": f"{r['id']}#{t}", "row": r["id"], "task": t, "split": r["split"],
                        "state": STATE.format(text=r["text"]), "question": Q[t], "options": opts, "keys": keys,
                        "gold": keys.index(r[gold_key[t]])})
    return out


def run(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from pipeline.models.prompt import letter_ids, prefix
    rows = read_jsonl(D / "decision.jsonl")
    if a.mode == "think" or a.split == "test":
        rows = [r for r in rows if r["split"] == "test"]
    its = items(rows, a.tasks)
    tok = AutoTokenizer.from_pretrained(a.model)
    think = a.mode == "think"
    llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=GPU_UTIL, max_num_seqs=a.seqs,
              max_model_len=8192 + (a.budget if think else 0), enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, max_logprobs=62, logprobs_mode="processed_logprobs", seed=0,
              quantization=a.quant or None)
    pre = [tok.encode(prefix(tok, x, think), add_special_tokens=False) for x in its]
    print("run", a.tag, a.mode, "items", len(its), "max prompt", max(map(len, pre)), flush=True)
    t0 = time.time()
    thoughts = [None] * len(its)
    if think:
        end = tok.convert_tokens_to_ids("</think>")
        sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.budget, seed=0, stop_token_ids=[end])
        outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in pre], sp)
        close, after = tok.encode("\n</think>\n\n", add_special_tokens=False), tok.encode("\n\n", add_special_tokens=False)
        for i, o in enumerate(outs):
            t = list(o.outputs[0].token_ids); capped = o.outputs[0].finish_reason != "stop"
            thoughts[i] = (t + (after if (not capped and t and t[-1] == end) else close), len(t), capped)
    reqs = [TokensPrompt(prompt_token_ids=p + (th[0] if th else [])) for p, th in zip(pre, thoughts)]
    sps = [SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(x["options"]), allowed_token_ids=letter_ids(tok, len(x["options"])))
           for x in its]
    outs = llm.generate(reqs, sps)
    res = []
    for x, th, o in zip(its, thoughts, outs):
        lids = letter_ids(tok, len(x["options"]))
        lp = o.outputs[0].logprobs[0]
        raw = np.array([lp[t].logprob if t in lp else -np.inf for t in lids])
        p = np.exp(raw - raw.max()); p /= p.sum()
        res.append({"id": x["id"], "row": x["row"], "task": x["task"], "split": x["split"], "gold": x["gold"],
                    "pred": int(np.argmax(p)), "pmax": float(p.max()), "think_tokens": th[1] if th else 0,
                    "capped": th[2] if th else False})
    secs = time.time() - t0
    lat = None
    if a.latency and not think:  # batch-1 latency, topic task
        top = [(x, p) for x, p in zip(its, pre) if x["task"] == "topic"][:a.latency]
        ms = []
        for x, p in top[:5]:  # warm-up
            llm.generate([TokensPrompt(prompt_token_ids=p)], SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(x["options"]),
                                                                            allowed_token_ids=letter_ids(tok, len(x["options"]))), use_tqdm=False)
        for x, p in top:
            t1 = time.perf_counter()
            llm.generate([TokensPrompt(prompt_token_ids=p)], SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(x["options"]),
                                                                            allowed_token_ids=letter_ids(tok, len(x["options"]))), use_tqdm=False)
            ms.append(1000 * (time.perf_counter() - t1))
        lat = {"n": len(ms), "p50_ms": float(np.median(ms)), "mean_ms": float(np.mean(ms)), "p90_ms": float(np.quantile(ms, 0.9))}
    write_jsonl(OUT / f"{a.tag}_{a.mode}.jsonl", res)
    json.dump({"model": a.model, "quant": a.quant or None, "mode": a.mode, "items": len(res), "secs": secs, "latency": lat},
              open(OUT / f"{a.tag}_{a.mode}.meta.json", "w"), indent=1)
    acc = {t: 100 * np.mean([r["pred"] == r["gold"] for r in res if r["task"] == t]) for t in a.tasks}
    print("INHOUSE_RUN", a.tag, a.mode, {k: round(v, 1) for k, v in acc.items()}, "latency", lat, flush=True)


def macro_f1(gold, pred, k):
    f = []
    for c in range(k):
        tp = sum(g == c and p == c for g, p in zip(gold, pred)); fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return 100 * float(np.mean(f))


def report(a):
    sp, T = label_space()
    rows = {r["id"]: r for r in read_jsonl(D / "decision.jsonl")}
    lines, rep = [], {}
    for p in sorted(OUT.glob("*.jsonl")):
        tag = p.stem; res = read_jsonl(p); meta = json.load(open(p.with_suffix(".meta.json")))
        for split in ("test", "all"):
            R = [r for r in res if split == "all" or r["split"] == "test"]
            if not R or (split == "all" and len({r["split"] for r in R}) == 1):
                continue
            m = {}
            for t in ("topic", "taxtype", "complexity"):
                rr = [r for r in R if r["task"] == t]
                if rr:
                    m[t] = (100 * np.mean([r["pred"] == r["gold"] for r in rr]), macro_f1([r["gold"] for r in rr], [r["pred"] for r in rr], len(sp[t][0])))
            top = {r["row"]: sp["topic"][0][r["pred"]] for r in R if r["task"] == "topic"}
            if top:
                for t, key, lk in (("complexity", "complexity", "complexity"), ("taxtype", "tax_type", "tax_type_default")):
                    keys = sp[t][0]
                    g = [keys.index(rows[i][key]) for i in top]; pr = [keys.index(T[top[i]][lk]) for i in top]
                    m[t + "*"] = (100 * np.mean([x == y for x, y in zip(g, pr)]), macro_f1(g, pr, len(keys)))
            lat = meta.get("latency") or {}
            rep[(tag, split)] = m
            tt = [r["think_tokens"] for r in R]
            lines.append(f"| {tag} | {split} ({len({r['row'] for r in R})}) | " + " | ".join(
                f"{m[k][0]:.1f} / {m[k][1]:.1f}" if k in m else "-" for k in ("topic", "complexity", "complexity*", "taxtype", "taxtype*"))
                + f" | {lat.get('p50_ms', float('nan')):.0f} / {lat.get('mean_ms', float('nan')):.0f} | {np.mean(tt):.0f} |")
    hdr = ("| run | split (n) | topic acc / F1 | complexity | complexity via topic | tax type | tax type via topic | "
           "latency p50 / mean ms | think tokens |\n|---|---|---|---|---|---|---|---|---|")
    txt = hdr + "\n" + "\n".join(lines)
    print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / "report.md").write_text(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--mode", choices=["onepass", "think"])
    ap.add_argument("--split", choices=["all", "test"])
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--seqs", type=int)
    ap.add_argument("--latency", type=int)
    ap.add_argument("--quant", help="e.g. fp8 (9B on the 20 GB card)")
    a = args_for(ap, "inhouse")
    {"run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
