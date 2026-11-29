"""Gap map: one pass vs thinking, per benchmark, per model (probe 1 of the 2026-11-06 plan).

Question: how large and how widespread is the thinking gap of strong 4B models outside JevBench?

Items (evaluation only, never trained on):
  - JevBench: all 231 items (identity option order).
  - Decision Index 0.3 public suite (hash-verified): per benchmark up to --per questions, one question per sampled row,
    fixed seed, only questions with a single gold key. Questions with more than 26 options keep the gold plus 25 random
    other options (original order) in BOTH modes; flagged `reduced`. This is an internal diagnostic, not a board run
    (the kit forbids dropping options for board numbers).
Modes (same prompt, src/s1/prompt.py):
  - onepass : letter distribution at the first answer position (thinking disabled by the chat template).
  - think   : thinking enabled, sample a thought (temp 0.6, top-p 0.95, top-k 20, <= --budget tokens; forced close if
              capped), then the letter distribution at the first position after `</think>\\n\\n`.

python -m pipeline.cli gapmap items
python -m pipeline.cli gapmap run --model Qwen/Qwen3.5-4B --tag qwen4b --mode onepass
python -m pipeline.cli gapmap report
"""
import argparse

from pipeline.cli import args_for
import collections
import json
import random
import sys
import time

import numpy as np

from pipeline.common import DI_KIT, DI_SUITE, GPU_UTIL, JEVBENCH, RUNS, read_jsonl, write_jsonl

OUT = RUNS / "gapmap"
KMAX = 26


def _text(x):
    if x is None:
        return ""
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def _state(s):
    if s is None:
        return ""
    return s if isinstance(s, str) else json.dumps(s, ensure_ascii=False, indent=1)


def di_question(row, qk, rng):
    """One Decision Index question -> item, or (None, reason)."""
    q, exp = row["questions"][qk], (row.get("expected") or {}).get(qk)
    if exp is None or isinstance(exp, (list, dict)):
        return None, "no single gold"
    if q["type"] == "noul":
        c = q.get("criteria") or {}
        opts = [f"yes: {_text(c.get('true', 'yes'))}", f"no: {_text(c.get('false', 'no'))}"]
        e = str(exp).lower()
        if e in ("true", "yes", "1"):
            gold = 0
        elif e in ("false", "no", "0"):
            gold = 1
        else:
            return None, f"noul gold {exp!r}"
        keys = ["true", "false"]
    elif q["type"] == "choice":
        keys = list(q["criteria"])
        if str(exp) not in keys:
            return None, "gold not an option"
        reduced = len(keys) > KMAX
        if reduced:
            others = [k for k in keys if k != str(exp)]
            keep = set(rng.sample(others, KMAX - 1)) | {str(exp)}
            keys = [k for k in keys if k in keep]
        opts = [f"{k}: {_text(q['criteria'][k])}" for k in keys]
        gold = keys.index(str(exp))
    else:
        return None, f"type {q['type']}"
    e = row["_evaluation"]
    return {"id": f"{e['run_id']}#{qk}", "bench": e["dataset"], "state": _state(row["state"]),
            "question": _text(q.get("instructions", "")), "options": opts, "gold": gold,
            "reduced": q["type"] == "choice" and len(row["questions"][qk]["criteria"]) > KMAX}, None


def items(a):
    sys.path.insert(0, str(DI_KIT))
    from decision_index.runner import iter_rows
    from decision_index.suite.io import Suite
    suite = Suite(DI_SUITE, "0.3")
    suite.verify(strict=True)
    rows = collections.defaultdict(list)
    for r in iter_rows(suite.row_paths, suite.in_edition):
        rows[r["_evaluation"]["dataset"]].append(r)
    rng = random.Random(a.seed)
    out, why = [], collections.Counter()
    for b in sorted(rows):
        rs = sorted(rows[b], key=lambda r: r["_evaluation"]["run_id"])
        rng.shuffle(rs)
        got = []
        for r in rs:
            if len(got) >= a.per:
                break
            qks = sorted(r["questions"]); rng.shuffle(qks)
            for qk in qks:
                it, reason = di_question(r, qk, rng)
                if it:
                    got.append(it); break
                why[(b, reason)] += 1
        out += got
        print(f"{b[:40]:40s} {len(got):4d}", flush=True)
    for x in read_jsonl(JEVBENCH):
        out.append({"id": x["id"], "bench": "JevBench-" + x["slice"].split("/")[0], "state": x["state"],
                    "question": x["question"], "options": x["options"], "gold": x["gold"], "reduced": False})
    write_jsonl(OUT / "items.jsonl", out)
    print("ITEMS", len(out), "skipped", dict(collections.Counter(r for (_, r) in why.elements())), flush=True)
    skipped_benches = sorted({b for b in rows} - {x["bench"] for x in out})
    print("BENCHMARKS WITHOUT ITEMS", skipped_benches, flush=True)


def run(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from pipeline.models.prompt import letter_ids, prefix
    its = read_jsonl(OUT / "items.jsonl")
    if a.limit:
        its = its[:a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    think = a.mode == "think"
    maxlen = a.max_prompt + (a.budget + 16 if think else 8)
    llm = LLM(a.model, dtype="bfloat16", gpu_memory_utilization=GPU_UTIL, max_num_seqs=a.seqs, max_model_len=maxlen,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}, max_logprobs=26,
              logprobs_mode="processed_logprobs", seed=0)
    pre, skip = [], []
    for x in its:
        ids = tok.encode(prefix(tok, x, think), add_special_tokens=False)
        (skip if len(ids) > a.max_prompt else pre).append((x, ids))
    print("run", a.tag, a.mode, "items", len(pre), "skipped (too long)", len(skip), flush=True)
    t0 = time.time()
    thoughts = [None] * len(pre)
    if think:
        end = tok.convert_tokens_to_ids("</think>")
        sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.budget, seed=0, stop_token_ids=[end])
        outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids in pre], sp)
        close = tok.encode("\n</think>\n\n", add_special_tokens=False)
        after = tok.encode("\n\n", add_special_tokens=False)
        for i, o in enumerate(outs):
            t = list(o.outputs[0].token_ids)
            capped = o.outputs[0].finish_reason != "stop"
            t = t + close if capped else (t + after if t and t[-1] == end else t + close)
            thoughts[i] = (t, len(o.outputs[0].token_ids), capped)
        print(f"thoughts done {time.time() - t0:.0f}s", flush=True)
    reqs, sps = [], []
    for (x, ids), th in zip(pre, thoughts):
        k = len(x["options"])
        reqs.append(TokensPrompt(prompt_token_ids=ids + (th[0] if th else [])))
        sps.append(SamplingParams(temperature=0.0, max_tokens=1, logprobs=k, allowed_token_ids=letter_ids(tok, k)))
    outs = llm.generate(reqs, sps)
    rows = []
    for (x, _), th, o in zip(pre, thoughts, outs):
        lids = letter_ids(tok, len(x["options"]))
        lp = o.outputs[0].logprobs[0]
        raw = np.array([lp[t].logprob if t in lp else -np.inf for t in lids])
        p = np.exp(raw - raw.max()); p /= p.sum()
        rows.append({"id": x["id"], "bench": x["bench"], "k": len(lids), "gold": x["gold"], "probs": p.round(5).tolist(),
                     "ok": int(np.argmax(p)) == x["gold"], "think_tokens": th[1] if th else 0, "capped": th[2] if th else False})
    rows += [{"id": x["id"], "bench": x["bench"], "k": len(x["options"]), "gold": x["gold"], "skipped": "prompt too long"}
             for x, _ in skip]
    write_jsonl(OUT / f"{a.tag}_{a.mode}.jsonl", rows)
    ok = [r["ok"] for r in rows if "ok" in r]
    print(f"GAPMAP_RUN {a.tag} {a.mode} acc {100 * np.mean(ok):.2f} n {len(ok)} secs {time.time() - t0:.0f}", flush=True)


def report(a):
    runs = {}
    for p in sorted(OUT.glob("*_onepass.jsonl")) + sorted(OUT.glob("*_think.jsonl")):
        tag, mode = p.stem.rsplit("_", 1)
        runs[(tag, mode)] = {r["id"]: r for r in read_jsonl(p) if "ok" in r}
    tags = sorted({t for t, _ in runs})
    its = read_jsonl(OUT / "items.jsonl")
    benches = sorted({x["bench"] for x in its}, key=lambda b: (not b.startswith("JevBench"), b))
    chance = collections.defaultdict(list)
    for x in its:
        chance[x["bench"]].append(1 / len(x["options"]))
    rep = {}
    hdr = f"{'benchmark':34s} {'n':>4s} {'chance':>6s} " + " ".join(f"{t + ' 1p':>11s} {t + ' th':>11s} {'gap':>5s}" for t in tags)
    print(hdr)
    for b in benches:
        ids = [x["id"] for x in its if x["bench"] == b]
        line, rep[b] = f"{b[:34]:34s} {len(ids):4d} {100 * np.mean(chance[b]):6.1f} ", {}
        for t in tags:
            accs = {}
            for m in ("onepass", "think"):
                R = runs.get((t, m), {})
                common = [i for i in ids if i in R]
                accs[m] = 100 * np.mean([R[i]["ok"] for i in common]) if common else float("nan")
            gap = accs["think"] - accs["onepass"]
            rep[b][t] = {**accs, "gap": gap}
            line += f"{accs['onepass']:11.1f} {accs['think']:11.1f} {gap:5.1f} "
        print(line)
    for t in tags:
        R = runs.get((t, "think"), {})
        if R:
            tt = [r["think_tokens"] for r in R.values()]
            print(f"{t}: think tokens mean {np.mean(tt):.0f} p50 {np.median(tt):.0f} capped {100 * np.mean([r['capped'] for r in R.values()]):.1f}%")
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "run", "report"])
    ap.add_argument("--per", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--mode", choices=["onepass", "think"])
    ap.add_argument("--budget", type=int)
    ap.add_argument("--max-prompt", type=int)
    ap.add_argument("--seqs", type=int)
    ap.add_argument("--limit", type=int)
    a = args_for(ap, "gapmap")
    {"items": items, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
