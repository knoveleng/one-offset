"""Controlled decision LoRA (2026-11-10): does the part of a decision LoRA that fits the TRAINED tasks live in the tail of
its spectrum, while the part that transfers lives in the top directions? (Follow-up to the H2O spectral audit, docs/02.)

Two arms, rank-64 LoRA on Qwen3.5-4B on every linear matrix H2O changes (attn q/k/v/o, linear-attn in_proj_*/out_proj,
MLP), same recipe, same item count:
  T : shared filler F + 3,000 TARGET items (1,000 each from the public TRAIN splits of WinoGrande, HellaSwag, ANLI;
      the Decision Index rows of these benchmarks are validation / test rows; 13-gram decontaminated anyway)
  C : shared filler F + 3,000 more filler items (no target task)
Filler = v0 public-dataset items (archive data/mix*, built from public train splits): aegis, boolq, hotpot_qa, squad_v2,
helpsteer3, legalbench (no contract_nli tasks), maud, musique, quality, sharc, tatqa. Excluded: synth_* (templated),
ultrafeedback/toolace (excluded by the user), contract_nli (100% DI overlap), arc/gsm8k/clinc/commonsense_qa (they map
to gap-map benchmarks). Every item is 13-gram checked against the gap map (DI), JevBench and the in-house set.
Loss: cross-entropy of the gold label under the softmax over the label-token logits at the last prompt position (the
same readout as every evaluation here). Evaluation: s1.lora --other ctrlT|ctrlC --audit-ranks (top-r truncation).

python -m pipeline.cli train data ; python -m pipeline.cli train train --arm T ; python -m pipeline.cli train train --arm C
"""
import argparse

from pipeline.cli import args_for
import json
import random
import re
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from pipeline.models import backbone as bb, hf
from pipeline import config
from pipeline.common import ARCHIVE_DATA, HUB, JEVBENCH, ROOT, RUNS, read_jsonl, write_jsonl

Q = bb.BASE  # S1_BB backbone; training data (train_T/C/R/D6) is shared from runs/ctrl, outputs go to runs/ctrl{TAG}
DATA = RUNS / "ctrl"
OUT = RUNS / f"ctrl{bb.TAG}"
ARCH = ARCHIVE_DATA
FILL = config.active()["data"]["filler_sources"]
TARGET_PATTERNS = bb.TARGETS
MAXTOK = config.active()["data"]["max_item_tokens"]


def grams(t, n=13):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def item_text(x):
    return " ".join([str(x.get("state", "")), x["question"]] + [str(o) for o in x["options"]])


def eval_grams():
    from pipeline.stages.inhouse import items as ih_items
    g = set()
    evs = read_jsonl(RUNS / "gapmap" / "items.jsonl") + read_jsonl(JEVBENCH)
    evs += ih_items(read_jsonl(ROOT / "data" / "in-house" / "decision.jsonl"), ["topic", "taxtype"])
    for x in evs:
        g |= grams(item_text(x) if "question" in x else json.dumps(x, ensure_ascii=False))
    return g


def target_items(rng, n=1000):
    from datasets import load_dataset
    out = []
    wg = list(load_dataset("allenai/winogrande", "winogrande_xl", split="train"))
    for r in rng.sample(wg, n):
        out.append({"id": f"wg-{len(out)}", "dataset": "winogrande", "state": "{}",
                    "question": "Which option correctly fills the blank?\n" + r["sentence"],
                    "options": [f"A: {r['option1']}", f"B: {r['option2']}"], "gold": int(r["answer"]) - 1})
    hs = [r for r in load_dataset("Rowan/hellaswag", split="train") if r["label"] != ""]
    for r in rng.sample(hs, n):
        ends = [re.sub(r"\s+", " ", e).strip() for e in r["endings"]]
        out.append({"id": f"hs-{len(out)}", "dataset": "hellaswag", "state": "{}",
                    "question": "Which continuation is most plausible?\n" + r["ctx"].strip(),
                    "options": [f"{'ABCD'[i]}: {e}" for i, e in enumerate(ends)], "gold": int(r["label"])})
    an = []
    for s in ("train_r1", "train_r2", "train_r3"):
        an += list(load_dataset("facebook/anli", split=s))
    for r in rng.sample(an, n):
        out.append({"id": f"anli-{len(out)}", "dataset": "anli", "state": "{}",
                    "question": "Classify the relationship between the premise and hypothesis.\n"
                                f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}",
                    "options": ["A: entailment", "B: neutral", "C: contradiction"], "gold": int(r["label"])})
    return out


def data(a):
    tok = AutoTokenizer.from_pretrained(Q)
    rng = random.Random(0)
    eg = eval_grams()
    print("eval 13-grams", len(eg), flush=True)

    def ok(x):
        return (not (grams(item_text(x)) & eg)) and len(hf.encode(tok, x)) <= MAXTOK

    fill = []
    for f in ("mix_train.jsonl", "mix2_train.jsonl"):
        for x in read_jsonl(f"{ARCH}/{f}"):
            if x["dataset"] in FILL and "contract_nli" not in json.dumps(x.get("slice", "")) + x["id"]:
                if isinstance(x["gold"], int) and 2 <= len(x["options"]) <= 26:
                    fill.append({k: x[k] for k in ("id", "dataset", "state", "question", "options", "gold")})
    rng.shuffle(fill)
    tgt = target_items(rng, a.n_target // 3 + 60)
    nf0, nt0 = len(fill), len(tgt)
    fill = [x for x in fill if ok(x)]
    tgt = [x for x in tgt if ok(x)]
    print(f"filler {nf0} -> {len(fill)} clean+short; target {nt0} -> {len(tgt)}", flush=True)
    by = {}
    for x in tgt:
        by.setdefault(x["dataset"], []).append(x)
    tgt = [x for d in sorted(by) for x in by[d][:a.n_target // 3]]
    need = a.n_shared + len(tgt)
    assert len(fill) >= need, (len(fill), need)
    shared, extra = fill[:a.n_shared], fill[a.n_shared:need]
    T, C = shared + tgt, shared + extra
    rng.shuffle(T)
    rng.shuffle(C)
    write_jsonl(OUT / "train_T.jsonl", T)
    write_jsonl(OUT / "train_C.jsonl", C)
    for name, z in (("T", T), ("C", C)):
        cnt = {}
        for x in z:
            cnt[x["dataset"]] = cnt.get(x["dataset"], 0) + 1
        print(name, len(z), dict(sorted(cnt.items())), flush=True)


def train(a):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(Q)
    src = OUT / f"train_{a.arm}.jsonl"  # backbone-specific (self-labels) if present, else the shared data
    items = read_jsonl(src if src.exists() else DATA / f"train_{a.arm}.jsonl")
    print("train items", len(items), "from", src if src.exists() else DATA, flush=True)
    lm = hf.load(Q)
    if a.init_merge:  # start from a merged model (s1.merge spec) instead of the base; the LoRA is trained on top
        from pipeline.stages.merge import apply_merge, load_deltas, parse_spec
        P_ = dict(lm.named_parameters())
        W0_ = {n: p.detach().cpu().clone() for n, p in P_.items()}
        sp = parse_spec(a.init_merge)
        apply_merge(P_, W0_, load_deltas(sorted({it[0] for it in sp}), P_, W0_), sp)
        del W0_
        print("initialised from merge", a.init_merge, flush=True)
    offs = {}
    if a.offset:
        # offset-only arm (2026-11-14): one trainable output bias per adapted matrix, no weight update (docs/04 7b:
        # a fixed offset recovers most of a rank-1 adapter's gain; can it be trained directly?)
        import re as _re
        for n, mod in lm.named_modules():
            if _re.fullmatch(TARGET_PATTERNS, n) and isinstance(mod, torch.nn.Linear):
                b = torch.nn.Parameter(torch.zeros(mod.out_features, device=hf.DEV))
                offs["layers." + n.split("layers.", 1)[-1] + ".weight"] = b
                mod.register_forward_hook(lambda m, i, o, b=b: o + b.to(o.dtype))
        print(f"offset-only: {len(offs)} bias vectors, {sum(b.numel() for b in offs.values())} parameters", flush=True)
        base = lm
    else:
        cfg = LoraConfig(r=a.r, lora_alpha=a.r, lora_dropout=0.0, target_modules=TARGET_PATTERNS, bias="none")
        lm = get_peft_model(lm, cfg)
        lm.print_trainable_parameters()
        base = lm.base_model.model
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lm.train()
    ps = list(offs.values()) if a.offset else [p for p in lm.parameters() if p.requires_grad]
    if a.teacher_hard:
        for x in items:
            x["gold"] = x["teacher_gold"]
    enc = [(hf.encode(tok, x), hf.lids_for(tok, x), x["gold"]) for x in items]
    soft = [torch.tensor(x["soft"], device=hf.DEV) for x in items] if a.soft else None
    rng = np.random.default_rng(a.seed)

    def batches():
        order = rng.permutation(len(enc))
        # length-bucketed: sort chunks of 256 by length, then cut by token budget (padded length x rows)
        out = []
        for s in range(0, len(order), 256):
            ch = sorted(order[s:s + 256], key=lambda i: len(enc[i][0]))
            cur = []
            for i in ch:
                if cur and max(len(enc[j][0]) for j in cur + [i]) * (len(cur) + 1) > a.budget:
                    out.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                out.append(cur)
        rng.shuffle(out)
        return out

    nb = len(batches())
    total = nb * a.epochs
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm))))
    W = hf.head(base)
    step, t0, run_loss, run_acc = 0, time.time(), [], []
    for ep in range(a.epochs):
        for idx in batches():
            L = max(len(enc[i][0]) for i in idx)
            x = torch.full((len(idx), L), tok.pad_token_id or 0, device=hf.DEV)
            for b, i in enumerate(idx):
                x[b, :len(enc[i][0])] = torch.tensor(enc[i][0], device=hf.DEV)  # right padding: causal, last real pos clean
            h = lm(input_ids=x, use_cache=False).last_hidden_state
            loss = 0.0
            for b, i in enumerate(idx):
                ids, lids, g = enc[i]
                lg = h[b, len(ids) - 1].float() @ W[lids].float().T
                lp = torch.log_softmax(lg, -1)
                loss = loss - (lp[g] if soft is None else (soft[i] * lp).sum())
                run_acc.append(int(lp.argmax().item() == g))
            loss = loss / len(idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            run_loss.append(loss.item())
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{total} loss {np.mean(run_loss[-50:]):.3f} acc {np.mean(run_acc[-400:]):.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB "
                      f"t {time.time() - t0:.0f}s", flush=True)
    if a.offset:
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().float().cpu() for k, v in offs.items()}, OUT / f"offset_{a.arm}{a.tag}.pt")
        print(f"saved {len(offs)} offsets; TRAIN DONE {time.time() - t0:.0f}s", flush=True)
        return
    # export the update per matrix as factors: dW = (alpha/r) * B @ A, keyed by the language-model parameter name
    fac = {}
    for n, mod in lm.named_modules():
        if hasattr(mod, "lora_A") and "default" in mod.lora_A:
            key = n.split("model.layers.", 1)[1] if "model.layers." in n else n
            key = "layers." + key.split("layers.", 1)[-1] + ".weight"
            s = mod.scaling["default"]
            fac[key] = (mod.lora_B["default"].weight.detach().float().cpu() * s,
                        mod.lora_A["default"].weight.detach().float().cpu())
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(fac, OUT / f"lora_{a.arm}{a.tag}.pt")
    print(f"saved {len(fac)} factor pairs; e.g. {next(iter(fac))}; TRAIN DONE {time.time() - t0:.0f}s", flush=True)


def selflabel(a):
    """Arm S (format/confidence control): arm C's items labelled with Qwen3.5-4B's OWN one-pass argmax (no new
    information about the answers; only adaptation to answering in this format with the model's current beliefs)."""
    tok = AutoTokenizer.from_pretrained(Q)
    items = read_jsonl(DATA / "train_C.jsonl")
    lm = hf.load(Q)
    agree, t0 = 0, time.time()
    for k, x in enumerate(items):
        lp, _ = hf.run(lm, hf.encode(tok, x), hf.lids_for(tok, x))
        x["true_gold"], x["gold"] = x["gold"], int(lp[0].argmax())
        agree += x["gold"] == x["true_gold"]
        if k % 1000 == 0:
            print(f"selflabel {k} {time.time() - t0:.0f}s", flush=True)
    write_jsonl(OUT / "train_S.jsonl", items)  # backbone-specific: the base's own beliefs
    print(f"SELFLABEL done: Qwen agrees with gold on {agree / len(items):.3f}", flush=True)


def teachlabel(a):
    """Distillation arm (2026-11-17, docs/06 R17): the items of --src labelled with a released decision model's label
    distribution under our prompt and readout (teacher = base + its full update; default H2O-Lightning-4B,
    Apache-2.0). Writes train_<dst>.jsonl with "soft" (teacher probabilities) and "teacher_gold" (teacher argmax);
    "gold" stays the dataset label. Trained with --soft (cross-entropy to the teacher distribution) or
    --teacher-hard (teacher argmax as the label)."""
    from pipeline.stages import lora as _lora
    _lora.WHICH[0] = a.teacher
    tok = AutoTokenizer.from_pretrained(Q)
    items = read_jsonl(DATA / f"train_{a.src}.jsonl")
    lm = hf.load(Q)
    with torch.no_grad():
        n = 0
        for name, p in lm.named_parameters():
            if p.dim() != 2 or "embed" in name:
                continue
            d = _lora.delta(name, p)
            if d.abs().max() > 0:
                p.add_(d.to(p.dtype)); n += 1
    print(f"teacher {a.teacher}: {n} matrices updated", flush=True)
    agree, t0 = 0, time.time()
    for k, x in enumerate(items):
        lp, _ = hf.run(lm, hf.encode(tok, x), hf.lids_for(tok, x))
        pr = lp[0].exp().cpu().numpy()
        x["soft"], x["teacher_gold"] = [round(float(v), 5) for v in pr], int(pr.argmax())
        agree += x["teacher_gold"] == x["gold"]
        if k % 2000 == 0:
            print(f"teachlabel {k} {time.time() - t0:.0f}s agree {agree / (k + 1):.3f}", flush=True)
    write_jsonl(DATA / f"train_{a.dst}.jsonl", items)
    print(f"TEACHLABEL done: teacher agrees with the dataset label on {agree / len(items):.3f}", flush=True)


IN = config.active()["study"]["groups"]["trained"]


def _acc(rows):
    """{cfg: {id: (bench, correct)}}"""
    out = {}
    for r in rows:
        out.setdefault(r["cfg"], {})[r["id"]] = (r["bench"], int(np.argmax(r["lp"]) == r["gold"]))
    return out


def _macro_diff(a, b, ids_by_bench, rng, nboot=2000):
    """Macro (mean over benchmarks) of acc(a) - acc(b), paired bootstrap within each benchmark."""
    pt = np.mean([np.mean([a[i] - b[i] for i in ids]) for ids in ids_by_bench.values()])
    bs = []
    for _ in range(nboot):
        bs.append(np.mean([np.mean([a[i] - b[i] for i in rng.choice(ids, len(ids))]) for ids in ids_by_bench.values()]))
    return 100 * pt, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def report(a):
    P = RUNS / f"pilots{bb.TAG}"
    base = _acc(read_jsonl(P / "A_lora_audit.jsonl"))  # scale0 = base, rank1/4/16, scale1 = third-party model
    acc = {"Q": base["scale0.0"], "H2O": base["scale1.0"], "H2O-r1": base["rank1"]}
    for arm, pre in (("T", "T"), ("C", "C"), ("C_s1", "Cs1_"), ("T_s1", "Ts1_"), ("R", "R"), ("S", "S"), ("D6", "D6_")):
        f = P / f"A_lora_ctrl{arm}_audit.jsonl"
        if f.exists():
            for c, d in _acc(read_jsonl(f)).items():
                acc[f"{pre}{c.replace('rank', '')}"] = d
    cols = [c for c in ["Q", "T1", "T4", "T16", "T64", "Ts1_1", "Ts1_64", "C1", "C4", "C16", "C64", "Cs1_1", "Cs1_64",
                        "R1", "R64", "S1", "S64", "D6_1", "D6_64", "H2O-r1", "H2O"] if c in acc]
    ids = [i for i in acc["Q"] if all(i in acc[c] for c in cols)]
    bench = {i: acc["Q"][i][0] for i in ids}
    groups = {"IN (trained in T)": [b for b in set(bench.values()) if b in IN],
              "JevBench": [b for b in set(bench.values()) if b.startswith("JevBench")],
              "INHOUSE": [b for b in set(bench.values()) if b.startswith("INHOUSE")]}
    groups["OUT (other DI)"] = [b for b in set(bench.values()) if not any(b in g for g in groups.values())]
    L = ["# Controlled LoRA: spectral audit (accuracy %, macro over benchmarks)", "",
         "| group | n bench | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    v = {c: {i: acc[c][i][1] for i in ids} for c in cols}
    for g, bs in groups.items():
        row = [np.mean([np.mean([v[c][i] for i in ids if bench[i] == b]) for b in bs]) * 100 for c in cols]
        L.append(f"| {g} | {len(bs)} | " + " | ".join(f"{x:.1f}" for x in row) + " |")
    L += ["", "## Per benchmark", "", "| benchmark | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for b in sorted(set(bench.values())):
        bi = [i for i in ids if bench[i] == b]
        L.append(f"| {b} | {len(bi)} | " + " | ".join(f"{100 * np.mean([v[c][i] for i in bi]):.1f}" for c in cols) + " |")
    rng = np.random.default_rng(0)
    L += ["", "## Effects (macro over benchmarks, paired bootstrap 95% CI)", ""]
    for g in ("IN (trained in T)", "OUT (other DI)", "JevBench", "INHOUSE"):
        ib = {b: [i for i in ids if bench[i] == b] for b in groups[g]}
        for r in ("1", "4", "16", "64"):
            for x, y in ((f"T{r}", f"C{r}"), (f"T{r}", "Q"), (f"C{r}", "Q"), (f"T{r}", f"Cs1_{r}"), (f"Cs1_{r}", "Q")):
                if x in v and y in v:
                    pt, lo, hi = _macro_diff(v[x], v[y], ib, rng, 500)
                    L.append(f"- {g}: {x} - {y} = {pt:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    if "Cs1_1" in v:
        for g in ("OUT (other DI)", "JevBench", "INHOUSE", "IN (trained in T)"):
            ib = {b: [i for i in ids if bench[i] == b] for b in groups[g]}
            for x, y in (("Cs1_1", "Cs1_64"), ("C1", "C64"), ("Cs1_1", "C1"), ("Ts1_1", "Cs1_1"), ("Ts1_64", "Cs1_64"),
                         ("Ts1_1", "C1"), ("Ts1_64", "C64"), ("S1", "Q"), ("S64", "Q"), ("S1", "C1"), ("R1", "Q")):
                if x not in v or y not in v:
                    continue
                pt, lo, hi = _macro_diff(v[x], v[y], ib, rng, 500)
                L.append(f"- {g}: {x} - {y} = {pt:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    txt = "\n".join(L)
    (OUT / "report.md").write_text(txt)
    print(txt)


def geom(a):
    """Per matrix: |cos| of the top singular directions (left u1, right v1) between arms T, C and H2O; and the share of
    each arm's update energy in its top-1 / top-4 directions."""
    from pipeline.stages import lora
    fac = {k: torch.load(OUT / f"lora_{k}.pt") for k in ("T", "C")}

    def svd(B, A, k=4):
        Qb, Rb = torch.linalg.qr(B)
        Qa, Ra = torch.linalg.qr(A.T)
        U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
        return Qb @ U[:, :k], S, (Qa @ Vh.T[:, :k]).T

    lora.WHICH[0] = "h2o"
    rows = []
    for n, (B, A) in fac["T"].items():
        ut, st, vt = svd(B.double(), A.double())
        uc, sc, vc = svd(fac["C"][n][0].double(), fac["C"][n][1].double())
        r = {"name": n, "layer": int(n.split(".")[1]), "fam": lora.family(n),
             "T_top1": float(st[0] ** 2 / (st ** 2).sum()), "C_top1": float(sc[0] ** 2 / (sc ** 2).sum()),
             "T_top4": float((st[:4] ** 2).sum() / (st ** 2).sum()),
             "TC_u1": float(abs(ut[:, 0] @ uc[:, 0])), "TC_v1": float(abs(vt[0] @ vc[0]))}
        if a.h2o:
            Wq = _qwen_tensor(n)
            d = (lora.h2o_tensor("model.language_model." + n).double() - Wq.double())
            U, S, Vh = torch.linalg.svd(d, full_matrices=False)
            r.update({"TH_u1": float(abs(ut[:, 0] @ U[:, 0])), "TH_v1": float(abs(vt[0] @ Vh[0])),
                      "CH_u1": float(abs(uc[:, 0] @ U[:, 0])), "CH_v1": float(abs(vc[0] @ Vh[0])),
                      "H_top1": float(S[0] ** 2 / (S[:64] ** 2).sum())})
        rows.append(r)
    write_jsonl(OUT / "geom.jsonl", rows)
    chance = 1 / np.sqrt(2560)
    print(f"matrices {len(rows)}; chance |cos| ~ {chance:.3f} (d=2560)")
    for f in ("mlp", "attn", "linattn"):
        z = [r for r in rows if r["fam"] == f]
        keys = [k for k in z[0] if k not in ("name", "layer", "fam")]
        print(f, len(z), " ".join(f"{k} {np.mean([r[k] for r in z]):.3f}" for k in keys))


def _qwen_tensor(k):
    import glob
    from safetensors import safe_open
    for f in sorted(glob.glob(f"{HUB}/models--Qwen--Qwen3.5-4B/snapshots/*/*.safetensors")):
        with safe_open(f, "pt") as s:
            if "model.language_model." + k in s.keys():
                return s.get_tensor("model.language_model." + k)
    raise KeyError(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "report", "geom", "selflabel", "teachlabel"])
    ap.add_argument("--teacher")
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--soft", action="store_true", help="train: cross-entropy to the item's teacher distribution")
    ap.add_argument("--teacher-hard", action="store_true", help="train: teacher argmax as the label")
    ap.add_argument("--h2o", action="store_true", help="geom: also compare with H2O's update (slow, CPU)")
    ap.add_argument("--arm")
    ap.add_argument("--n-shared", type=int)
    ap.add_argument("--n-target", type=int)
    ap.add_argument("--r", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--budget", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", help="suffix of the saved factors, e.g. _s1")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--init-merge", help="train: s1.merge spec to start from instead of the base")
    ap.add_argument("--offset", action="store_true", help="train: output-bias vectors only (no LoRA)")
    a = args_for(ap, "train")
    {"data": data, "train": train, "report": report, "geom": geom, "selflabel": selflabel, "teachlabel": teachlabel}[a.cmd](a)


if __name__ == "__main__":
    main()
