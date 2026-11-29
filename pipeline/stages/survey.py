"""Survey of released decision models built on one base (2026-11-16): what kind of update is each one?

For every released model: which text-model tensors differ from the base, how large the change is, and how the energy
of each changed 2-D matrix is spread over its singular values (share in the top 1 / 4 / 16 / 64 directions; rank
needed for 99% of the energy). Classifies the update as low-rank adapter (merged LoRA), dense fine-tune, or head-only.
A repository that ships only a LoRA adapter (adapter_model.safetensors, no model weights) is surveyed through its
update scale * B @ A per adapted matrix (PEFT convention; scale = alpha / r, or alpha / sqrt(r) with rsLoRA).
Output runs/survey/<repo>.json + one summary line per model.
python -m pipeline.cli survey <repo> [<repo> ...]        (base = S1_BB backbone)
"""
import argparse
import glob
import json

import numpy as np
import torch
from safetensors import safe_open

from pipeline.models import backbone as bb
from pipeline.cli import args_for
from pipeline.common import HUB, RUNS

DEV = "cuda" if torch.cuda.is_available() else "cpu"  # a device-placement fact, not a setting


def index(repo):
    out = {}
    for f in sorted(glob.glob(f"{HUB}/models--{repo.replace('/', '--')}/snapshots/*/*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                out[k] = f
    return out


def get(idx, k):
    with safe_open(idx[k], "pt") as s:
        return s.get_tensor(k)


def adapter(repo):
    """{base-relative name: update} of an adapter-only repository (top-level adapter_model.safetensors and no model
    weights), else None."""
    snap = sorted(glob.glob(f"{HUB}/models--{repo.replace('/', '--')}/snapshots/*"))
    if not snap or not glob.glob(f"{snap[-1]}/adapter_model.safetensors") or glob.glob(f"{snap[-1]}/model*.safetensors"):
        return None
    cfg = json.load(open(f"{snap[-1]}/adapter_config.json"))
    assert not cfg.get("use_dora") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern"), repo
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    out = {}
    with safe_open(f"{snap[-1]}/adapter_model.safetensors", "pt") as s:
        for k in s.keys():
            if k.endswith(".lora_A.weight") and "language_model" in k and "layers." in k:
                a, b = s.get_tensor(k).to(DEV).float(), s.get_tensor(k.replace("lora_A", "lora_B")).to(DEV).float()
                out[k[k.find("layers."):].replace(".lora_A.weight", ".weight")] = (scale * b @ a).cpu()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+")
    a = args_for(ap, "survey")
    base = index(bb.BASE)
    bkeys = {k[len(bb.KEY):]: k for k in base if k.startswith(bb.KEY)}
    (RUNS / "survey").mkdir(parents=True, exist_ok=True)
    for repo in a.repos:
        idx = index(repo)
        ad = adapter(repo)
        if not idx:
            print(f"SURVEY {repo}: no safetensors found", flush=True)
            continue
        # map this model's keys onto the base text-model keys by longest common suffix (prefixes differ per exporter)
        suff = {}
        for k in idx:
            if "language_model" not in k or k.startswith("mtp."):  # mtp.layers.* would collide with text layers
                continue
            i = k.find("layers.")
            if i >= 0:
                suff[k[i:]] = k
        for name in ("embed_tokens.weight", "norm.weight", "norm_f.weight"):
            for k in idx:
                if k.endswith(name) and "vision" not in k and "visual" not in k:
                    suff.setdefault(name, k)
        rows, missing, shape_mismatch = [], 0, 0
        if ad is not None:
            stray = sorted(set(ad) - set(bkeys))
            assert not stray, f"{repo}: adapted matrices with no base matrix: {stray[:4]}"
        for name, bk in sorted(bkeys.items()):
            if ad is not None:  # adapter only: a matrix it does not adapt is unchanged
                w0 = get(base, bk)
                d = ad[name].to(DEV) if name in ad else torch.zeros(w0.shape, device=DEV)
                if d.shape != w0.shape:
                    shape_mismatch += 1
                    continue
            else:
                if name not in suff:
                    missing += 1
                    continue
                w0, w1 = get(base, bk), get(idx, suff[name])
                if w0.shape != w1.shape:
                    shape_mismatch += 1
                    continue
                d = w1.to(DEV).float() - w0.to(DEV).float()
            n0, nd = w0.float().norm().item(), d.norm().item()
            row = {"name": name, "dim": d.dim(), "rel": nd / max(n0, 1e-12)}
            if d.dim() == 2 and nd > 0 and "embed" not in name:
                s = torch.linalg.svdvals(d)
                e = (s ** 2).cumsum(0) / (s ** 2).sum()
                row.update({f"e{r}": e[min(r, len(e)) - 1].item() for r in (1, 4, 16, 64)},
                           r99=int((e < 0.99).sum().item()) + 1, drop64=(s[min(64, len(s) - 1)] / s[0]).item())
            rows.append(row)
        extra = [k for k in idx if "layers." not in k and "vision" not in k and "visual" not in k
                 and not k.endswith(("embed_tokens.weight", "norm.weight", "norm_f.weight"))]
        ch = [r for r in rows if r["rel"] > 0]
        m2 = [r for r in ch if "e1" in r]
        emb = [r["rel"] for r in rows if "embed" in r["name"]]
        summ = {"repo": repo, "tensors": len(rows), "missing": missing, "shape_mismatch": shape_mismatch,
                "changed": len(ch), "changed_2d": len(m2),
                "changed_other": len([r for r in ch if "e1" not in r and "embed" not in r["name"]]),
                "embed_rel": emb[0] if emb else None,
                "rel_median": float(np.median([r["rel"] for r in m2])) if m2 else 0.0,
                **{f"e{r}": float(np.mean([x[f"e{r}"] for x in m2])) if m2 else None for r in (1, 4, 16, 64)},
                "r99_median": float(np.median([x["r99"] for x in m2])) if m2 else None,
                "extra_keys": extra[:12], "n_extra": len(extra)}
        if not m2:
            kind = "no change in text matrices (head-only or identical)"
        elif summ["e64"] > 0.999:
            kind = f"low-rank (rank<=64; r99 median {summ['r99_median']:.0f})"
        elif summ["e64"] > 0.9:
            kind = "mostly low-rank"
        else:
            kind = "dense"
        summ["kind"] = kind
        json.dump({"summary": summ, "rows": rows}, open(RUNS / "survey" / f"{repo.replace('/', '--')}.json", "w"))
        print(f"SURVEY {repo}: {kind}; changed {summ['changed_2d']} matrices + {summ['changed_other']} other of "
              f"{len(rows)} (missing {missing}, shape mismatch {shape_mismatch}); median rel {summ['rel_median']:.4f}; "
              f"energy top1/4/16/64 " + "/".join(f"{summ[f'e{r}']:.2f}" if summ[f'e{r}'] is not None else "-" for r in (1, 4, 16, 64))
              + f"; embed rel {summ['embed_rel']}; extra keys {summ['n_extra']} {extra[:4]}", flush=True)


if __name__ == "__main__":
    main()
