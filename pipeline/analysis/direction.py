"""Direction of the offset in the residual stream (RQ2 "same direction", RQ3 controls).

Input (stage `shift`): for every model, the last-position residual state after each layer on the same
study.direction.prompts held-back training prompts, under base / offset / release. Shifts:
  offset shift    d_off  = state(offset)  - state(base)
  remainder shift d_rem  = state(release) - state(offset)
Mean shifts (over prompts) are compared between models by cosine; the per-prompt version averages the cosine of
two models' shifts on the same prompt. Needs the saved states (large; kept where the GPU stages ran).

python -m pipeline.analysis.direction   ->  results/analysis/direction.{json,md}
"""
import glob

import numpy as np

from pipeline import config
from pipeline.analysis._output import load, save


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def compute():
    cfg = config.load()
    var = cfg["study"]["direction"]["variant"]
    exc = set(load("releases")["exceptions"]) if (config.path("analysis") / "releases.json").exists() else set()
    kinds = {config.slug(e["repo"]): (e["name"], k) for k in ("releases", "controls") for _, e in config.models(k, cfg)}
    out = {}
    for base in config.audit_bases(cfg):
        b = cfg["bases"][base]
        files = sorted(glob.glob(str(config.path("runs") / f"shift{b['tag']}" / "*.npz")))
        Z, names, kind = {}, [], {}
        for f in files:
            s = f.split("/")[-1][:-len(".npz")]
            if s not in kinds:
                continue
            nm, k = kinds[s]
            z = np.load(f)
            Z[nm] = {"off": z[var] - z["base"], "rem": z["full"] - z[var], "base": z["base"]}
            names.append(nm)
            kind[nm] = "control" if k == "controls" else ("exception" if nm in exc else "regular")
        dec = [n for n in names if kind[n] != "control"]
        reg = [n for n in names if kind[n] == "regular"]
        ctl = [n for n in names if kind[n] == "control"]
        nl = Z[names[0]]["base"].shape[1]
        layers = sorted({nl // 4 - 1, nl // 2 - 1, 3 * nl // 4 - 1, nl - 1})
        per_layer = []
        for L in layers:
            row = {"layer": L + 1}
            for k in ("off", "rem"):
                U = {n: unit(Z[n][k][:, L].mean(0)) for n in names}
                P = {n: unit(Z[n][k][:, L]) for n in names}
                for sub, ms in (("decision", dec), ("regular", reg)):
                    pairs = [(i, j) for a, i in enumerate(ms) for j in ms[a + 1:]]
                    row[f"{k}_{sub}_mean"] = float(np.mean([U[i] @ U[j] for i, j in pairs]))
                    row[f"{k}_{sub}_prompt"] = float(np.mean([(P[i] * P[j]).sum(-1).mean() for i, j in pairs]))
                if ctl:
                    row[f"{k}_control_vs_regular"] = [float(U[c] @ U[r]) for c in ctl for r in reg]
            row["offset_norm_rel"] = float(np.mean([np.linalg.norm(Z[n]["off"][:, L].mean(0)) /
                                                    np.linalg.norm(Z[n]["base"][:, L], axis=-1).mean() for n in dec]))
            per_layer.append(row)
        L = nl // 2 - 1
        U = np.stack([unit(Z[n]["off"][:, L].mean(0)) for n in names])
        Ur = np.stack([unit(Z[n]["rem"][:, L].mean(0)) for n in names])
        out[base] = {"models": names, "kind": kind, "layers": per_layer, "mid_layer": L + 1, "n_layers": nl,
                     "prompts": int(Z[names[0]]["base"].shape[0]), "offset_cos_mid": U @ U.T,
                     "remainder_cos_mid": Ur @ Ur.T}
    return {"unit": "cosine", "bases": out}


def render(res):
    for base, r in res["bases"].items():
        print(f"== {base}: {len(r['models'])} models, {r['prompts']} prompts, {r['n_layers']} layers")
        for row in r["layers"]:
            c = row.get("off_control_vs_regular")
            cs = f" | controls vs regular {min(c):.2f}..{max(c):.2f}" if c else ""
            print(f"  layer {row['layer']:2d}: offset mean-shift cos all {row['off_decision_mean']:.2f} regular "
                  f"{row['off_regular_mean']:.2f}; per prompt {row['off_regular_prompt']:.2f} | remainder "
                  f"{row['rem_regular_mean']:.2f}, per prompt {row['rem_regular_prompt']:.2f}{cs}")


if __name__ == "__main__":
    save("direction", compute(), render)
