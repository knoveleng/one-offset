"""HF-transformers harness for the 2026-11-09 pilots: load Qwen3.5-family text models, read the label distribution from
the final hidden state at the last prompt position (same readout as the vLLM gap map: softmax over the label tokens'
logits; tied embeddings, so logits = norm(h) . embed[label]), and capture / patch / steer the residual stream (decoder
layer outputs) at the last position.

Batches here are always B copies of ONE sequence (no padding), so batch row b can carry its own intervention.
"""
import torch

from pipeline.models.prompt import letter_ids, prefix

from pipeline import config

DEV = config.active()["run"]["device"]  # --set run.device=cpu for smoke tests while the GPU is busy


def load(name):
    """The text backbone (decoder layers + final norm) on the GPU, frozen; head(lm) gives the readout matrix."""
    if config.active()["run"]["cache_only"]:
        raise RuntimeError(f"run.cache_only=true: refusing to load {name}")
    if "Nemotron" in name or "nemotron" in name:
        from transformers import AutoModelForCausalLM
        from pipeline.models.backbone import patch_nemo
        patch_nemo()
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
        lm = m.model  # NemotronHModel: embeddings, layers, norm_f (last_hidden_state is normed)
        lm.__dict__["_head"] = m.lm_head.weight  # untied head; plain attribute, not a registered parameter
        lm.to(DEV).eval()
        lm._head.data = lm._head.data.to(DEV)
        lm._head.requires_grad_(False)
        for p in lm.parameters():
            p.requires_grad_(False)
        return lm
    from transformers import AutoModelForImageTextToText
    m = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map=None,
                                                    trust_remote_code=name.startswith("LiquidAI/"))  # LFM3: own code
    lm = m.model.language_model
    del m  # keep only the text model (vision tower dropped)
    lm.to(DEV).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


class Interv:
    """Per-layer interventions on the last-position residual (decoder layer output).
    plan[layer] = list of (batch_row, vector, mode) with mode 'set' (patch) or 'add' (steer).
    capture=True stores every layer's last-position output (row 0) in self.cap[layer]."""

    def __init__(self, lm):
        self.lm, self.plan, self.capture, self.cap, self.hs = lm, {}, False, {}, []
        for i, layer in enumerate(lm.layers):
            self.hs.append(layer.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.capture:
                self.cap[i] = h[:, -1].float().clone()
            if i in self.plan:
                h = h.clone()
                for b, v, mode in self.plan[i]:
                    v = v.to(h.dtype)
                    if mode == "set":
                        h[b, -1] = v
                    else:
                        h[b, -1] = h[b, -1] + v
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return out
        return f

    def remove(self):
        for h in self.hs:
            h.remove()


def head(lm):
    """Readout matrix [vocab, H]: the untied lm_head (Nemotron) or the tied input embeddings (Qwen3.5)."""
    lm = getattr(getattr(lm, "base_model", None), "model", lm)  # peft wrapper -> backbone
    return lm.__dict__["_head"] if "_head" in lm.__dict__ else lm.get_input_embeddings().weight


@torch.inference_mode()
def run(lm, ids, lids, batch=1):
    """Forward `batch` copies of ids; return label log-probs [batch, K] (fp32) and final normed states [batch, H]."""
    x = torch.tensor([ids] * batch, device=DEV)
    out = lm(input_ids=x, use_cache=False)
    h = out.last_hidden_state[:, -1]  # already normed by lm.norm
    W = head(lm)[lids].float()
    lg = h.float() @ W.T
    return torch.log_softmax(lg, -1), h.float()


def encode(tok, item, think=False):
    return tok.encode(prefix(tok, item, think), add_special_tokens=False)


def lids_for(tok, item):
    return letter_ids(tok, len(item["options"]))


TOK_BUDGET = 12000  # tokens per forward (batch x length) for multi-row interventions


def run_rows(lm, iv, ids, lids, rows):
    """rows: list (one per batch row) of lists of (layer, vector, mode). Runs in chunks; returns label log-probs [R, K]."""
    per = max(1, TOK_BUDGET // max(1, len(ids)))
    outs = []
    for s in range(0, len(rows), per):
        chunk = rows[s:s + per]
        plan = {}
        for b, row in enumerate(chunk):
            for L, v, mode in row:
                plan.setdefault(L, []).append((b, v, mode))
        iv.plan = plan
        lp, _ = run(lm, ids, lids, batch=len(chunk))
        iv.plan = {}
        outs.append(lp)
    return torch.cat(outs)
