"""pipeline/config.py — read config/default.yaml (the only config) and apply --set overrides.

Everything that reads settings goes through here: GPU stages, analyses, table and figure generators.
"""
import copy
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "default.yaml"


def apply_overrides(config, overrides):
    """'dotted.path=value' (value parsed as YAML: '0.25' -> 0.25, '[1, 2]' -> [1, 2]). The only override mechanism."""
    c = copy.deepcopy(config)
    for item in overrides or []:
        path, _, value = item.partition("=")
        node = c
        keys = path.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = yaml.safe_load(value)
    return c


@lru_cache(maxsize=1)
def _load():
    return yaml.safe_load(CONFIG.read_text())


def load(overrides=None):
    return apply_overrides(_load(), overrides)


_ACTIVE = None


def set_active(cfg):
    """The CLI resolves the config (file + --set) once and makes it the one every module reads at import."""
    global _ACTIVE
    _ACTIVE = cfg


def active():
    return _ACTIVE if _ACTIVE is not None else load()


def path(key, cfg=None):
    """A path from the `paths` block, absolute."""
    return ROOT / (cfg or load())["paths"][key]


def stage_dir(base, cfg=None):
    """Folder of the per-item stage outputs of one base (runs/pilots<tag>)."""
    cfg = cfg or load()
    return path("runs", cfg) / f"pilots{cfg['bases'][base]['tag']}"


def slug(repo):
    return repo.replace("/", "--")


def models(kind, cfg=None):
    """[(base, entry)] for kind in releases / excluded / controls, in config order."""
    cfg = cfg or load()
    return [(b, e) for b, es in cfg.get(kind, {}).items() for e in es]


def audit_bases(cfg=None):
    """The bases that have released decision models (the audit); the others serve the mechanism runs only."""
    cfg = cfg or load()
    return [b for b in cfg["bases"] if cfg.get("releases", {}).get(b)]
