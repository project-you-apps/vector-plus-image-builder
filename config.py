"""Read/write ~/.vector-plus/config.json.

Shared with Cart Builder — same file. We only touch fields we own so we
don't clobber Cart Builder's persisted state.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

VERSION = "0.1.0"
DEFAULT_PORT = 7879

VECTOR_PLUS_DIR = Path.home() / ".vector-plus"
CONFIG_PATH = VECTOR_PLUS_DIR / "config.json"

_log = logging.getLogger(__name__)


def _defaults() -> dict:
    return {
        "image_builder_port": DEFAULT_PORT,
        "image_builder_version": VERSION,
    }


def load() -> dict:
    VECTOR_PLUS_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        cfg = _defaults()
        save(cfg)
        return cfg
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        _log.warning("config unreadable (%s); using defaults", e)
        return _defaults()

    # Merge our defaults into the on-disk config only for keys we own.
    # Preserves Cart Builder's fields (last_save_dir, port, version, etc.).
    for k, v in _defaults().items():
        data.setdefault(k, v)
    return data


def save(cfg: dict) -> None:
    VECTOR_PLUS_DIR.mkdir(parents=True, exist_ok=True)
    # Merge with any existing on-disk config so we don't clobber Cart Builder's fields.
    existing: dict = {}
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (OSError, ValueError):
            existing = {}
    existing.update(cfg)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


def update(**kwargs) -> dict:
    cfg = load()
    cfg.update(kwargs)
    save(cfg)
    return cfg
