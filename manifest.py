"""Startup/shutdown manifest at ~/.vector-plus/installed/image-builder.json.

Separate from Cart Builder's manifest — one file per Builder. Present-on-disk
means the exe is running. Future suite-launcher discovery consumes this;
Day 1 web frontend probes /health directly.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from config import VECTOR_PLUS_DIR, VERSION

MANIFEST_DIR = VECTOR_PLUS_DIR / "installed"
MANIFEST_PATH = MANIFEST_DIR / "image-builder.json"

_log = logging.getLogger(__name__)


def write(port: int) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "exe": "image-builder",
        "version": VERSION,
        "port": port,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
        "capabilities": ["ocr"],
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def clear() -> None:
    try:
        MANIFEST_PATH.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        _log.warning("could not delete manifest %s: %s", MANIFEST_PATH, e)
