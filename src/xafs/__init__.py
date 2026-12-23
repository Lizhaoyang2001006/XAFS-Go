# -*- coding: utf-8 -*-
"""xafs - Layered core package for XAFS spectral processing and quantitative structure analysis.

Architecture (strictly unidirectional downward dependencies):
  cli      -> presentation, reporting, interactive windowing, and publication figures
  core     -> S1-S7 pipeline orchestration, structure ID, catalytic modeling, fitting, and physical gates
  io       -> data I/O, atomic no-overwrite writers, CIF gating, and phase-library provenance
  adapters -> isolation layer for third-party libraries (xraylarch / xraydb / FEFF / wavelet)
  domain   -> physical constants, frozen data contracts, 12 locked-element definitions, and config
"""
from __future__ import annotations

import sys
from pathlib import Path

from .paths import REPO_ROOT

_LAYER_NAMES = ("domain", "adapters", "io", "core", "cli")


def ensure_repo_paths() -> Path:
    """Insert the repo root, ``src/``, all five package layers, and ``scripts/`` into ``sys.path`` (idempotent, order-preserving)."""
    pkg_dir = Path(__file__).resolve().parent
    src_dir = pkg_dir.parent
    candidates = [
        str(REPO_ROOT),
        str(src_dir),
        *[str(pkg_dir / layer) for layer in _LAYER_NAMES],
        str(REPO_ROOT / "scripts"),
    ]
    for path_str in reversed(candidates):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return REPO_ROOT


ensure_repo_paths()
