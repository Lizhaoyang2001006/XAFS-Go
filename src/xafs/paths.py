# -*- coding: utf-8 -*-
"""src/xafs/paths.py - Authoritative resolver for the repository root and key directories.

All modules across ``src/xafs/{domain,adapters,io,core,cli}/`` must resolve the repo
root through this module rather than hardcoding ``Path(__file__).resolve().parent``.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
STRUCTURE_LIB_ROOT = REPO_ROOT / "_structure_lib"
FEFF_CACHE_ROOT = REPO_ROOT / "_feff_cache"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
