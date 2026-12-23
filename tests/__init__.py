# -*- coding: utf-8 -*-
"""XAFS regression test package: mixin modules split verbatim from regression_test.py."""
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
import xafs  # noqa: F401
