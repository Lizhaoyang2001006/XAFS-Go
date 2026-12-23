# -*- coding: utf-8 -*-
"""
env_check.py - environment self-check to run before any task.
================================================================
Usage (use the project virtual-environment interpreter):

    python scripts/env_check.py

Print Python and dependency versions; exit 1 if any required package is missing.
"""
import sys

REQUIRED = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("gemmi", "gemmi"),
    ("larch", "xraylarch"),
]


def _version(mod) -> str:
    v = getattr(mod, "__version__", None)
    if isinstance(v, str):
        return v
    try:
        from larch.version import __version__ as lv   # larch version special case
        return lv
    except Exception:
        return "?"


def main():
    print(f"python      {sys.version.split()[0]}   {sys.executable}")
    missing = []
    for name, pkg in REQUIRED:
        try:
            print(f"{pkg:<11} {_version(__import__(name))}")
        except Exception as exc:      # ImportError and related failures mean missing
            missing.append(pkg)
            print(f"{pkg:<11} MISSING -- {type(exc).__name__}: {exc}")
    if missing:
        sys.exit(f"\nIncomplete environment; missing: {sorted(missing)}"
                 f" (missing larch/gemmi disables S1-S7)")
    print("\nEnvironment self-check passed")


if __name__ == "__main__":
    main()
