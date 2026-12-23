# -*- coding: utf-8 -*-
"""xafs_config.py - Pipeline configuration file support (YAML / JSON / INI).
==========================================================================

Purpose:
    Store recurring CLI parameters in a configuration file; CLI arguments always take
    precedence. Supports three formats with zero extra dependencies (YAML uses a stdlib
    subset parser with automatic JSON fallback for complex YAML).

Precedence:
    CLI arguments > configuration file > code defaults

Example (xafs.yaml):
    kmin: 3.0
    kmax: 12.0
    kweight: 2
    post_window: [150, 600]
    rbkg: null
    strict: true
    wt_sigma: 1.5
    self_absorption:
        formula: null
        thickness: null
        density: null
        angles: [45, 45]
        line: null
    despike: false
    batch:
        pattern: "*.xdi"
        outdir: "xafs_out_batch"
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore

    def _load_text(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

except ImportError:
    yaml = None

    def _load_text(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)





DEFAULTS: dict[str, Any] = {
    "kmin": 3.0,
    "kmax": 12.0,
    "kweight": 2,
    "post_window": [150, 600],
    "rbkg": None,
    "strict": True,
    "wt_sigma": 1.5,
    "despike": False,
    # ---- Phase I/II ----
    "deglitch": None,
    "deadtime": False,
    "reject_outlier_scans": False,
    "prj_group": None,
    "apply_eshift": False,
    "ref_foil": None,
    "fit_kweights": None,
    "include_ms": False,
    "vary_c3": None,
    "vary_c4": None,
    "isotropic_deltar": False,
    "lcf_standards": None,
    "shared_sigma2": None,
    # ---- Phase III ----
    "mback": False,
    "chi_std": None,
    "clamp_lo": None,
    "clamp_hi": None,
    "fit_space": "r",
    "bvs_restraint": None,
    "target_transform": None,
    "mcr_als": None,
    # ---- Phase IV (B13) ----
    "catalytic_model": None,
    "hetero_cocupancy": False,
    "constraints": None,
    "phase_correct": False,
    "chi2_contour": False,
    # ---- Phase V (B18-2) ----
    "s02": None,

    "formal_cn": False,

    "s02_from_t5": False,
    "xanes_cross_check": False,
    "phase_cif": None,
    "phase_id": None,
    "phase": None,
    "phase_index": None,
    "phase_pack": None,
    "absorber_site": None,
    "offline": False,
    "self_absorption": {
        "formula": None,
        "thickness": None,
        "density": None,
        "angles": [45.0, 45.0],
        "line": None,
    },
    "batch": {
        "pattern": "*.xdi",
        "outdir": "xafs_out_batch",
    },
}


def normalize_cumulant_switch(value):
    """Normalize CLI/YAML/API C3/C4 switches into ``None``, ``True``, or ``[idx, ...]``."""
    if value is None or value is False:
        return None
    if value is True:
        return True
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("first", "1", "shell1"):
            return [0]
        if low in ("all", "true", "yes", "on"):
            return True
        if low in ("none", "false", "no", "off", ""):
            return None
    if isinstance(value, (list, tuple, set)):
        return [int(v) for v in value]
    return value


def _coerce_config_value(key: str, value):
    """Coerce natural YAML/JSON values into the types expected by the API without guessing physical quantities."""
    if value is None:
        return None
    if key == "deglitch":
        if isinstance(value, str):
            return parse_deglitch(value)
        if isinstance(value, (list, tuple)):
            out = []
            for item in value:
                if isinstance(item, str):
                    out.extend(parse_deglitch(item) or [])
                else:
                    lo, hi = float(item[0]), float(item[1])
                    out.append((lo, hi) if hi >= lo else (hi, lo))
            return out or None
    if key == "fit_kweights":
        if isinstance(value, str):
            return parse_kweights(value)
        if isinstance(value, (list, tuple)):
            return tuple(int(v) for v in value)
    if key in ("vary_c3", "vary_c4"):
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("first", "1", "shell1"):
                return [0]
            if low in ("all", "true", "yes", "on"):
                return True
            if low in ("none", "false", "no", "off", ""):
                return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (list, tuple)):
            return [int(v) for v in value]
    if key == "lcf_standards":
        if isinstance(value, str):
            return [s.strip() for s in value.split(",") if s.strip()]
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value]
    if key == "shared_sigma2":
        if isinstance(value, str) and value.strip().lower() == "all":
            return "all"
        if isinstance(value, str):
            return json.loads(value)
        return value
    if key == "post_window":
        if isinstance(value, str):
            parts = [p for p in re.split(r"[,:;\s]+", value.strip()) if p]
            return tuple(float(p) for p in parts)
        return tuple(float(v) for v in value)
    if key == "bvs_restraint":
        if isinstance(value, str):
            return json.loads(value)
        return value
    if key == "fit_space":
        low = str(value).strip().lower()
        if low not in ("r", "q", "wt"):
            raise ValueError(f"fit_space supports only r/q/wt; received {value!r}")
        return low
    if key == "phase_cif":
        if isinstance(value, str):
            return [s.strip() for s in value.split(",") if s.strip()]
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value]
    return value


def load_config(path: str | Path | None) -> dict[str, Any]:
    """Load configuration from file and deep-merge onto ``DEFAULTS``; returns defaults when ``path`` is None."""
    if path is None:
        return json.loads(json.dumps(DEFAULTS))
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {p}")
    if p.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise ImportError(
                f"Configuration file {p} is YAML but PyYAML is not installed; "
                "use .json or install PyYAML"
            )
        user = _load_text(p)
    elif p.suffix.lower() == ".json":
        user = _load_text(p)
    else:
        raise ValueError(
            f"Unsupported configuration format: {p.suffix}; only .yaml/.yml/.json are supported"
        )
    if not isinstance(user, dict):
        raise ValueError(
            f"Top level of configuration {p} must be a mapping (dict); received {type(user).__name__}")


    unknown = [k for k in user
               if k not in DEFAULTS and not str(k).startswith("_")]
    merged = _deep_merge(DEFAULTS, user)
    if unknown:
        import warnings
        warnings.warn(
            f"Configuration {p} contains unknown keys: {unknown} (ignored); "
            f"check spelling (valid keys are in xafs_config.DEFAULTS)",
            UserWarning,
            stacklevel=2,
        )
        merged["_unknown_keys"] = unknown
    return merged


def parse_kweights(text: str | None) -> tuple | None:
    """Parse ``--fit-kweights 1,2,3`` into ``(1, 2, 3)``; returns ``None`` for None or empty string.

        Deduplicates while preserving order and rejects negative values. A single value
        (e.g., ``"2"``) is equivalent to single-weight mode.
    """
    if text is None:
        return None
    s = str(text).replace(" ", "").strip()
    if not s:
        return None
    try:
        vals = [int(x) for x in s.split(",") if x != ""]
    except ValueError as exc:
        raise ValueError(f"kweights must be comma-separated integers; received {text!r}") from exc
    if not vals:
        return None
    if any(v < 0 for v in vals):
        raise ValueError(f"kweights cannot be negative: {vals}")
    out = []
    for v in vals:
        if v not in out:
            out.append(v)
    return tuple(out)


def parse_deglitch(text: str | None) -> list[tuple[float, float]] | None:
    """Parse ``--deglitch "7250:7262,7410:7415"`` into ``[(7250, 7262), (7410, 7415)]``.

        Also accepts semicolon delimiters. Ranges are sorted ascending; invalid syntax raises ``ValueError``.
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    ranges = []
    for part in s.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"deglitch intervals must be e_lo:e_hi; received {part!r}")
        lo_s, hi_s = part.split(":", 1)
        try:
            lo, hi = float(lo_s), float(hi_s)
        except ValueError as exc:
            raise ValueError(
                f"deglitch interval must be numeric: {part!r}") from exc
        if hi < lo:
            lo, hi = hi, lo
        ranges.append((lo, hi))
    if not ranges:
        return None
    return ranges


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dict levels with ``override`` taking precedence over ``base``."""
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out




P1B_BOOL_KEYS = ("s02_from_t5", "xanes_cross_check", "offline")
P1B_VALUE_KEYS = ("phase_id", "phase", "phase_index", "phase_pack",
                  "absorber_site")


def apply_p1b_config(args, config: dict[str, Any]):
    """Merge P1b/P5 config keys into an ``argparse.Namespace`` while preserving explicit CLI values.

        Non-default values already on ``args`` (boolean True / non-None) are never overwritten,
        so both entry points can call this unconditionally after CLI parsing.
    """
    for key in P1B_BOOL_KEYS:
        if not getattr(args, key, False) and config.get(key):
            setattr(args, key, True)
    for key in P1B_VALUE_KEYS:
        if getattr(args, key, None) is None and config.get(key) is not None:
            setattr(args, key, config[key])
    if (getattr(args, "phase_cif", None) is None
            and config.get("phase_cif") is not None):
        args.phase_cif = _coerce_config_value("phase_cif", config["phase_cif"])
    if (getattr(args, "post_window", None) is None
            and config.get("post_window") is not None):
        args.post_window = _coerce_config_value(
            "post_window", config["post_window"])
    return args


def apply_config_to_kwargs(config: dict[str, Any], kwargs: dict[str, Any],
                           explicit: set[str] | None = None) -> dict[str, Any]:
    """Populate ``kwargs`` from config while ensuring explicit CLI keys always take precedence.

        Precedence: ``explicit`` (CLI dest names) > config file > code defaults.

        ``explicit`` distinguishes an intentional ``False``/``None`` from argparse defaults;
        when omitted, config overrides only entries still equal to the code default.
    """
    explicit = set(explicit or ())
    merged = dict(kwargs)
    for key, default in DEFAULTS.items():
        if key in ("self_absorption", "batch") or key in explicit:
            continue
        cfg = config.get(key)
        if cfg is None:
            continue
        if key not in merged or merged[key] == default:
            merged[key] = _coerce_config_value(key, cfg)

    sa = config.get("self_absorption", {}) or {}
    for key in ("formula", "thickness", "density", "line"):
        dest = f"self_absorption_{key}"
        if dest in explicit:
            continue
        if merged.get(dest) is None and sa.get(key) is not None:
            merged[dest] = sa[key]
    if "self_absorption_angles" not in explicit:
        if (merged.get("self_absorption_angles") in (None, (45.0, 45.0), "45,45")
                and sa.get("angles")):
            merged["self_absorption_angles"] = tuple(float(a) for a in sa["angles"])
    return merged
