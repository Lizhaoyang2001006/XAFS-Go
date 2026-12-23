# -*- coding: utf-8 -*-
"""fit_protocol.py -- auditable statistical protocol shared by the primary fit and conditional CN."""
from __future__ import annotations

import math
from typing import Any

PROTOCOL_SCHEMA = "xafs-fit-protocol-v1"


def _fv(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _kw_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, (int, float)):
        return (int(value),)
    return tuple(int(v) for v in value)


def _active_cumulant(fit: Any, explicit: Any, attr: str) -> tuple[str, ...]:
    if explicit is not None:
        return tuple(sorted(str(x) for x in explicit))
    out = []
    for p in (_fv(fit, "paths", []) or []):
        if _fv(p, attr, None) is not None:
            out.append(str(_fv(p, "label", "")))
    return tuple(sorted(out))


def build_fit_protocol(
    *,
    absorber_symbol: str,
    edge: str,
    data_sha256: str,
    fit: Any,
    include_ms: bool,
    isotropic_deltar: bool,
    hetero_cocupancy: bool,
    active_c3: Any = None,
    active_c4: Any = None,
    shared_sigma2: bool = False,
    shared_sigma2_mode: str | None = None,
    constraints_active: bool = False,
    bvs_active: bool = False,
    weight_mode: bool = False,
    ms_path_count: int | None = None,
    rmin_source: str = "explicit",
    rmax_source: str = "explicit",
    kweights_override: Any = None,
    fallback: dict | None = None,
) -> dict:
    """Record the actual fitting protocol; path identities are not compared across structural models, while fit settings must match."""
    if fit is None:
        raise ValueError("build_fit_protocol requires an actual FitResult")
    fb = dict(fallback or {})

    def _val(key: str, default: Any = None) -> Any:
        value = _fv(fit, key, None)
        if value is None:
            value = fb.get(key, default)
        return value

    raw_kws = (kweights_override if kweights_override is not None
               else _fv(fit, "kweights", None))
    if raw_kws is None:
        raw_kws = fb.get("kweights")
    kws = _kw_tuple(raw_kws)
    if not kws:
        raise ValueError("FitResult is missing the actual kweights tuple")
    paths = list(_val("paths", []) or [])
    raw_groups = _fv(fit, "sigma2_groups", None)
    shared = bool(shared_sigma2 or raw_groups is not None)
    if shared_sigma2_mode is not None:
        s2_mode = str(shared_sigma2_mode).strip().lower()
        if s2_mode not in ("none", "all", "groups"):
            raise ValueError(f"unknown shared_sigma2_mode={shared_sigma2_mode!r}")
        if s2_mode != "none":
            shared = True
    elif not shared:
        s2_mode = "none"
    elif (isinstance(raw_groups, (list, tuple)) and len(raw_groups) == 1
          and paths and sorted(int(i) for i in raw_groups[0]) == list(range(len(paths)))):
        s2_mode = "all"
    else:
        s2_mode = "groups"
    isotropic = bool(isotropic_deltar
                     or _fv(fit, "lattice_strain", None) is not None)
    return {
        "schema": PROTOCOL_SCHEMA,
        "dataset_sha256": str(data_sha256 or ""),
        "absorber_symbol": str(absorber_symbol or "").capitalize(),
        "absorbing_edge": str(edge or ""),
        "kmin": float(_val("kmin")),
        "kmax": float(_val("kmax")),
        "kweights": kws,
        "fit_space": str(_val("fit_space", "r") or "r").lower(),
        "rmin": float(_val("rmin")),
        "rmax": float(_val("rmax")),
        "rmin_source": ("explicit" if str(rmin_source) == "explicit"
                        else "model_auto"),
        "rmax_source": ("explicit" if str(rmax_source) == "explicit"
                        else "model_auto"),
        "s02": float(_val("s02")),
        "include_ms": bool(include_ms),
        "ms_path_count": (None if ms_path_count is None else int(ms_path_count)),
        "path_count": len(paths),
        "isotropic_deltar": isotropic,
        "hetero_cocupancy": bool(hetero_cocupancy),
        "active_c3": _active_cumulant(fit, active_c3, "c3"),
        "active_c4": _active_cumulant(fit, active_c4, "c4"),
        "shared_sigma2": shared,
        "shared_sigma2_mode": s2_mode,
        "constraints_active": bool(constraints_active),
        "bvs_active": bool(bvs_active),
        "weight_mode": bool(weight_mode),
    }


def _effective_s2_mode(protocol: dict) -> str:
    mode = protocol.get("shared_sigma2_mode")
    if mode is not None:
        return str(mode).strip().lower()
    return "groups" if protocol.get("shared_sigma2") else "none"


def protocol_support_reasons(protocol: dict | None,
                             *, multi_site: bool = False) -> list[str]:
    """Identify protocol settings currently inherited faithfully by conditional CN; unsupported settings must be explicitly rejected."""
    if not isinstance(protocol, dict) or not protocol:
        return ["main-fit protocol is missing; cannot verify that formal CN inherits the same statistical model"]
    if protocol.get("schema") != PROTOCOL_SCHEMA:
        return [f"Unrecognized main-fit protocol version: {protocol.get('schema')!r}"]
    reasons: list[str] = []
    sha = str(protocol.get("dataset_sha256") or "").strip().lower()
    if (len(sha) != 64
            or any(ch not in "0123456789abcdef" for ch in sha)):
        reasons.append("dataset SHA256 is missing or not 64 hexadecimal characters")
    kws = _kw_tuple(protocol.get("kweights"))
    if not kws or any(w not in (0, 1, 2, 3, 4) for w in kws):
        reasons.append(f"main-fit kweights={kws!r} missing or contains unsupported weights")
    if protocol.get("fit_space") != "r":
        reasons.append(f"fit_space={protocol.get('fit_space')!r} is not R space")
    if protocol.get("isotropic_deltar"):
        reasons.append("main fit uses isotropic_deltar global lattice constraint")
    if protocol.get("hetero_cocupancy"):
        reasons.append("main fit uses hetero_cocupancy shared-occupancy branch constraint")
    if protocol.get("active_c3"):
        reasons.append("main fit enables C3: " + ", ".join(protocol["active_c3"]))
    if protocol.get("active_c4"):
        reasons.append("main fit enables C4: " + ", ".join(protocol["active_c4"]))
    s2_mode = _effective_s2_mode(protocol)
    if s2_mode not in ("none", "all"):
        reasons.append("main fit uses explicit path-group sigma^2 sharing (cannot be inherited unambiguously across models; only 'all' is supported)")
    if protocol.get("constraints_active"):
        reasons.append("main fit uses user path constraints")
    if protocol.get("bvs_active"):
        reasons.append("main fit uses BVS soft restraints")
    if protocol.get("weight_mode"):
        reasons.append("effective degeneracy N_eff in motif_weights mode is not a coordination number")

    if multi_site and protocol.get("isotropic_deltar"):
        reasons.append("multi-site joint CN does not yet inherit cross-site isotropic_deltar")
    if multi_site and protocol.get("hetero_cocupancy"):
        reasons.append("multi-site joint CN does not yet inherit cross-site hetero_cocupancy")

    out: list[str] = []
    for reason in reasons:
        if reason not in out:
            out.append(reason)
    return out


_COMPARE_KEYS = (
    "dataset_sha256", "absorber_symbol", "absorbing_edge",
    "kmin", "kmax", "kweights", "fit_space", "rmin_source", "rmax_source",
    "rmin", "rmax", "s02",
    "include_ms", "isotropic_deltar", "hetero_cocupancy", "active_c3",
    "active_c4", "shared_sigma2", "shared_sigma2_mode", "constraints_active",
    "bvs_active", "weight_mode",
)
_FLOAT_KEYS = {"kmin", "kmax", "rmin", "rmax", "s02"}


def _norm(key: str, value: Any) -> Any:
    if key == "dataset_sha256":
        return str(value or "").strip().lower()
    if key == "kweights":
        return _kw_tuple(value)
    if key in ("active_c3", "active_c4"):
        return tuple(value or ())
    if key in _FLOAT_KEYS:
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if key in ("include_ms", "isotropic_deltar", "hetero_cocupancy",
               "shared_sigma2", "constraints_active", "bvs_active",
               "weight_mode"):
        return bool(value)
    return value


def protocol_mismatch_reasons(expected: dict, actual: dict) -> list[str]:
    """Compare primary-fit and conditional-CN protocols field by field and return any uninherited mismatches."""
    reasons: list[str] = []
    for key in _COMPARE_KEYS:
        if key == "shared_sigma2_mode":
            a, b = _effective_s2_mode(expected), _effective_s2_mode(actual)
        else:
            a, b = _norm(key, expected.get(key)), _norm(key, actual.get(key))
        if key in ("rmin", "rmax") \
                and expected.get(f"{key}_source") == "model_auto" \
                and actual.get(f"{key}_source") == "model_auto":


            continue
        if key in _FLOAT_KEYS and isinstance(a, (int, float)) \
                and isinstance(b, (int, float)):
            same = (math.isfinite(float(a)) and math.isfinite(float(b))
                    and math.isclose(float(a), float(b), rel_tol=1e-7,
                                     abs_tol=1e-8))
        else:
            same = a == b
        if not same:
            reasons.append(f"{key}: main fit={expected.get(key)!r}; conditional CN={actual.get(key)!r}")
    return reasons
