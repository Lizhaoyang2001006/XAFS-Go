# -*- coding: utf-8 -*-
"""xafs_io.py -- data I/O layer
================================================================
Scope boundary: format conversion only, zero physics calculations.
  Read:  XDAC / XDI / plain text -> RawScan
  Write: ndarray -> text tables / JSON

Does not import ``athena`` / ``artemis`` / ``larch_wt``, so it can be reused
by any stage. μ(E) conversion lives here as a channel-role assignment rather
than spectroscopic processing: transmission takes the log ratio, fluorescence
takes the direct ratio, determined solely by the channels present in the file.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

import xafs_writer
from xafs_core import RawScan, XAFSConfigError, XAFSDataError

def measurement_identity(scan) -> tuple[bool | None, str]:
    cached = getattr(scan, "_measurement_identity", None)
    if cached is not None:
        return cached
    meta = getattr(scan, "meta", None) or {}
    mode = str(meta.get("mode") or "unknown")
    if mode in ("fluor", "fluo", "fluor_multichannel"):
        return True, f"mode={mode}"
    def present(attr):
        value = getattr(scan, attr, None)
        try:
            return value is not None and np.asarray(value).size > 0
        except (TypeError, ValueError):
            return False

    if mode in ("given", "trans"):
        roles = meta.get("mu_channel_roles")
        pair = ("it", "iref") if roles == "ln(It/Ir)" else ("i0", "it")
        try:
            arrays = [np.asarray(getattr(scan, key, None), dtype=float)
                      for key in (*pair, "mu")]
            incident, transmitted, mu = arrays
            valid = (mu.ndim == 1 and mu.size > 0
                     and incident.shape == transmitted.shape == mu.shape
                     and all(np.all(np.isfinite(a)) for a in arrays)
                     and np.all(incident > 0) and np.all(transmitted > 0))
            if valid and np.allclose(mu, np.log(incident / transmitted),
                                     rtol=0.0, atol=1e-6):
                return False, (f"Raw xmu and ln({pair[0]}/{pair[1]}) "
                               "agree pointwise (<=1e-6)")
        except (TypeError, ValueError):
            return None, f"Raw channels for mode={mode!r} are not valid numeric values"
    if mode != "trans" and present("ifluor") and not present("it"):
        return True, f"If channel exists without It: mode={mode}"
    return None, f"mode={mode!r} with no discriminable raw-channel evidence"


def capture_measurement_identity(scan) -> tuple[bool | None, str]:
    identity = measurement_identity(scan)
    scan._measurement_identity = identity
    scan.meta["measurement_identity"] = {
        "is_fluorescence": identity[0], "basis": identity[1], "stage": "raw"}
    return identity


# ================================================================

# ================================================================

def sniff_format(path) -> str:
    """Detect file format from leading header lines without speculative parsing.

        Returns: ``"XDAC"`` | ``"XDI"`` | ``"SIMPLE"``

    """
    path = Path(path)
    with path.open("rb") as fh:
        head = fh.read(2048).decode("latin-1", errors="replace")
    first = head.splitlines()[0] if head else ""
    if first.upper().startswith("XDAC"):
        return "XDAC"
    if first.lstrip().upper().startswith("# XDI"):
        return "XDI"
    if "# Column." in head:
        return "XDI"
    return "SIMPLE"


def _safe_float(value):
    """Parse numeric fields that may carry units (e.g., ``'7112.0 eV'``); return ``None`` on failure."""
    if value is None:
        return None
    try:
        return float(str(value).split()[0]) or None
    except (ValueError, IndexError):
        return None


def _to_float(token: str):
    """Convert tokens like ``'0.05k'`` / ``'15k'`` / ``'2.80'`` to ``float``; return ``None`` on failure."""
    try:
        return float(token.strip().rstrip("kK"))
    except ValueError:
        return None


# ================================================================

# ================================================================

def assert_channel_roles(i0, it, energy, name=""):
    """Physical sanity check guarding against silent channel mix-ups such as treating I0 as μ.

        Criteria:
            median(I0 / It) in (1.01, 1e5)  -- incident flux must exceed transmitted flux
            median(μ) in (0.05, 20)         -- absorption coefficient cannot span orders of magnitude

        Empirically, misreading I0 as μ shifts E0 by only 1.25 eV (hard to spot)
        while inflating ``edge_step`` from 0.47 to 979.9.

    """
    if np.any(i0 <= 0) or np.any(it <= 0):
        raise XAFSDataError("S1", f"{name}: I0/It contains non-positive values; column roles may be wrong")
    ratio = float(np.median(i0 / it))
    if not (1.01 < ratio < 1e5):
        raise XAFSDataError(
            "S1", f"{name}: median I0/It = {ratio:.4g} does not look like an incident/transmission ratio. "
                  f"check column order (XDAC is Energy,I0,It,Ir,IntTime)")
    mu = np.log(i0 / it)
    if not (0.05 < float(np.median(mu)) < 20):
        raise XAFSDataError(
            "S1", f"{name}: median mu = {np.median(mu):.4g} is outside reasonable range 0.05-20")


def _convert_energy_unit(energy, unit, name=""):
    """Convert XDI energy column units to eV; undeclared units default to eV for backward compatibility.

        Never silently treat keV as eV (reading 7.112 keV as eV shifts the edge by
        1000x and corrupts E0, k, and FT). Returns ``(energy_eV, declared_unit, scale_factor)``.

    """
    e = np.asarray(energy, dtype=float)
    u = (unit or "ev").strip().lower()
    if u in ("", "ev", "electronvolt", "electron_volts"):
        return e, "eV", 1.0
    if u in ("kev", "kiloelectronvolt", "kiloelectron_volts"):
        return e * 1000.0, "keV", 1000.0
    raise XAFSDataError(
        "S1", f"{name}: unrecognized energy unit '{unit}' (only eV/keV supported); "
              f"units are never assumed silently")


def _order_energy_axis(scan: RawScan, name: str = "") -> RawScan:
    """Enforce energy-axis monotonicity: accept strictly increasing, reverse strictly decreasing, reject non-monotonic/duplicate.

        Downstream ``np.interp``, ``find_e0_derivative_max``, and FT require strictly
        increasing energy. Reversal flips all channels (``i0``, ``it``, ``ifluor``,
        ``iref``, ``dtime``, ``mu``, ``sigma_mu``, and MCA matrices) in lockstep.
        Non-monotonic or duplicate energies cannot be interpolated uniquely and are
        rejected instead of silently sorted (which would mask acquisition bugs).

    """
    e = np.asarray(scan.energy, dtype=float)
    if e.ndim != 1 or e.size < 2:
        raise XAFSDataError("S1", f"{name}: energy axis needs at least two 1D points")
    if not np.all(np.isfinite(e)):
        raise XAFSDataError("S1", f"{name}: energy axis contains non-finite values")


    for ch_name in ("i0", "it", "ifluor", "iref", "dtime", "mu", "sigma_mu"):
        ch_val = getattr(scan, ch_name, None)
        if ch_val is not None:
            ch_arr = np.asarray(ch_val)
            if ch_arr.ndim != 1 or ch_arr.shape[0] != e.shape[0]:
                raise XAFSDataError(
                    "S1", f"{name}: channel {ch_name} shape {ch_arr.shape} "
                          f"does not match energy axis {e.shape}")
    mca_raw = (scan.meta or {}).get("mca")
    if isinstance(mca_raw, dict):
        for mk in ("channels", "dtime"):
            mv = mca_raw.get(mk)
            if mv is None:
                continue
            mv = np.asarray(mv)
            if mv.ndim != 2 or mv.shape[0] != e.shape[0]:
                raise XAFSDataError(
                    "S1", f"{name}: mca.{mk} shape {mv.shape} does not match energy axis "
                          f"{e.shape}")
    d = np.diff(e)
    if np.all(d > 0):
        return scan
    if not np.all(d < 0):
        raise XAFSDataError(
            "S1", f"{name}: energy axis is non-monotonic or has duplicates; cannot interpolate uniquely; "
                  f"check for unsorted data or duplicate acquisition")
    order = slice(None, None, -1)

    def rev(a):
        return None if a is None else np.asarray(a)[order].copy()

    meta = dict(scan.meta or {})
    meta["energy_axis_reversed"] = True
    mca = meta.get("mca")
    if isinstance(mca, dict):
        mca = dict(mca)
        if mca.get("channels") is not None:
            mca["channels"] = np.asarray(mca["channels"])[order].copy()
        if mca.get("dtime") is not None:
            mca["dtime"] = np.asarray(mca["dtime"])[order].copy()
        meta["mca"] = mca
    return RawScan(energy=e[order].copy(), i0=rev(scan.i0), it=rev(scan.it),
                   ifluor=rev(scan.ifluor), iref=rev(scan.iref),
                   dtime=rev(scan.dtime), mu=rev(scan.mu),
                   sigma_mu=rev(scan.sigma_mu), meta=meta)


# ================================================================

# ================================================================

def read_xdac(path) -> RawScan:
    """Parse XDAC V1.x format (legacy SSRL / NSLS files).

        Layout: 14-line header + separator + numeric table.
        Gotchas: (1) CRLF line endings (handled via ``splitlines``);
                 (2) SRB/SRSS fields may contain ``'15k'`` or ``'0.05k'``;
                 (3) fixed column order: Energy, I0, It, Ir, IntTime.

        Strict rule: once data rows start, any non-blank, non-comment, non-header
        line that fails to parse as floats, changes column count, or contains
        NaN/Inf raises ``XAFSDataError("S1", ...)`` with filename and line number
        rather than being silently skipped.

    """
    path = Path(path)
    lines = path.read_text(encoding="latin-1", errors="replace").splitlines()
    header, rows = {}, []
    for idx, line in enumerate(lines, 1):
        s = line.strip()

        if not s or s.startswith("-") or s.lower().startswith("energy"):
            continue
        tokens = s.split()
        values = [_to_float(t) for t in tokens]

        if all(v is not None for v in values) and len(values) >= 3:

            if rows and len(values) != len(rows[0]):
                raise XAFSDataError("S1", f"{path.name}: row {idx} column count "
                                      f"({len(values)}) differs from first row ({len(rows[0])})")
            if not all(np.isfinite(v) for v in values):
                raise XAFSDataError("S1", f"{path.name}: row {idx} contains NaN/Inf")
            rows.append(values)
            continue

        if "=" in s:
            key, val = s.split("=", 1)
            header[key.strip()] = val.strip()
            continue

        if rows:
            raise XAFSDataError("S1", f"{path.name}: row {idx} cannot be parsed as numeric")


        if len(tokens) >= 2 and not all(v is None for v in values):

            raise XAFSDataError("S1", f"{path.name}: row {idx} cannot be parsed as numeric")

    arr = np.asarray(rows, dtype=float)
    if arr.size == 0:
        raise XAFSDataError("S1", f"{path.name}: no numeric rows parsed")
    if arr.shape[1] < 3:
        raise XAFSDataError("S1", f"{path.name}: only {arr.shape[1]} columns; cannot distinguish I0/It")

    energy = arr[:, 0]
    i0, it = arr[:, 1], arr[:, 2]
    iref = arr[:, 3] if arr.shape[1] >= 4 else None
    dtime = arr[:, 4] if arr.shape[1] >= 5 else None
    assert_channel_roles(i0, it, energy, path.name)

    line2 = lines[1] if len(lines) > 1 else ""
    meta = {
        "format": "XDAC",
        "mode": "trans",
        "path": str(path),
        "n_points": len(energy),
        "beamline": line2.rsplit(" on ", 1)[-1].strip() if " on " in line2 else None,
        "e0_nominal": _to_float(header.get("E0", "")),
        "header": {k: v for k, v in header.items()
                   if k in ("E0", "NUM_REGIONS", "SRB", "SRSS", "Offsets", "Gains")},
        "channels": ["Energy", "I0", "It"] + (["Ir"] if iref is not None else []),
    }
    return RawScan(energy=energy, i0=i0, it=it, iref=iref, dtime=dtime,
                   mu=np.log(i0 / it), meta=meta)


def read_xdi(path) -> RawScan:
    """Parse XDI 1.0 format (modern NSLS-II / APS / ESRF output).

        Layout: ``'#'`` comments + ``'# Column.N: name unit'`` declarations + numeric table.
        Gotcha: column declarations themselves start with ``'#'``, so naively skipping
        all ``'#'`` lines discards the column names.

        Channel-role priority:
            xmu column present   -> mode="given"
            I0 and It present    -> mode="trans"
            I0 and If/FF present -> mode="fluor"

    """
    path = Path(path)
    kv, colmap, colunits, colnames, rows = {}, {}, {}, [], []
    for line_number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("# ").strip()
            if body.startswith("Column.") and ":" in body:
                key, val = body.split(":", 1)
                parts = val.strip().split()
                if parts:
                    cname = parts[0].lower()
                    try:
                        col_idx = int(key.split(".")[1]) - 1
                    except ValueError as exc:
                        raise XAFSDataError(
                            "S1", f"{path.name}: line {line_number} column declaration index "
                                  f"invalid: {key}") from exc
                    if col_idx < 0:
                        raise XAFSDataError(
                            "S1", f"{path.name}: line {line_number} column declaration index "
                                  f"must be >= 1: {key}")
                    if col_idx in colmap.values():
                        raise XAFSDataError(
                            "S1", f"{path.name}: line {line_number} duplicate column index: {key}")
                    colmap[cname] = col_idx
                    colunits[cname] = parts[1] if len(parts) > 1 else None
            elif ":" in body:
                key, val = body.split(":", 1)
                kv[key.strip()] = val.strip()
            elif " " in body:
                cand = body.split()
                if any(c.lower() in ("energy", "xmu") for c in cand):
                    colnames = [c.lower() for c in cand]
            continue
        try:
            row = [float(t) for t in s.split()]
        except ValueError as exc:
            raise XAFSDataError(
                "S1", f"{path.name}: line {line_number} has invalid numeric values") from exc
        width = len(rows[0]) if rows else (max(colmap.values()) + 1
                                         if colmap else len(colnames))
        if width and len(row) != width:
            raise XAFSDataError(
                "S1", f"{path.name}: line {line_number} column count {len(row)} != {width}")
        if not np.all(np.isfinite(row)):
            raise XAFSDataError(
                "S1", f"{path.name}: line {line_number} contains non-finite values")
        rows.append(row)

    arr = np.asarray(rows, dtype=float)
    if arr.size == 0:
        raise XAFSDataError("S1", f"{path.name}: no numeric rows parsed")
    names = colnames or sorted(colmap, key=colmap.get)

    name_pos = {}
    if colmap:
        name_pos.update(colmap)
    else:
        for i, nm in enumerate(names):
            name_pos[nm] = i

    def pick(*candidates):
        for name in candidates:
            if name in name_pos:
                pos = name_pos[name]
                if 0 <= pos < arr.shape[1]:
                    return arr[:, pos]
        return None

    energy = pick("energy")
    if energy is None:
        raise XAFSDataError("S1", f"{path.name}: energy column not found")
    energy, energy_unit, energy_factor = _convert_energy_unit(
        energy, colunits.get("energy"), path.name)





    i0 = pick("i0")
    it = pick("it", "itrans")
    iref = pick("ir", "irefer")
    ifluor = pick("if", "ff", "i1", "ifluor", "fluor", "fluorescence")
    mu_given = pick("xmu", "mu", "mutrans", "mufluor")



    integ = pick("measurement_time", "inttime", "integration_time", "count_time")


    dtime_col = pick("dtime", "deadtime", "dead_time")


    def _numbered(prefix):
        pairs = []
        for nm in name_pos:
            tail = nm[len(prefix):] if nm.startswith(prefix) else ""
            if tail.isdigit():
                pairs.append((int(tail), nm))
        return [nm for _, nm in sorted(pairs)]

    mca_names = _numbered("mca") or _numbered("if")
    mca_channels = dtime_channels = None
    has_xmu_with_mca = False
    if len(mca_names) >= 2:
        mca_channels = np.column_stack([arr[:, name_pos[nm]]
                                        for nm in mca_names if nm in name_pos])
        dt_names = _numbered("dt")
        if len(dt_names) == len(mca_names):
            dtime_channels = np.column_stack([arr[:, name_pos[nm]]
                                              for nm in dt_names if nm in name_pos])
        ifluor = np.sum(mca_channels, axis=1)



        if i0 is not None and mu_given is None:
            mode = "fluor"
            if np.any(i0 <= 0):
                raise XAFSDataError(
                    "S1", f"{path.name}: multi-channel fluorescence incident I0 contains non-positive values")
            if np.any(ifluor <= 0):
                raise XAFSDataError(
                    "S1", f"{path.name}: multi-channel fluorescence sum If contains non-positive values")
            mu = ifluor / i0
        else:
            mode = "given" if mu_given is not None else "fluor"
            mu = mu_given if mu_given is not None else ifluor
            has_xmu_with_mca = mu_given is not None

    if mca_channels is None:
        if mu_given is not None:
            mode, mu = "given", mu_given
        elif i0 is not None and it is not None:
            mode = "trans"
            assert_channel_roles(i0, it, energy, path.name)
            mu = np.log(i0 / it)
        elif i0 is not None and ifluor is not None:
            mode = "fluor"
            if np.any(i0 <= 0):
                raise XAFSDataError("S1", f"{path.name}: fluorescence incident I0 contains non-positive values")
            if np.any(ifluor <= 0):
                raise XAFSDataError("S1", f"{path.name}: fluorescence If contains non-positive values")
            mu = ifluor / i0
        else:
            raise XAFSDataError("S1", f"{path.name}: no xmu and cannot pair I0/It or I0/If")



    dtime = dtime_col if (mode == "fluor" and mca_channels is None) else None

    meta = {
        "format": "XDI",
        "mode": mode,
        "path": str(path),
        "n_points": len(energy),
        "beamline": kv.get("Beamline.name"),
        "sample": kv.get("Sample.name"),
        "element": kv.get("Element.symbol"),
        "e0_nominal": _safe_float(kv.get("Scan.edge_energy")),
        "channels": names,
        "energy_unit": energy_unit,
        "energy_unit_factor": energy_factor,
    }
    plot_hint = str(kv.get("Scan.plot_hint") or "").split("--", 1)[0].strip()
    if plot_hint in ("ln(I0/It)", "ln(It/Ir)"):
        meta["mu_channel_roles"] = plot_hint
    if integ is not None:
        meta["integration_time_s"] = float(np.median(integ))
    if mca_channels is not None:
        meta["mca"] = {
            "channels": mca_channels,
            "dtime": dtime_channels,
            "channel_names": mca_names,
        }

        if not has_xmu_with_mca:
            meta["mode"] = "fluor_multichannel"
        meta["channel_sum_note"] = ("mu is the sum over channels (bad-channel rejection is performed by "
                                    "athena.merge_mca_channels)")
    if mu_given is not None and i0 is not None and it is not None:

        if np.all(i0 > 0) and np.all(it > 0):
            meta["xmu_selfcheck"] = float(
                np.max(np.abs(np.log(i0 / it) - mu_given)))
    return RawScan(energy=energy, i0=i0, it=it, ifluor=ifluor, iref=iref,
                   dtime=dtime, mu=mu, meta=meta)


def read_simple(path) -> RawScan:
    """Parse headerless plain-text spectra.
            2 columns   -> treated as precomputed (E, μ) (checked by median magnitude to guard against I0-as-μ)
            3-4 columns -> treated as (E, I0, It[, Ir]) in transmission mode

    """
    path = Path(path)
    rows, header_names = [], []
    in_numeric = False
    expected_cols = None
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("# ").strip()
            if body and not any(ch.isdigit() for ch in body[:3]):
                cand = body.replace(",", " ").split()
                if len(cand) >= 2:
                    header_names = [c.lower() for c in cand]
            continue
        tokens = s.replace(",", " ").split()
        try:
            vals = [float(t) for t in tokens]
        except ValueError as exc:
            if in_numeric:
                raise XAFSDataError("S1", f"{path.name}: line {line_no} has invalid numeric values") from exc
            if len(tokens) >= 2 and not header_names:
                header_names = [t.lower() for t in tokens]
            continue
        if not np.all(np.isfinite(vals)):
            raise XAFSDataError("S1", f"{path.name}: line {line_no} contains NaN/Inf")
        if expected_cols is None:
            expected_cols = len(vals)
        elif len(vals) != expected_cols:
            raise XAFSDataError("S1", f"{path.name}: line {line_no} column count ({len(vals)}) differs from earlier ({expected_cols})")
        in_numeric = True
        rows.append(vals)

    if not rows:
        raise XAFSDataError("S1", f"{path.name}: no valid numeric rows parsed")
    arr = np.asarray(rows, dtype=float)
    ncol = arr.shape[1] if arr.ndim == 2 else 0
    base = {"path": str(path), "n_points": len(arr), "channels": header_names}

    if ncol == 2:
        mu = arr[:, 1]
        mu_median = float(np.median(mu))


        if not (1e-3 < mu_median < 50.0):
            raise XAFSDataError(
                "S1", f"{path.name}: column-2 median = {mu_median:.4g} does not look like mu(E) "
                      f"(reasonable range about 0.001-50). If this column is raw I0/It intensity, "
                      f"use three columns (E, I0, It) so the program computes mu logarithmically")
        return RawScan(energy=arr[:, 0], mu=mu,
                       meta={**base, "format": "SIMPLE_2COL", "mode": "given"})
    if ncol >= 3 and len(header_names) == ncol:
        e_aliases = {"energy", "e", "en", "e(ev)", "energy(ev)", "e_ev"}
        fluo_aliases = {"i1/i0", "if/i0", "ff/i0", "ifluor/i0", "fluo/i0", "fluo"}
        trans_mu_aliases = {"ln(i0/i1)", "ln(i0/it)", "log(i0/i1)", "log(i0/it)", "mu", "xmu"}
        idx_e = next((i for i, h in enumerate(header_names) if h in e_aliases), None)
        if idx_e is not None:
            energy_col = arr[:, idx_e]
            idx_i0 = next((i for i, h in enumerate(header_names) if h == "i0"), None)
            idx_it = next((i for i, h in enumerate(header_names) if h in {"it", "itrans", "i1"}), None)
            idx_ir = next((i for i, h in enumerate(header_names) if h in {"ir", "iref", "i2"}), None)
            i0_col = arr[:, idx_i0] if idx_i0 is not None else None
            it_col = arr[:, idx_it] if idx_it is not None else None
            ir_col = arr[:, idx_ir] if idx_ir is not None else None
            idx_fluo = next((i for i, h in enumerate(header_names) if h in fluo_aliases), None)
            idx_mu = next((i for i, h in enumerate(header_names) if h in trans_mu_aliases), None)
            if idx_fluo is not None:
                return RawScan(
                    energy=energy_col, i0=i0_col, ifluor=it_col, iref=ir_col,
                    mu=arr[:, idx_fluo],
                    meta={**base, "format": "SIMPLE_NAMED", "mode": "fluo"},
                )
            if idx_mu is not None:
                h_mu = header_names[idx_mu]
                mode_val = "trans" if h_mu.startswith(("ln(", "log(")) else "given"
                return RawScan(
                    energy=energy_col, i0=i0_col, it=it_col, iref=ir_col,
                    mu=arr[:, idx_mu],
                    meta={**base, "format": "SIMPLE_NAMED", "mode": mode_val},
                )
            if i0_col is not None and it_col is not None:
                assert_channel_roles(i0_col, it_col, energy_col, path.name)
                return RawScan(
                    energy=energy_col, i0=i0_col, it=it_col, iref=ir_col,
                    mu=np.log(i0_col / it_col),
                    meta={**base, "format": "SIMPLE_NAMED", "mode": "trans"},
                )
    if ncol >= 3:
        assert_channel_roles(arr[:, 1], arr[:, 2], arr[:, 0], path.name)
        return RawScan(energy=arr[:, 0], i0=arr[:, 1], it=arr[:, 2],
                       iref=arr[:, 3] if ncol > 3 else None,
                       mu=np.log(arr[:, 1] / arr[:, 2]),
                       meta={**base, "format": "SIMPLE_3COL", "mode": "trans"})
    raise XAFSDataError("S1", f"{path.name}: unrecognized column count {ncol}")


# ================================================================

# ================================================================

_PARSERS = {"XDAC": read_xdac, "XDI": read_xdi, "SIMPLE": read_simple}


def split_scan_spec(spec) -> tuple[Path, str | None]:
    """Split a ``file.prj::Group`` specification into ``(Path, group_or_none)`` (preserving Windows drive colons)."""
    s = str(spec)
    if "::" in s:
        left, right = s.rsplit("::", 1)
        lp = Path(left)
        if lp.suffix.lower() == ".prj" and right.strip():
            return lp, right.strip()
    return Path(s), None


def scan_spec_label(spec) -> str:
    """Extract a human-readable label: ``Group`` for ``.prj::Group``, or file stem for plain files."""
    path, group = split_scan_spec(spec)
    return group if group is not None else path.stem


def scan_spec_stem(spec) -> str:
    """Generate a safe filename prefix: ``prjstem__Group`` for ``.prj::Group``, or ``stem`` for plain files."""
    import re

    path, group = split_scan_spec(spec)
    if group is None:
        return path.stem
    safe_g = re.sub(r"[^\w.-]+", "_", group).strip("_") or "group"
    return f"{path.stem}__{safe_g}"


def _resolve_prj_scan(doc: dict, file_path: Path, group: str | None) -> tuple[RawScan, str]:
    scans = list(doc.get("scans") or [])
    if not scans:
        raise XAFSConfigError("S1", f"{file_path.name}: no valid scans parsed from .prj")
    avail = [
        str((s.meta or {}).get("label") or (s.meta or {}).get("tag") or f"scan_{i}")
        for i, s in enumerate(scans)
    ]
    if group is None:
        if len(scans) == 1:
            return scans[0], avail[0]
        raise XAFSConfigError(
            "S1",
            f"{file_path.name} contains {len(scans)} scans; use '{file_path.name}::<group>' "
            f"or --prj-group to select one: {avail}",
        )
    want = str(group).strip()
    norm = lambda s: " ".join(str(s).replace("_", " ").split()).lower()
    for idx, sc in enumerate(scans):
        meta = sc.meta or {}
        if want in (str(meta.get("label") or ""), str(meta.get("tag") or "")):
            return sc, avail[idx]
    want_n = norm(want)
    for idx, sc in enumerate(scans):
        meta = sc.meta or {}
        if want_n in (norm(meta.get("label") or ""), norm(meta.get("tag") or "")):
            return sc, avail[idx]
    raise XAFSConfigError("S1", f"{file_path.name}: group {group!r} not found; available groups: {avail}")


def read_scan(path, *, prj_group: str | None = None,
              apply_eshift: bool = False) -> RawScan:
    """Dispatch parsing by detected format and return a ``RawScan``; natively supports Athena ``file.prj::Group``."""
    file_path, spec_group = split_scan_spec(path)
    if file_path.suffix.lower() == ".prj":
        doc = read_prj(file_path, as_scans=True, apply_eshift=apply_eshift)
        scan, chosen = _resolve_prj_scan(doc, file_path, spec_group or prj_group)
        scan.meta = dict(scan.meta or {})
        scan.meta["path"] = str(file_path)
        scan.meta["prj_group"] = chosen
        scan.meta.setdefault("mode", "given")
        scan.meta.setdefault(
            "format_detected",
            str((doc.get("meta") or {}).get("source_format") or "PRJ"),
        )
        return _order_energy_axis(scan, f"{file_path.name}::{chosen}")
    fmt = sniff_format(file_path)
    scan = _PARSERS[fmt](file_path)
    scan.meta.setdefault("format_detected", fmt)
    return _order_energy_axis(scan, file_path.name)


def read_scans(paths, *, prj_group: str | None = None,
               apply_eshift: bool = False) -> list:
    """Read multiple scan specifications; a single path returns a 1-element list."""
    return [read_scan(p, prj_group=prj_group, apply_eshift=apply_eshift)
            for p in paths]


# ================================================================

# ================================================================

def write_columns(path, header: str, columns, column_names) -> Path:
    """Write a multi-column ASCII table.

        Args:
            columns: Iterable of equal-length 1-D ndarrays.
            column_names: Header column names.

    """
    path = Path(path)
    arrays = [np.asarray(c, dtype=float) for c in columns]
    if not arrays:
        raise XAFSConfigError("write", f"{path.name}: no columns to write")
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise XAFSConfigError("write", f"{path.name}: column lengths differ")

    return xafs_writer.write_columns(path, header, column_names, arrays)


def write_wide_csv(path, index, index_name: str, series: dict) -> Path:
    """Write a wide-format CSV (one independent-variable column plus one column per spectrum) ready for Origin import.

        ``series`` maps column labels to arrays, e.g., ``{"scan1": arr1, "merge": arr2}``.

    """

    return xafs_writer.write_wide_csv(path, index, index_name, series)


def write_json(path, payload) -> Path:
    """Persist stage state to JSON for checkpointing and reproducibility.

        Serialization, atomic writes, and overwrite protection are delegated to
        ``xafs_writer`` (Rule 5).

    """
    return xafs_writer.safe_write_json(path, payload,
                                       default=xafs_writer.json_default)


# ================================================================

# ================================================================

_PRJ_SCAN_FIELDS = ("energy", "i0", "it", "ifluor", "iref", "dtime",
                    "mu", "sigma_mu")


def _prj_default(obj):
    """JSON serializer for the gzip-JSON project container, converting numpy arrays, ``Path``, and dataclasses."""
    import dataclasses

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: v for k, v in dataclasses.asdict(obj).items()}
    raise TypeError(f"Cannot serialize {type(obj)}")


def write_prj(path, payload, protect: bool = True) -> Path:
    """Write a gzip-compressed JSON project container (``.prj``).

        Container schema::

            {"xafs_prj": 1, "scans": [...], "standards": {...}, "meta": {...}}

        ``payload`` may be any JSON-serializable dict; ``RawScan`` dataclasses in
        ``scans`` are expanded automatically. Compression keeps project files small
        (typically ~70 KB JSON -> ~18 KB gzip for three 1000-point scans).
        Note: this is the pipeline's internal container, not Athena/Demeter's native
        Perl ``.prj`` format.

        Backs up existing targets via ``xafs_writer._prepare`` and atomically
        replaces via a temp file and ``os.replace``.

    """
    import gzip

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(payload, dict):
        raise XAFSConfigError("prj", "write_prj payload must be a dictionary")
    xafs_writer._prepare(path, protect=protect)
    doc = {"xafs_prj": 1}
    doc.update(payload)
    raw = json.dumps(doc, ensure_ascii=False, default=_prj_default,
                     separators=(",", ":")).encode("utf-8")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with gzip.open(tmp, "wb") as fh:
            fh.write(raw)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return path


def _athena_split_top(text: str) -> list[str]:
    """Split a Perl list on top-level commas while skipping quoted strings and nested ``{}`` / ``[]`` / ``()``."""
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    quote = None
    esc = False
    for ch in text:
        if quote:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf).strip())
    return out


def _athena_unquote(token: str) -> str:
    """Strip Perl single/double quotes and unescape minimal sequences; return non-string tokens unchanged."""
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        quote = token[0]
        body = token[1:-1]
        return body.replace("\\" + quote, quote).replace("\\\\", "\\")
    return token


def _athena_balanced(text: str, start: int) -> str | None:
    """Extract balanced parenthesized content starting at the opening parenthesis of ``@args = (`` or ``@x = (``."""
    depth = 0
    quote = None
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    return None


def _athena_args(block: str) -> dict:
    """Parse ``@args = (key, value, ...)`` keeping nested structures intact as string values."""
    import re

    match = re.search(r"@args\s*=\s*\(", block)
    if match is None:
        return {}
    body = _athena_balanced(block, match.end() - 1)
    if body is None:
        return {}
    tokens = _athena_split_top(body)
    args: dict = {}
    for i in range(0, len(tokens) - 1, 2):
        args[_athena_unquote(tokens[i])] = _athena_unquote(tokens[i + 1])
    return args


def _athena_array(block: str, name: str):
    """Parse an ``@x = (...)`` floating-point array; return ``None`` if absent and mark bad tokens as NaN."""
    import re

    match = re.search(r"@" + re.escape(name) + r"\s*=\s*\(", block)
    if match is None:
        return None
    body = _athena_balanced(block, match.end() - 1)
    if body is None:
        return None
    values = []
    for token in _athena_split_top(body):
        try:
            values.append(float(_athena_unquote(token)))
        except ValueError:
            values.append(np.nan)
    if not values:
        return None
    return np.asarray(values, dtype=float)


def read_athena_perl_prj(path_or_text, as_scans: bool = False,
                         include_derived: bool = False,
                         apply_eshift: bool = False) -> dict:
    """B16-1: Read-only parser for native Athena Perl ``.prj`` project files.

        A file is recognized as a valid Athena project iff it contains ``@args =``
        and at least one non-empty ``@x =`` / ``@y =`` array pair; otherwise raises
        ``XAFSConfigError`` (protecting test #50 against arbitrary ``$VAR1`` Perl snippets).

        Records are delimited by leading ``[record]`` lines (often followed by
        ``# create`` comments). Per record:
          - Even/odd indices in ``@args`` form key/value pairs (nested ``{}``/``[]`` skipped);
          - Missing ``label`` falls back to ``tag`` / ``old_group``;
          - Reference-derived records (stripped ``label`` starting with ``Ref `` or
            ``tag`` starting with ``d_Ref_``) and merge records (``is_merge not in {"", "0"}``)
            are filtered out by default;
          - When ``ln=1`` and equal-length non-zero ``@i0`` / ``@signal`` arrays exist,
            reconstructs μ = ln(I0 / I_signal) (measured Ref ``@y`` values are negative);
            otherwise uses ``@y`` directly.

    """
    import gzip
    import re

    if isinstance(path_or_text, bytes):
        blob = path_or_text
        source = "<bytes>"
    elif isinstance(path_or_text, Path):
        if not path_or_text.is_file():
            raise XAFSConfigError("prj", f"Project file does not exist: {path_or_text}")
        blob = path_or_text.read_bytes()
        source = str(path_or_text)
    elif isinstance(path_or_text, str):
        if "\n" in path_or_text or "\r" in path_or_text:
            blob = path_or_text.encode("utf-8")
            source = "<text>"
        else:
            p = Path(path_or_text)
            if p.is_file():
                blob = p.read_bytes()
                source = str(p)
            else:
                blob = path_or_text.encode("utf-8")
                source = "<text>"
    else:
        raise XAFSConfigError(
            "prj", f"read_athena_perl_prj does not support {type(path_or_text)}")
    if blob[:2] == b"\x1f\x8b":
        try:
            blob = gzip.decompress(blob)
        except OSError as exc:
            raise XAFSConfigError("prj", f"{source}: gzip decompression failed: {exc}")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        text = blob.decode("latin-1")

    if not (re.search(r"@args\s*=", text)
            and re.search(r"@x\s*=", text)
            and re.search(r"@y\s*=", text)):
        raise XAFSConfigError(
            "prj", f"{source}: Perl text detected but @args/@x/@y scan records are missing; "
                   f"not a recognizable native Athena project (format guessing refused)")

    blocks = re.split(r"(?m)^\[record\].*$", text)
    records = []
    for idx, block in enumerate(blocks):
        if "@args" not in block:
            continue
        args = _athena_args(block)
        x = _athena_array(block, "x")
        y = _athena_array(block, "y")
        if x is None or y is None or x.size == 0 or y.size == 0:
            continue
        label = str(args.get("label") or args.get("tag")
                    or args.get("old_group") or f"record_{idx}")
        tag = str(args.get("tag", ""))
        is_ref = (label.strip().startswith("Ref ")
                  or tag.startswith("d_Ref_"))
        is_merge = str(args.get("is_merge", "")) not in ("", "0")
        records.append({"index": idx, "block": block, "args": args,
                        "x": x, "y": y, "label": label,
                        "is_ref": is_ref, "is_merge": is_merge})

    if not records:
        raise XAFSConfigError(
            "prj", f"{source}: @args/@x/@y markers exist but no non-empty scan records")

    scans = []
    for rec in records:
        if not include_derived and (rec["is_ref"] or rec["is_merge"]):
            continue
        args = rec["args"]
        x, y = rec["x"], rec["y"]
        if x.size != y.size:
            raise XAFSConfigError(
                "prj", f"{source}: record {rec['label']!r} @x/@y lengths "
                       f"differ ({x.size} vs {y.size})")
        i0 = _athena_array(rec["block"], "i0")
        signal = _athena_array(rec["block"], "signal")
        if i0 is not None and i0.size != x.size:
            i0 = None
        if signal is not None and signal.size != x.size:
            signal = None
        mu = y
        computed_trans = False
        if (i0 is not None and signal is not None
                and np.any(i0 != 0) and np.any(signal != 0)
                and str(args.get("ln", "1")) == "1"
                and str(args.get("is_nor", "0")) != "1"):
            ratio = np.divide(i0, signal,
                              out=np.full_like(i0, np.nan),
                              where=signal != 0)
            if np.all(np.isfinite(ratio)) and np.all(ratio > 0):
                mu = np.log(ratio)
                computed_trans = True
        ln_flag = str(args.get("ln", ""))
        is_nor_flag = str(args.get("is_nor", "0"))
        if computed_trans:
            mode_val = "trans"
            it_arr, if_arr = signal, None
        elif ln_flag == "0" and signal is not None and is_nor_flag != "1":
            mode_val = "fluor"
            it_arr, if_arr = None, signal
        else:
            mode_val = "given"
            it_arr, if_arr = signal, None
        e0_value = args.get("bkg_e0")
        try:
            e0_float = float(e0_value) if e0_value is not None else None
        except (TypeError, ValueError):
            e0_float = None
        try:
            eshift_float = float(args["bkg_eshift"]) if args.get("bkg_eshift") is not None else 0.0
        except (TypeError, ValueError):
            eshift_float = 0.0
        if not np.isfinite(eshift_float):
            eshift_float = 0.0
        athena_bkg = {}
        for bk_key in ("bkg_rbkg", "bkg_pre1", "bkg_pre2", "bkg_nor1", "bkg_nor2", "bkg_spl1", "bkg_spl2"):
            if args.get(bk_key) is not None:
                try:
                    athena_bkg[bk_key.removeprefix("bkg_")] = float(args[bk_key])
                except (TypeError, ValueError):
                    pass
        x_out = (x + eshift_float) if (apply_eshift and eshift_float != 0.0) else x
        meta = {
            "format_detected": "athena_perl",
            "source_format": "athena_perl",
            "mode": mode_val,
            "label": rec["label"],
            "tag": str(args.get("tag", "")),
            "absorber": str(args.get("bkg_z", "")),
            "e0": e0_float,
            "eshift": eshift_float,
            "eshift_applied": bool(apply_eshift),
            "athena_bkg": athena_bkg,
            "is_merge": str(args.get("is_merge", "")),
            "is_nor": str(args.get("is_nor", "")),
            "ln": str(args.get("ln", "")),
            "source": str(args.get("source", "")),
            "record_index": rec["index"],
        }
        if abs(eshift_float) > 1e-3 and not apply_eshift:
            meta["eshift_unapplied_warning"] = (
                f"Athena .prj records energy-shift calibration bkg_eshift={eshift_float:+.3f} eV; "
                f"raw energy is kept unshifted by default (pass apply_eshift=True to apply Athena alignment)"
            )
        scans.append(RawScan(energy=x_out, i0=i0, it=it_arr, ifluor=if_arr, mu=mu, meta=meta))

    doc = {
        "xafs_prj": "athena_perl_v1",
        "scans": ([_prj_default(s) for s in scans] if not as_scans else scans),
        "standards": {},
        "meta": {"source_format": "athena_perl",
                 "n_records": len(records),
                 "n_scans": len(scans),
                 "source": source},
    }
    return doc


def read_prj(path, as_scans: bool = False,
             include_derived: bool = False,
             apply_eshift: bool = False) -> dict:
    """Read a ``.prj`` project container, supporting uncompressed JSON and native Athena Perl text.

        Preserves the B9-3 contract for JSON. Non-JSON text is dispatched to
        ``read_athena_perl_prj`` only when it contains ``@args =``, ``@x =``,
        ``@y =``, and at least one non-empty scan; otherwise raises ``XAFSConfigError``
        (protecting test #50).

    """
    import gzip

    path = Path(path)
    if not path.is_file():
        raise XAFSConfigError("prj", f"Project file does not exist: {path}")
    blob = path.read_bytes()
    if blob[:2] == b"\x1f\x8b":
        try:
            blob = gzip.decompress(blob)
        except OSError as exc:
            raise XAFSConfigError("prj", f"{path.name}: gzip decompression failed: {exc}")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        text = blob.decode("latin-1")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        import re
        if (re.search(r"@args\s*=", text)
                and re.search(r"@x\s*=", text)
                and re.search(r"@y\s*=", text)):
            return read_athena_perl_prj(
                text, as_scans=as_scans, include_derived=include_derived,
                apply_eshift=apply_eshift)
        raise XAFSConfigError(
            "prj", f"{path.name}: not valid JSON ({exc.msg}) and not a file containing "
                   f"@args/@x/@y scan records of a native Athena project."
                   f"For other Perl serialization, export as text/JSON from Athena first")
    if not isinstance(doc, dict) or doc.get("xafs_prj") is None:
        raise XAFSConfigError(
            "prj", f"{path.name}: missing xafs_prj version marker; format guessing refused")
    if as_scans and isinstance(doc.get("scans"), list):
        scans = []
        for item in doc["scans"]:
            if not isinstance(item, dict) or "energy" not in item:
                continue
            kwargs = {}
            for key in _PRJ_SCAN_FIELDS:
                if item.get(key) is not None:
                    kwargs[key] = np.asarray(item[key], dtype=float)
            kwargs["meta"] = dict(item.get("meta") or {})
            scans.append(RawScan(**kwargs))
        doc["scans"] = scans
    return doc


# ================================================================

# ================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        target = sys.argv[1]
    else:
        target = (Path(__file__).resolve().parents[3] / "data" / "tutorial_data" /
                  "02_Fe_standards" / "Fe_lepidocrocite.000")
    scan = read_scan(target)
    print(f"File      : {Path(target).name}")
    print(f"Format    : {scan.meta['format_detected']}  mode={scan.meta['mode']}")
    print(f"Points    : {len(scan)}")
    print(f"Energy    : {scan.energy.min():.1f} - {scan.energy.max():.1f} eV")
    print(f"mu range  : {scan.mu.min():.4f} - {scan.mu.max():.4f}")
