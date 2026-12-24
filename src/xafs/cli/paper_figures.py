# -*- coding: utf-8 -*-
r"""paper_figures.py - Generic publication-figure generator for XAFS analysis.
===========================================================================
Standardizes the main manuscript figure and CN fit table without hardcoding any
absorber element, edge, shell, or fitting model. All element names, shell labels,
and guide positions are supplied by the caller; this module handles processing,
model reconstruction, and layout.

Main figure layout (6 panels when a fit is supplied):

    (a) Normalized XANES
    (b) k^n chi(k)
    (c) |FT(k^n chi(k))|
    (d) R-space data vs. fit
    (e) k-space data vs. fit
    (f) CN fit table

Without a fit, degrades to a single row of 3 panels (a)-(c).

Design boundaries
-----------------
- **No refitting**: S7 results must already exist (``FitResult`` or fit JSON).
  Panels (d) and (e) reconstruct the model solely from existing parameters for
  verification and produce no new physical claims.
- **No modification of S0^2 / E0 / fit window**: values are read verbatim; no
  cosmetic parameter adjustments are performed.
- **No guessed shell assignments**: |FT| guides are supplied via ``ft_guides``;
  R-space fit guides derive from ``fit.paths`` and are explicitly labeled as
  uncorrected for phase shift.
- **Tiered CN table**: formal, diagnostic, upper-limit, and sigma^2-at-bound
  rows are distinguished to prevent reporting diagnostic CNs as formal values.

Library usage
-------------
>>> import paper_figures as pf
>>> out = pf.make_paper_figure(
...     sample="sample_mu.dat",
...     absorber="M",
...     refs=[("Reference", "ref_mu.dat")],
...     ft_guides=[pf.FTGuide("M-O", 1.66), pf.FTGuide("M-M", 2.58)],
...     fit="sample_fit.json",
... )
>>> out["figure"]
PosixPath('.../sample_paper.png')

CLI usage
---------
python paper_figures.py --sample sample_mu.dat --absorber M --edge K \
    --ref "Reference=ref_mu.dat" \
    --kmin 3 --kmax 12 --kweight 3 --rbkg 1.3 \
    --guide "M-O=1.66" --guide "M-M=2.58" --guide "M-Ce=2.70..3.30" \
    --fit-json sample_fit.json \
    --out paper_out

Fit JSON compatibility
----------------------
Prefers S7 output schema from ``run_xafs.py`` / ``xafs_report.py`` (``fit.paths``
+ ``path_files`` + ``cn_status`` + ``cn_systematics``), and also accepts outputs
of ``fit_result_to_json(...)``. Missing fields affect only their corresponding
panels without fabricating numbers.

Structure / CIF provenance
--------------------------
Fit JSON may include a top-level ``"structure"`` field; otherwise construct it
with ``structure_provenance(...)`` and pass via ``make_paper_figure(..., structure=...)``
or CLI ``--structure-json``. Provenance affects only disclosure text in captions,
CN tables, CSVs, and fit JSON—never fitting or numerical decisions. When no CIF
is used, pass ``cif=None`` to record ``CIF: none (no CIF used)`` explicitly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

import result_qualification
import xafs_writer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
import xafs  # noqa: E402,F401
from xafs.paths import REPO_ROOT as ROOT  # noqa: E402

import artemis          # noqa: E402
import athena           # noqa: E402
import xafs_pipeline    # noqa: E402
from absorber import get_absorber  # noqa: E402
from xafs_core import FitResult, PipelineResult  # noqa: E402
from cn_disclosure import (  # noqa: E402
    DELTA_E0_COMFORT_EV, check_fit_payload, cif_status,
    delta_e0_warnings)


for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SERIES_COLORS = ("#c0392b", "#2c7fb8", "#4daf4a", "#984ea3",
                 "#ff7f00", "#8d6e3a", "#17becf", "#bcbd22")
FIT_COLOR = "#d62728"
DATA_COLOR = "#111111"


# ================================================================

# ================================================================

@dataclass(frozen=True)
class FTGuide:
    """Single vertical guide line or range indicator for the |FT| panel.

        Parameters
        ----------
        label : str
            Annotation text, e.g., ``"M-O"``.
        x : float
            Guide position (Å), or range start.
        x_end : float | None
            If given, draws a double-headed range arrow ``[x, x_end]``; otherwise a single line.
        text_y : float | None
            Vertical text position (same units as |FT|); automatically placed above the peak if None.
    """
    label: str
    x: float
    x_end: float | None = None
    text_y: float | None = None


def parse_guide(text: str) -> FTGuide:
    """Parse CLI guide specification ``LABEL=X`` or ``LABEL=X..Y``."""
    label, sep, value = text.partition("=")
    label = label.strip()
    value = value.strip()
    if not sep or not label or not value:
        raise ValueError(f"Marker format must be LABEL=X or LABEL=X..Y; received: {text!r}")
    if ".." in value:
        lo_text, hi_text = value.split("..", 1)
        lo, hi = float(lo_text), float(hi_text)
        if lo > hi:
            lo, hi = hi, lo
        return FTGuide(label, lo, hi)
    return FTGuide(label, float(value))


def _coerce_guides(guides: Iterable[Any] | None) -> list[FTGuide]:
    out: list[FTGuide] = []
    for item in guides or ():
        if isinstance(item, FTGuide):
            out.append(item)
        elif isinstance(item, str):
            out.append(parse_guide(item))
        elif isinstance(item, dict):
            out.append(FTGuide(
                label=str(item.get("label", "")),
                x=float(item["x"]),
                x_end=(None if item.get("x_end") is None
                       else float(item["x_end"])),
                text_y=(None if item.get("text_y") is None
                        else float(item["text_y"])),
            ))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            out.append(FTGuide(str(item[0]), float(item[1]),
                               None if len(item) < 3 else float(item[2])))
        else:
            raise TypeError(f"Unrecognized marker: {item!r}")
    return [g for g in out if g.label]


def _fmt_pm(value: Any, err: Any, nd: int = 2,
            fixed_text: str | None = "fixed") -> str:
    """Format ``value ± err``; optionally mark as fixed when ``err`` is None."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if err is None:
        return f"{v:.{nd}f}" + (f" ({fixed_text})" if fixed_text else "")
    try:
        e = float(err)
    except (TypeError, ValueError):
        return f"{v:.{nd}f}"
    return f"{v:.{nd}f} ± {e:.{nd}f}"


def _fmt_float(value: Any, nd: int = 3) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return str(value)


def _style() -> None:
    """Apply publication styling: sans-serif typography, inward ticks on all four sides, and bold spines."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 1.4,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "font.size": 11,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })


def _panel_title(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=12,
                 fontweight="bold", pad=8)


def _tidy_axis(ax) -> None:
    ax.tick_params(which="major", length=5, width=1.2)
    ax.tick_params(which="minor", length=2.5, width=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)


def _clean_stem(text: str) -> str:
    return (str(text).replace("$", "").replace("/", "-")
            .replace("\\", "-").replace("@", "_at_").replace(" ", "_"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(v) for v in value]


def _short_path(value: str | Path) -> str:
    p = Path(str(value))
    parent = p.parent.name
    return f"{parent}/{p.name}" if parent and parent not in (".", "/") else p.name


def _normalize_structure(raw: Any, base: Path) -> dict:
    """Normalize structure/CIF provenance into displayable and serializable fields.

        Accepts input from ``fit_result_to_json(..., structure=...)`` or
        ``structure_provenance(...)``. Performs field aliasing, relative-path resolution,
        and SHA-256 completion only; missing fields remain explicitly marked ``"not stated"``.
    """
    if raw is None:
        return {}
    if isinstance(raw, str):
        return {"description": raw}
    if not isinstance(raw, dict):
        return {"description": str(raw)}

    s = dict(raw)
    src = s.get("source")
    if isinstance(src, dict):
        s.setdefault("source_type", src.get("type"))
        s.setdefault("source_ref", src.get("ref"))
        s.setdefault("provenance_status", src.get("status"))

    aliases = {
        "type": "source_type",
        "ref": "source_ref",
        "structure_type": "source_type",
        "structure_ref": "source_ref",
        "cif_path": "cif",
        "cif_file": "cif",
        "source_cif": "cif",
        "source_cif_sha256": "cif_sha256",
        "motif": "phase_id",
        "phase": "phase_id",
    }
    for old, new in aliases.items():
        if new not in s and s.get(old) not in (None, ""):
            s[new] = s[old]

    cif_declared = bool(s.get("cif_declared") or s.get("_cif_declared")) or any(
        k in s for k in (
            "cif", "cif_path", "cif_file", "source_cif",
            "cif_sha256", "source_cif_sha256"))
    s.pop("_cif_declared", None)
    s["cif_declared"] = cif_declared

    cif = s.get("cif")
    if cif not in (None, "") and str(cif).strip().lower() not in (
            "none", "null", "n/a", "na", "no"):
        p = Path(str(cif))
        if not p.is_absolute():
            q = base / p
            if q.is_file():
                p = q
        s["cif"] = str(p)
        if not s.get("cif_sha256") and p.is_file():
            s["cif_sha256"] = _sha256_file(p)
    else:
        s.pop("cif", None)

    s["feff_inputs"] = _as_list(
        s.get("feff_inputs") or s.get("feff_input"))
    if s.get("feff_inputs_sha256") and not s.get("feff_input_sha256"):
        s["feff_input_sha256"] = s["feff_inputs_sha256"]
    feff_sha = _as_list(s.get("feff_input_sha256"))
    resolved: list[str] = []
    for i, item in enumerate(s["feff_inputs"]):
        p = Path(item)
        if not p.is_absolute():
            q = base / p
            if q.is_file():
                p = q
        resolved.append(str(p))
        if i >= len(feff_sha):
            feff_sha.append(_sha256_file(p) if p.is_file() else "")
        elif not feff_sha[i] and p.is_file():
            feff_sha[i] = _sha256_file(p)
    s["feff_inputs"] = resolved
    s["feff_input_sha256"] = feff_sha

    if not s.get("model_level"):
        if s.get("cif"):
            s["model_level"] = "crystal_cif"
        elif str(s.get("source_type") or "").lower() in (
                "constructed", "constructed_cluster", "cluster"):
            s["model_level"] = "cluster"
    return s


def structure_provenance(
    *,
    source_type: str | None = None,
    source_ref: str | None = None,
    short_label: str | None = None,
    phase_id: str | None = None,
    model_level: str | None = None,
    absorber_site: str | None = None,
    provenance_status: str | None = None,
    description: str | None = None,
    cif: str | Path | None = None,
    cif_sha256: str | None = None,
    feff_inputs: Sequence[str | Path] = (),
    base: str | Path | None = None,
) -> dict:
    """Build structure/CIF provenance metadata and auto-fill SHA-256 hashes for CIF/FEFF inputs.

        Passing ``cif=None`` explicitly records that no CIF was used rather than implying an
        omission. Metadata are strictly descriptive and never affect fitting or numerical checks.
    """
    raw = {
        "source_type": source_type,
        "source_ref": source_ref,
        "short_label": short_label,
        "phase_id": phase_id,
        "model_level": model_level,
        "absorber_site": absorber_site,
        "provenance_status": provenance_status,
        "description": description,
        "cif": cif,
        "cif_sha256": cif_sha256,
        "feff_inputs": list(feff_inputs or ()),
    }
    raw = {k: v for k, v in raw.items()
           if v not in (None, "", [], ()) or k == "cif"}
    return _normalize_structure(raw, Path(base) if base else Path.cwd())


# ================================================================

# ================================================================

@dataclass
class FitData:
    """Fit summary decoupled from any specific fitting implementation."""
    paths: list[dict]
    path_files: list[str]
    s02: float
    delta_e0: float
    delta_e0_err: float | None
    r_factor: float
    kmin: float
    kmax: float
    kweight: int
    rmin: float
    rmax: float
    n_independent: float | None = None
    n_variables: int | None = None
    cn_status: str | None = None
    cn_systematics: dict | None = None
    diagnostic_only: bool = False
    flags: dict = field(default_factory=dict)
    structure: dict = field(default_factory=dict)
    qualification: dict = field(default_factory=dict)
    weights_mode: bool = False
    weights_claim_allowed: bool = False


def _path_to_dict(p, sf=None) -> dict:
    """Convert a ``PathFit`` entry from ``FitResult.paths`` into a JSON-compatible dict."""
    def _sc(val):
        return artemis.nidp_scaled_error(val, sf)

    rec = {
        "label": p.label,
        "scatterer": str(getattr(p, "scatterer", "") or ""),
        "reff": p.reff,
        "N": p.degeneracy,
        "N_err": _sc(p.n_err),
        "N_err_grid": p.n_err,
        "R": p.r,
        "R_err": _sc(p.delta_r_err),
        "R_err_grid": p.delta_r_err,
        "sigma2": p.sigma2,
        "sigma2_err": _sc(p.sigma2_err),
        "sigma2_err_grid": p.sigma2_err,
        "sigma2_at_bound": p.sigma2_at_bound,
    }
    if getattr(p, "c3", None) is not None:
        rec["c3"] = p.c3
    if getattr(p, "c4", None) is not None:
        rec["c4"] = p.c4
    return rec


def fit_result_to_json(
    fit: FitResult,
    path_files: Sequence[str | Path],
    *,
    sample: str = "",
    cn_status: str | None = None,
    cn_systematics: dict | None = None,
    diagnostic_only: bool | None = None,
    flags: dict | None = None,
    notes: dict[str, str] | None = None,
    structure: dict | None = None,
    qualification: dict | None = None,
) -> dict:
    """Serialize a ``FitResult`` into ``run_xafs``-style fit JSON.

        Leaves all fitted values unchanged while writing path files, N/R/sigma^2, S0^2,
        Delta E0, and R-factor into reproducible JSON for downstream figures and reports.
        Missing ``structure`` metadata are recorded as ``"not stated"`` without fabricating a CIF.
    """
    if len(path_files) < len(fit.paths):
        raise ValueError(
            f"Insufficient path_files: {len(path_files)} < paths {len(fit.paths)}")
    notes = notes or {}
    sf = getattr(fit, "nidp_scale_factor", None)
    paths = []
    for p in fit.paths:
        rec = _path_to_dict(p, sf=sf)
        rec["path_file"] = str(path_files[len(paths)])
        if p.label in notes:
            rec["note"] = str(notes[p.label])
        if p.n_err is None:
            rec["n_status"] = "fixed"
        paths.append(rec)
    kweights = list(getattr(fit, "kweights", None) or (2,))
    flags_out = dict(flags or {})
    if abs(float(fit.delta_e0)) > DELTA_E0_COMFORT_EV:
        flags_out.setdefault("large_delta_e0", True)
        flags_out.setdefault(
            "delta_e0_advisory",
            f"|Delta E0| = {abs(fit.delta_e0):.2f} eV > "
            f"{DELTA_E0_COMFORT_EV:.0f} eV; check the FEFF path energy zero, "
            "experimental E0 convention, and model completeness; do not "
            "report it as an absorption-edge shift without independent "
            "XANES evidence.")
    return {
        "sample": sample,
        "mode": "paper",
        "status": "diagnostic" if diagnostic_only else "fit",
        "fit": {
            "error_convention": "ifeffit_nidp_scaled",
            "nidp_scale_factor": sf,
            "optimizer_success": getattr(fit, "optimizer_success", None),
            "optimizer_status": getattr(fit, "optimizer_status", None),
            "optimizer_message": str(getattr(fit, "optimizer_message", "") or ""),
            "optimizer_nfev": getattr(fit, "optimizer_nfev", None),
            "delta_e0": fit.delta_e0,
            "delta_e0_err": artemis.nidp_scaled_error(fit.delta_e0_err, sf),
            "delta_e0_err_grid": fit.delta_e0_err,
            "r_factor": fit.r_factor,
            "n_independent": fit.n_independent,
            "n_variables": fit.n_variables,
            "rmin": fit.rmin,
            "rmax": fit.rmax,
            "kmin": fit.kmin,
            "kmax": fit.kmax,
            "s02": fit.s02,
            "kweights": kweights,
            "paths": paths,
        },
        "path_files": [str(p) for p in path_files[:len(fit.paths)]],
        "cn_status": cn_status or ("diagnostic_only" if diagnostic_only
                                   else "not_stated"),
        "diagnostic_only": bool(diagnostic_only),
        "qualification": dict(qualification or {}),
        "cn_systematics": cn_systematics or {},
        "flags": flags_out,
        "structure": (_normalize_structure(structure, Path.cwd())
                      if structure else {}),
    }


def _resolve_path_file(raw: str | Path, base: Path) -> Path:
    p = Path(raw)
    if p.is_file():
        return p
    if not p.is_absolute():
        q = (base / p)
        if q.is_file():
            return q
    q = base / p.name
    if q.is_file():
        return q
    hits = list(base.rglob(p.name))
    if hits:
        return hits[0]
    raise FileNotFoundError(
        f"FEFF path file {raw!r} not found (base directory {base}); "
        "fit JSON must include path_files, or path_files must be relative")


def _infer_structure(payload: dict, f: dict) -> dict:
    """Infer structure provenance from standard S7 fields by mapping only (never guesses a CIF)."""
    out: dict = {}
    motif = payload.get("motif") or f.get("motif")
    if isinstance(motif, dict):
        out["phase_id"] = motif.get("id")
        src = motif.get("source") or {}
        if isinstance(src, dict):
            out["source_type"] = src.get("type")
            out["source_ref"] = src.get("ref")
        out["model_level"] = motif.get("model_level")
        out["absorber_site"] = motif.get("absorber_site")
    elif isinstance(motif, str):
        out["phase_id"] = motif
        out["source_type"] = "motif"
        out["source_ref"] = f"motif {motif}; provenance not stated"

    for key in ("phase_id", "phase_source", "source_type", "source_ref",
                "source_cif_sha256", "cif", "cif_sha256", "model_level",
                "absorber_site", "provenance_status"):
        if key in out:
            continue
        val = payload.get(key)
        if val is None:
            val = f.get(key)
        if val not in (None, ""):
            out[key] = val
    return out


def load_fit(
    source: FitResult | dict | str | Path | None,
    *,
    path_files: Sequence[str | Path] | None = None,
    fit_kweight: int | None = None,
    structure: dict | None = None,
) -> FitData | None:
    """Load a fit JSON path, dict, or ``FitResult`` into a unified ``FitData`` object."""
    if source is None:
        return None

    base = Path.cwd()
    payload: dict
    if isinstance(source, FitResult):
        if not path_files:
            raise ValueError("When passing FitResult, path_files (FEFF path files) must also be supplied")
        payload = fit_result_to_json(source, path_files, structure=structure)
        payload["path_files"] = [str(p) for p in path_files]
    elif isinstance(source, (str, Path)):
        p = Path(source)
        base = p.resolve().parent
        payload = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(source, dict):
        payload = dict(source)
        if path_files:
            payload["path_files"] = [str(p) for p in path_files]
    else:
        raise TypeError(f"Unsupported fit source: {type(source)!r}")

    if structure:
        payload["structure"] = {
            **(payload.get("structure") or {}), **structure}

    # Also accept an in-memory S7 output dict whose nested fit is still a
    # FitResult object; serialize only that nested value for read-only use.
    if isinstance(payload.get("fit"), FitResult):
        fit_obj = payload["fit"]
        pfiles = payload.get("path_files") or [str(p) for p in path_files or []]
        nested = fit_result_to_json(
            fit_obj, pfiles, sample=str(payload.get("sample", "")),
            cn_status=payload.get("cn_status"),
            cn_systematics=payload.get("cn_systematics"),
            diagnostic_only=payload.get("diagnostic_only"),
            flags=payload.get("flags"),
            structure=payload.get("structure"),
            qualification=payload.get("qualification"))
        payload = dict(payload)
        payload["fit"] = nested["fit"]

    f = payload.get("fit") or payload
    paths = f.get("paths") or payload.get("paths") or []
    if not paths:
        raise ValueError("fit JSON has no fit.paths; cannot generate fit panels or CN table")

    struct_raw = payload.get("structure") or f.get("structure")
    if not struct_raw:
        struct_raw = _infer_structure(payload, f)
    structure_data = _normalize_structure(struct_raw, base)

    s02 = f.get("s02", payload.get("s02"))
    if s02 is None:
        raise ValueError("fit JSON is missing s02; this module will not guess S0^2")
    kws = f.get("kweights")
    if not kws:
        kws = [f.get("kweight", payload.get("kweight", 2))]
    kws = [int(k) for k in kws]
    kweight = int(fit_kweight) if fit_kweight is not None else kws[0]

    file_list = payload.get("path_files") or f.get("path_files") or []
    if not file_list:

        file_list = [str(r.get("path_file", "")) for r in paths]
    file_list = [str(x) for x in file_list if str(x).strip()]

    raw_mode = str(payload.get("mode") or f.get("mode") or "").strip().lower()
    stored_qual = payload.get("qualification")
    if raw_mode in ("motif", "motif_weights", "l1_first_shell"):

        qual = result_qualification.assess_fit_qualification(payload)
    elif isinstance(stored_qual, dict) and stored_qual:
        qual = dict(stored_qual)
    else:
        qual = {}
    weights_mode = bool(
        raw_mode == "motif_weights"
        or (qual.get("weights") or {}).get("applicable") is True)
    weights_claim_allowed = False
    cn_status = payload.get("cn_status") or f.get("cn_status")
    if weights_mode:
        weights_claim_allowed = bool(
            qual
            and (qual.get("weights") or {}).get("claim_allowed") is True
            and qual.get("weights_claim_allowed") is True
            and qual.get("diagnostic_only") is False
            and not (qual.get("reasons") or []))
        cn_status = str(qual.get("level") or (
            "motif_weights_qualified" if weights_claim_allowed
            else "motif_weights_rejected"))
        diagnostic_only = not weights_claim_allowed
    elif qual:
        cn_allowed = bool(
            qual.get("cn_claim_allowed") is True
            and qual.get("diagnostic_only") is False)
        cn_status = str(
            qual.get("formal_cn_status") or qual.get("level")
            or cn_status or "diagnostic_only")
        diagnostic_only = not cn_allowed
    else:
        status_low = str(cn_status or "").strip().lower()
        formal_status = status_low in (
            "ok", "formal", "formal_cn", "calibrated",
            "formal_cn_qualified")
        explicit_claim = bool(
            payload.get("cn_claim_allowed") is True
            and payload.get("cn_reliable") is True
            and payload.get("diagnostic_only") is not True
            and not (payload.get("flags") or f.get("flags") or {}))
        diagnostic_only = not (formal_status and explicit_claim)
    _is_nidp_scaled = (f.get("error_convention") == "ifeffit_nidp_scaled")
    _loaded_paths = []
    for r in paths:
        rp = dict(r)
        if not _is_nidp_scaled:
            for _k in ("N_err", "R_err", "sigma2_err"):
                if rp.get(f"{_k}_nidp") is not None:
                    rp[_k] = rp[f"{_k}_nidp"]
        _loaded_paths.append(rp)
    _de0_err_raw = (f.get("delta_e0_err_nidp")
                    if (not _is_nidp_scaled and f.get("delta_e0_err_nidp") is not None)
                    else f.get("delta_e0_err"))
    return FitData(
        paths=_loaded_paths,
        path_files=[str(_resolve_path_file(x, base)) for x in file_list],
        s02=float(s02),
        delta_e0=float(f.get("delta_e0", payload.get("delta_e0", 0.0))),
        delta_e0_err=(None if _de0_err_raw is None else float(_de0_err_raw)),
        r_factor=float(f.get("r_factor", payload.get("r_factor", float("nan")))),
        kmin=float(f.get("kmin", payload.get("kmin", 3.0))),
        kmax=float(f.get("kmax", payload.get("kmax", 12.0))),
        kweight=kweight,
        rmin=float(f.get("rmin", payload.get("rmin", 1.0))),
        rmax=float(f.get("rmax", payload.get("rmax", 3.0))),
        n_independent=(None if f.get("n_independent") is None
                       else float(f["n_independent"])),
        n_variables=(None if f.get("n_variables") is None
                     else int(f["n_variables"])),
        cn_status=cn_status,
        cn_systematics=(payload.get("cn_systematics")
                        or f.get("cn_systematics") or {}),
        diagnostic_only=diagnostic_only,
        flags=(payload.get("flags") or f.get("flags") or {}),
        structure=structure_data,
        qualification=(dict(qual) if isinstance(qual, dict) else {}),
        weights_mode=weights_mode,
        weights_claim_allowed=weights_claim_allowed,
    )


def _configure_feff_path(rec: dict, path_file: Path, s02: float,
                         delta_e0: float):
    """Load and parameterize a single FEFF path from fit records (shared by full-model and shell-decomposition reconstruction)."""
    p = artemis.load_feff_path(path_file)
    n = rec.get("N", rec.get("degeneracy"))
    if n is not None:
        p.degen = float(n)
    reff = rec.get("reff")
    if reff is None:
        reff = p.reff
    if rec.get("R") is not None:
        delta_r = float(rec["R"]) - float(reff)
    else:
        delta_r = float(rec.get("delta_r", 0.0))
    if rec.get("sigma2") is None:
        raise ValueError(f"Path {rec.get('label', '?')} is missing sigma2")
    artemis.set_path_parameters(
        p,
        s02=s02,
        delta_r=delta_r,
        sigma2=float(rec["sigma2"]),
        delta_e0=delta_e0,
        third=rec.get("c3"),
        fourth=rec.get("c4"),
    )
    return p


def rebuild_model_k(fit: FitData, k: np.ndarray) -> np.ndarray:
    """Reconstruct model chi(k) from N, R, sigma^2, and Delta E0 stored in fit JSON.

        Performs no parameter re-optimization; path files must match those used in the original fit.
    """
    if len(fit.path_files) < len(fit.paths):
        raise ValueError(
            f"Insufficient FEFF path files: {len(fit.path_files)} < {len(fit.paths)}")
    k = np.asarray(k, dtype=float)
    paths = [
        _configure_feff_path(rec, fit.path_files[i], fit.s02, fit.delta_e0)
        for i, rec in enumerate(fit.paths)
    ]
    return artemis.exafs_model_k(paths, k)


def rebuild_path_r_contributions(fit: FitData, k: np.ndarray,
                                   dk: float = 1.0) -> list[dict]:
    """Compute each fitted path's individual real-space ``|χ_i(R)|`` contribution for shell decomposition plots."""
    if len(fit.path_files) < len(fit.paths):
        return []
    k = np.asarray(k, dtype=float)
    out = []
    for i, rec in enumerate(fit.paths):
        p = _configure_feff_path(rec, fit.path_files[i], fit.s02, fit.delta_e0)
        chi_i = artemis.exafs_model_k([p], k)
        ft_i = athena.ft_to_r_space(
            k, chi_i, None, fit.kmin, fit.kmax, fit.kweight, dk)
        out.append({
            "label": str(rec.get("label", f"path {i + 1}")),
            "r": np.asarray(ft_i.r, dtype=float),
            "mag": np.asarray(ft_i.magnitude, dtype=float),
        })
    return out


# ================================================================

# ================================================================

_STATUS_LABELS = {
    "ok": "formal",
    "formal": "formal",
    "calibrated": "formal",
    "formal_cn_qualified": "formal",
    "formal_cn_rejected": "rejected",
    "motif_weights_qualified": "N_eff (weights qualified; not CN)",
    "motif_weights_rejected": "N_eff rejected (diagnostic)",
    "diagnostic_rejected": "diagnostic",
    "pending_consistency": "pending",
    "diagnostic_only": "diagnostic",
    "l1_diagnostic_only": "diagnostic",
    "hypothesis_model_only": "hypothesis",
    "no_cif": "no CIF",
    "consistency_failed": "rejected",
    "not_stated": "not stated",
}


def _status_label(fit: FitData) -> str:
    raw = str(fit.cn_status or "").strip().lower()
    if raw in _STATUS_LABELS:
        return _STATUS_LABELS[raw]
    if raw:
        return raw
    return "diagnostic" if fit.diagnostic_only else "not stated"


def _path_flags(fit: FitData, rec: dict) -> list[str]:
    flags: list[str] = []
    label = str(rec.get("label", ""))
    bound = set(fit.flags.get("sigma2_bound_shells") or [])
    if rec.get("sigma2_at_bound") or label in bound:
        flags.append("σ² at bound")
    n_err = rec.get("N_err")
    n_val = rec.get("N", rec.get("degeneracy"))
    if n_err is None:
        flags.append("N fixed")
    else:
        try:
            if n_val is not None and abs(float(n_err)) >= abs(float(n_val)):
                flags.append("N unconstrained")
        except (TypeError, ValueError):
            pass
    n_status = str(rec.get("n_status", "")).lower()
    if rec.get("upper_limit") or "upper" in n_status:
        flags.append("upper limit")

    seen = set()
    return [x for x in flags if not (x in seen or seen.add(x))]


def cn_rows(fit: FitData) -> list[dict]:
    """Build rows for the CN fit table (values, uncertainties, statuses, and notes)."""
    global_status = _status_label(fit)
    rows = []
    for rec in fit.paths:
        flags = _path_flags(fit, rec)
        if "upper limit" in flags:

            status = "upper limit"
            rest = [f for f in flags if f != "upper limit"]
            if rest:
                status += " · " + " · ".join(rest)
        elif global_status == "formal" and not flags:
            status = "formal"
        elif global_status == "formal" and any(
                f in ("σ² at bound", "N unconstrained") for f in flags):

            status = " · ".join(["diagnostic"] + flags)
        elif flags:
            status = " · ".join([global_status] + flags)
        else:
            status = global_status
        if fit.weights_mode:
            n_allowed = bool(fit.weights_claim_allowed)
        elif fit.qualification:
            n_allowed = bool(
                fit.qualification.get("cn_claim_allowed") is True
                and not fit.diagnostic_only)
        else:
            n_allowed = bool(
                not fit.diagnostic_only
                and str(fit.cn_status or "").strip().lower() in (
                    "ok", "formal", "formal_cn", "calibrated",
                    "formal_cn_qualified"))
        n_val = rec.get("N", rec.get("degeneracy")) if n_allowed else None
        n_err_val = rec.get("N_err") if n_allowed else None
        n_text = (_fmt_pm(n_val, n_err_val, 2, fixed_text="fixed")
                  if n_allowed else "gated")
        rows.append({
            "shell": str(rec.get("label", "")),
            "n": n_val,
            "n_err": n_err_val,
            "r": rec.get("R"),
            "r_err": rec.get("R_err"),
            "sigma2": rec.get("sigma2"),
            "sigma2_err": rec.get("sigma2_err"),
            "n_text": n_text,
            "r_text": _fmt_pm(rec.get("R"), rec.get("R_err"), 3,
                              fixed_text=None),
            "sigma2_text": _fmt_pm(rec.get("sigma2"),
                                   rec.get("sigma2_err"), 4,
                                   fixed_text=None),
            "cn_status": global_status,
            "flags": flags,
            "status": status,
            "note": str(rec.get("note", "") or ""),
        })
    return rows


def _disclosure_payload(fit: FitData) -> dict:
    """Construct the payload consumed by the disclosure checker without reading external files."""
    return {
        "structure": fit.structure,
        "path_files": list(fit.path_files or []),
        "cn_status": fit.cn_status,
        "cn_systematics": fit.cn_systematics or {},
        "n_independent": fit.n_independent,
        "n_variables": fit.n_variables,
        "diagnostic_only": fit.diagnostic_only,
        "fit": {
            "paths": fit.paths,
            "s02": fit.s02,
            "delta_e0": fit.delta_e0,
            "kmin": fit.kmin,
            "kmax": fit.kmax,
            "kweight": fit.kweight,
            "rmin": fit.rmin,
            "rmax": fit.rmax,
            "r_factor": fit.r_factor,
        },
    }


def validate_cn_disclosure(fit: FitData) -> list[str]:
    """Check CN output against project disclosure rules; reports gaps without altering values.

        Rules are defined in ``docs/CN_REPORTING_STANDARD.md``. An empty list indicates
        minimum requirements are satisfied; findings affect reporting text/gates only.
    """
    return check_fit_payload(_disclosure_payload(fit))


def validate_cn_advisories(fit: FitData) -> list[str]:
    """Return non-blocking disclosure advisories (currently large ``|Delta E0|``).

        Advisories do not fail ``validate_cn_disclosure`` or trigger ``--strict-disclosure``;
        they appear only in CN table warnings and the CSV advisory column.
    """
    return delta_e0_warnings(_disclosure_payload(fit))


def _structure_fields(fit: FitData) -> list[tuple[str, str]]:
    """Return full structure/CIF provenance fields, marking absent entries explicitly as ``not stated``."""
    s = fit.structure or {}
    if not s:
        return [("Structure / CIF", "not stated in fit JSON")]
    out: list[tuple[str, str]] = []
    for key, label in (
            ("source_type", "Source type"),
            ("source_ref", "Structure"),
            ("description", "Description"),
            ("phase_id", "Phase ID"),
            ("model_level", "Model level"),
            ("absorber_site", "Absorber site"),
            ("provenance_status", "Provenance")):
        val = s.get(key)
        if val not in (None, ""):
            out.append((label, str(val)))
    if s.get("cif"):
        out.append(("CIF", str(s["cif"])))
    elif s.get("cif_sha256"):
        out.append(("CIF", "hash only (path not stated)"))
    elif s.get("cif_declared") or s.get("_cif_declared"):
        out.append(("CIF", "none (no CIF used)"))
    else:
        out.append(("CIF", "not stated in fit JSON"))
    if s.get("cif_sha256"):
        out.append(("CIF SHA256", str(s["cif_sha256"])))
    feff = s.get("feff_inputs") or []
    if feff:
        out.append(("FEFF inputs", "; ".join(str(x) for x in feff)))
    feff_sha = [x for x in (s.get("feff_input_sha256") or []) if x]
    if feff_sha:
        out.append(("FEFF SHA256", "; ".join(str(x) for x in feff_sha)))
    return out


def _structure_lines(fit: FitData, *, compact: bool = False) -> list[str]:
    s = fit.structure or {}
    if compact:
        if not s:
            return ["Structure/CIF: not stated in fit JSON"]
        short = (s.get("short_label") or s.get("phase_id")
                 or s.get("source_type") or "not stated")
        line = f"Structure: {short}"
        if s.get("cif"):
            line += f"; CIF: {Path(str(s['cif'])).name}"
            if s.get("cif_sha256"):
                line += f" (sha256 {str(s['cif_sha256'])[:12]}…)"
        elif s.get("cif_sha256"):
            line += f"; CIF sha256: {str(s['cif_sha256'])[:12]}…"
        elif s.get("cif_declared") or s.get("_cif_declared"):
            line += "; CIF: none"
        else:
            line += "; CIF: not stated"
        lines = [line]
        feff = s.get("feff_inputs") or []
        if feff:
            lines.append("FEFF: " + ", ".join(_short_path(x) for x in feff))
        return lines
    return [f"{label}: {value}" for label, value in _structure_fields(fit)]


def _cn_footnote(fit: FitData, *, compact: bool = False) -> str:
    s02 = f"$S_0^2$ = {fit.s02:g} (fixed)"
    de0 = f"$\\Delta E_0$ = {fit.delta_e0:+.2f} eV"
    rf = f"R-factor = {fit.r_factor:.4f}"
    idp = ""
    if fit.n_independent is not None:
        idp = f"$N_{{idp}}$ = {fit.n_independent:.1f}"
        if fit.n_variables is not None:
            idp += f", variables = {fit.n_variables}"
    line1 = f"{s02}; {de0}; {rf}" + (f"; {idp}" if idp else "")
    line2 = (f"Fit: $k$ = {fit.kmin:g}–{fit.kmax:g} Å$^{{-1}}$, "
             f"$k_{{\\rm weight}}$ = {fit.kweight}; "
             f"$R$ = {fit.rmin:g}–{fit.rmax:g} Å")
    if fit.weights_mode:
        status = (f"N_eff status: {fit.cn_status or 'not stated'}; "
                  "CN not applicable")
        if fit.qualification:
            status += (f"; qualification={fit.qualification.get('level')}"
                       f" (weights_claim_allowed={fit.weights_claim_allowed})")
    else:
        status = f"CN status: {fit.cn_status or 'not stated'}"
        if fit.qualification:
            status += (f"; qualification={fit.qualification.get('level')}"
                       f" (cn_claim_allowed="
                       f"{fit.qualification.get('cn_claim_allowed')})")
    budget = (fit.cn_systematics or {}).get("relative_1sigma")
    if budget is not None:
        status += f"; systematic budget ≈ ±{100 * float(budget):.0f}% (1σ)"
    if (fit.diagnostic_only and "diagnostic" not in status.lower()
            and not fit.weights_mode):
        status += "; diagnostic only, not for formal CN"
    lines = [line1, line2, status]
    if abs(fit.delta_e0) > DELTA_E0_COMFORT_EV:
        lines.append(
            f"Large |$\\Delta E_0$| = {abs(fit.delta_e0):.2f} eV: "
            "check FEFF/E0 zero and model completeness; not an edge shift.")
    if not compact:
        lines.append("Errors are formal only. See the fit JSON for the "
                     "full parameter set and correlation matrix.")
        lines.append("Structure / CIF provenance:")
    lines.extend(_structure_lines(fit, compact=compact))
    return "\n".join(lines)


def _table_cell_style(tbl, rows: list[dict]) -> None:
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_linewidth(0.6)
        cell.set_edgecolor("#666666")
        if r == 0:
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(fontweight="bold")
        else:
            flags = " ".join(rows[r - 1]["flags"]).lower()
            if "bound" in flags:
                cell.set_facecolor("#fff3e0")
            elif "diagnostic" in rows[r - 1]["status"].lower():
                cell.set_facecolor("#f5f8fc")


def plot_cn_table(
    fit: FitData,
    out: str | Path,
    stem: str = "cn_table",
    *,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Render a standalone CN fit table PNG (for manuscript Supporting Information)."""
    _style()
    rows = cn_rows(fit)
    headers = ["Shell", ("N_eff (not CN)" if fit.weights_mode else "N"),
               "R (Å)", r"$\sigma^2$ (Å$^2$)",
               ("Weight status" if fit.weights_mode else "CN status")]
    cell_text = [[r["shell"], r["n_text"], r["r_text"],
                  r["sigma2_text"], r["status"]] for r in rows]
    notes = [f"{r['shell']}: {r['note']}" for r in rows if r["note"]]
    foot = _cn_footnote(fit, compact=False)
    if notes:
        foot += "\nNotes: " + "\n       ".join(notes)
    foot_lines = foot.count("\n") + 1
    height = (1.25 + 0.42 * (len(rows) + 2)
              + 0.15 * foot_lines + (0.25 if notes else 0.0))
    fig, ax = plt.subplots(figsize=(11.0, height))
    ax.axis("off")
    ax.set_title(title or "Coordination-number fit table",
                 loc="left", fontsize=13, fontweight="bold", pad=12)
    n_rows = len(rows) + 1
    table_h = min(0.62, 0.12 * n_rows + 0.10)
    table_y = 0.90 - table_h
    tbl = ax.table(cellText=cell_text, colLabels=headers,
                   cellLoc="center", bbox=[0.0, table_y, 1.0, table_h],
                   colWidths=[0.22, 0.18, 0.20, 0.22, 0.18])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.75)
    _table_cell_style(tbl, rows)
    ax.text(0.0, max(table_y - 0.04, 0.01), foot,
            transform=ax.transAxes, va="top", fontsize=8.5, color="0.25")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}.png"
    xafs_writer.safe_savefig(fig, path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def write_cn_csv(fit: FitData, out: str | Path, stem: str = "cn_table") -> Path:
    """Export the CN fit table CSV with global fit parameters repeated on every row for Excel/Origin."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}.csv"
    rows = cn_rows(fit)
    header = [
        "shell", ("N_eff" if fit.weights_mode else "N"), "N_err",
        "R_angstrom", "R_err",
        "sigma2_angstrom2", "sigma2_err", "cn_status", "flags", "note",
        "S02", "delta_e0_eV", "delta_e0_err_eV", "R_factor",
        "kmin", "kmax", "kweight", "rmin", "rmax",
        "n_independent", "n_variables", "cn_systematic_1sigma",
        "structure_source_type", "structure_source_ref", "phase_id",
        "model_level", "absorber_site", "provenance_status",
        "cif_status", "cif_file", "cif_sha256",
        "feff_inputs", "feff_input_sha256",
        "disclosure_status", "disclosure_issues", "disclosure_advisories",
        "qualification_level", "cn_claim_allowed", "weights_mode",
        "weights_claim_allowed", "diagnostic_only",
    ]
    budget = (fit.cn_systematics or {}).get("relative_1sigma")
    s = fit.structure or {}
    disclosure_issues = validate_cn_disclosure(fit)
    disclosure_advisories = validate_cn_advisories(fit)
    struct_cols = [
        s.get("source_type") or "", s.get("source_ref") or "",
        s.get("phase_id") or "", s.get("model_level") or "",
        s.get("absorber_site") or "", s.get("provenance_status") or "",
        cif_status(s), s.get("cif") or "", s.get("cif_sha256") or "",
        "; ".join(str(x) for x in (s.get("feff_inputs") or [])),
        "; ".join(str(x) for x in (s.get("feff_input_sha256") or []) if x),
        ("warn" if disclosure_issues else "ok"),
        "; ".join(disclosure_issues),
        "; ".join(disclosure_advisories),
        fit.qualification.get("level", ""),
        fit.qualification.get("cn_claim_allowed", ""),
        bool(fit.weights_mode), bool(fit.weights_claim_allowed),
        fit.qualification.get("diagnostic_only", fit.diagnostic_only),
    ]
    with xafs_writer.csv_buffer(path, encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for r in rows:
            writer.writerow([
                r["shell"], r["n"], r["n_err"], r["r"], r["r_err"],
                r["sigma2"], r["sigma2_err"], r["cn_status"],
                "; ".join(r["flags"]), r["note"],
                fit.s02, fit.delta_e0, fit.delta_e0_err, fit.r_factor,
                fit.kmin, fit.kmax, fit.kweight, fit.rmin, fit.rmax,
                fit.n_independent, fit.n_variables, budget,
            ] + struct_cols)
    return path


def write_cn_markdown(fit: FitData, out: str | Path,
                      stem: str = "cn_table") -> Path:
    """Export the CN fit table in Markdown format for manuscripts or Supporting Information."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}.md"
    rows = cn_rows(fit)
    n_col = "N_eff (not CN)" if fit.weights_mode else "N"
    lines = [
        "# Coordination-number fit table",
        "",
        f"| Shell | {n_col} | R (Å) | σ² (Å²) | Status |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['shell']} | {r['n_text']} | {r['r_text']} | "
                     f"{r['sigma2_text']} | {r['status']} |")
    lines += ["", "```", _cn_footnote(fit, compact=False), "```"]
    notes = [f"- **{r['shell']}**: {r['note']}" for r in rows if r["note"]]
    if notes:
        lines += ["", "**Notes**", ""] + notes
    issues = validate_cn_disclosure(fit)
    advisories = validate_cn_advisories(fit)
    if issues or advisories:
        lines += ["", "**Disclosure warnings**", ""]
        lines += [f"- {issue}" for issue in issues]
        lines += [f"- (advisory, non-blocking) {note}"
                  for note in advisories]
    lines += ["", "**Structure / CIF provenance**", "",
              "| Field | Value |", "|---|---|"]
    for label, value in _structure_fields(fit):
        lines.append(f"| {label} | {value} |")
    lines.append("")
    xafs_writer.write_text(path, "\n".join(lines), encoding="utf-8")
    return path


# ================================================================

# ================================================================

def _as_result(
    source: PipelineResult | str | Path,
    *,
    absorber: str,
    kmin: float,
    kmax: float,
    kweight: int,
    rbkg: float | None,
) -> PipelineResult:
    if isinstance(source, PipelineResult):
        return source
    return xafs_pipeline.process_sample(
        [str(source)], absorber=absorber, strict=False, verbose=False,
        kmin=kmin, kmax=kmax, kweight=kweight, rbkg=rbkg)


def _spectrum(res: PipelineResult, kmin: float, kmax: float,
              kweight: int, dk: float):
    k = np.asarray(res.chi_k.k, dtype=float)
    chi = np.asarray(res.chi_k.chi, dtype=float)
    ft = athena.ft_to_r_space(k, chi, None, kmin, kmax, kweight, dk)
    return k, chi, np.asarray(ft.r, dtype=float), np.abs(ft.chi_r)


def _xanes_arrays(res: PipelineResult):
    norm = res.norm
    energy = np.asarray(norm.energy, dtype=float)

    mu = np.asarray(norm.mu_norm, dtype=float)
    return energy, mu


def _sample_e0(res: PipelineResult) -> float:
    e0 = res.e0
    for key in ("e0_sample", "e0", "E0"):
        if key in e0 and e0[key] is not None:
            return float(e0[key])
    return float(res.norm.e0)


# ================================================================

# ================================================================

def _plot_xanes(ax, series, e0: float, window: tuple[float, float]) -> None:
    for s in series:
        ax.plot(s["energy"], s["mu"], color=s["color"], lw=1.7,
                label=s["label"], solid_capstyle="round")
    lo, hi = float(window[0]), float(window[1])
    if lo > hi:
        lo, hi = hi, lo
    ax.axvline(e0, color="0.65", lw=0.9, ls=(0, (2, 3)), zorder=0)
    ax.text(e0, 0.02, " $E_0$", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8.5, color="0.45")
    ax.set_xlim(e0 + lo, e0 + hi)
    vals = []
    for s in series:
        m = (s["energy"] >= e0 + lo) & (s["energy"] <= e0 + hi)
        if np.any(m):
            vals.append(s["mu"][m])
    if vals:
        allv = np.concatenate(vals)
        ymin = min(-0.05, float(np.nanmin(allv)) - 0.03)
        ymax = float(np.nanmax(allv)) + 0.08
        ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel(r"Normalized $\mu(E)$")
    ax.legend(loc="best", frameon=False, fontsize=9)
    _tidy_axis(ax)


def _plot_k(ax, series, kmin: float, kmax: float,
            kweight: int) -> None:
    n = int(kweight)
    ymax = 0.0
    xlo = max(0.0, kmin - 1.0)
    xhi = kmax + 1.0
    for s in series:
        m = (s["k"] >= xlo) & (s["k"] <= xhi)
        y = s["k"][m] ** n * s["chi"][m]
        ax.plot(s["k"][m], y, color=s["color"], lw=1.25,
                label=s["label"], solid_capstyle="round")
        if y.size:
            ymax = max(ymax, float(np.nanmax(np.abs(y))))
    ax.axhline(0.0, color="0.65", lw=0.8, zorder=0)
    ax.set_xlim(xlo, xhi)
    if ymax > 0:
        ax.set_ylim(-1.12 * ymax, 1.12 * ymax)
    ax.set_xlabel(r"$k$ (Å$^{-1}$)")
    ax.set_ylabel(rf"$k^{{{n}}}\chi(k)$ (Å$^{{-{n}}}$)")
    _tidy_axis(ax)


def _draw_ft_guides(ax, guides: list[FTGuide], series,
                    ymax: float) -> None:
    """Draw |FT| guide lines with automatic label de-overlapping and optional caller-supplied ``text_y``."""
    used: list[tuple[float, float]] = []
    for g in guides:
        if g.x_end is None:
            ax.axvline(g.x, color="0.45", lw=1.0, ls=(0, (5, 4)), zorder=0)
            vals = []
            for s in series:
                r, mag = s["r"], s["mag"]
                if r.size and r[0] <= g.x <= r[-1]:
                    vals.append(float(np.interp(g.x, r, mag)))
            y = max(vals) if vals else 0.0
            ty = g.text_y if g.text_y is not None else y + 0.07 * ymax
            ty = min(ty, 0.96 * ymax)
            for ux, uy in used:
                while abs(g.x - ux) < 0.38 and abs(ty - uy) < 0.085 * ymax:
                    ty -= 0.085 * ymax
            ax.text(g.x, ty, g.label, ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color="0.15")
            used.append((g.x, ty))
        else:
            lo, hi = sorted((g.x, g.x_end))
            y = g.text_y if g.text_y is not None else 0.10 * ymax
            ax.annotate("", xy=(hi, y), xytext=(lo, y), zorder=6,
                        arrowprops=dict(arrowstyle="<|-|>", color="0.35",
                                        lw=1.2, shrinkA=0, shrinkB=0))
            ax.text((lo + hi) / 2, y + 0.022 * ymax, g.label,
                    ha="center", va="bottom", fontsize=11,
                    fontweight="bold", color="0.15", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.8))


def _plot_ft(ax, series, guides: list[FTGuide], rmax_plot: float,
             rbkg: float | None, shade_rbkg: bool) -> None:
    ymax = 0.0
    for s in series:
        m = (s["r"] >= 0.0) & (s["r"] <= rmax_plot)
        ax.plot(s["r"][m], s["mag"][m], color=s["color"], lw=1.7,
                label=s["label"], solid_capstyle="round")
        if np.any(m):
            ymax = max(ymax, float(np.nanmax(s["mag"][m])))
    ymax = ymax if ymax > 0 else 1.0
    if shade_rbkg and rbkg is not None and 0 < rbkg < rmax_plot:
        ax.axvspan(0.0, rbkg, color="0.93", zorder=0)
        ax.text(rbkg * 0.5, 0.018 * ymax, r"$R < R_{\rm bkg}$",
                ha="center", va="bottom", fontsize=8, color="0.45",
                zorder=4,
                bbox=dict(boxstyle="round,pad=0.1", fc="white",
                          ec="none", alpha=0.7))
    _draw_ft_guides(ax, guides, series, ymax)
    ax.set_xlim(0.0, rmax_plot)
    ax.set_ylim(0.0, 1.28 * ymax)
    ax.set_xlabel("Radial distance (Å)")
    ax.set_ylabel(rf"$|\mathrm{{FT}}\,(k^{{{int(series[0]['kweight'])}}}"
                  rf"\chi(k))|$ (Å$^{{-{int(series[0]['kweight']) + 1}}}$)")
    _tidy_axis(ax)


def _fit_guide_positions(fit: FitData, r: np.ndarray,
                         mag: np.ndarray, rmax_plot: float) -> list[tuple[str, float]]:
    """Locate each fitted path's local model |FT| peak for R-space guide markers.

        Because uncorrected FT peaks sit ~0.2-0.5 Å below true bond lengths, searches within
        ``[R - 0.75, R - 0.15]`` and falls back to ``R - 0.35`` if no peak is found.
    """
    out = []
    for rec in fit.paths:
        try:
            center = float(rec.get("R", rec.get("reff", 0.0)))
        except (TypeError, ValueError):
            continue
        if center <= 0 or center > rmax_plot + 0.5:
            continue
        lo = max(0.0, center - 0.75)
        hi = max(lo + 0.05, center - 0.15)
        m = (r >= lo) & (r <= hi)
        if np.any(m):
            local = np.where(m)[0]
            idx = local[int(np.argmax(mag[local]))]
            pos = float(r[idx])
        else:
            pos = max(0.0, center - 0.35)
        out.append((str(rec.get("label", "")), pos))
    return out


def _plot_fit_r(ax, r: np.ndarray, data_mag: np.ndarray,
                model_mag: np.ndarray, fit: FitData,
                rmax_plot: float,
                path_contribs: list[dict] | None = None) -> None:
    ax.axvspan(fit.rmin, fit.rmax, color="#e8f0fe", zorder=0)
    shell_cols = ("#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf")
    for idx, pc in enumerate(path_contribs or ()):
        col = shell_cols[idx % len(shell_cols)]
        ax.plot(pc["r"], pc["mag"], color=col, lw=1.05, ls="-.", alpha=0.82,
                label=pc["label"], zorder=2)
    ax.plot(r, data_mag, color=DATA_COLOR, lw=1.7, label="data",
            solid_capstyle="round", zorder=3)
    ax.plot(r, model_mag, color=FIT_COLOR, lw=1.5, ls="--", label="fit",
            zorder=4)
    ymax = 1.0
    m = (r >= 0) & (r <= rmax_plot)
    if np.any(m):
        ymax = max(float(np.nanmax(data_mag[m])),
                   float(np.nanmax(model_mag[m])), 1e-12)
    guides = _fit_guide_positions(fit, r, model_mag, rmax_plot)
    for i, (label, pos) in enumerate(guides):
        ax.axvline(pos, color="0.55", lw=0.8, ls=(0, (2, 3)),
                   zorder=0)
        ax.text(pos, ymax * (0.93 - 0.10 * i), label, ha="center",
                va="bottom", fontsize=9.5, fontweight="bold",
                color="0.2",
                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                          ec="none", alpha=0.75))
    ax.set_xlim(0.0, rmax_plot)
    ax.set_ylim(0.0, 1.28 * ymax)
    ax.set_xlabel("Radial distance (Å)")
    ax.set_ylabel(rf"$|\mathrm{{FT}}|$ (Å$^{{-{fit.kweight + 1}}}$)")
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    ax.text(0.03, 0.62,
            f"R-factor = {fit.r_factor:.4f}\n"
            f"$\\Delta E_0$ = {fit.delta_e0:+.1f} eV",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            color="0.25", zorder=5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec="0.8", alpha=0.85))
    ax.text(0.98, 0.02, "not phase-corrected", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color="0.45",
            bbox=dict(boxstyle="round,pad=0.15", fc="white",
                      ec="none", alpha=0.75))
    _tidy_axis(ax)


def _plot_fit_k(ax, k: np.ndarray, data_chi: np.ndarray,
                model_chi: np.ndarray, fit: FitData) -> None:
    n = int(fit.kweight)
    yd = k ** n * data_chi
    ym = k ** n * model_chi
    ymax = max(float(np.nanmax(np.abs(yd))),
               float(np.nanmax(np.abs(ym))), 1e-12)
    ax.plot(k, yd, color=DATA_COLOR, lw=1.5, label="data")
    ax.plot(k, ym, color=FIT_COLOR, lw=1.3, ls="--", label="fit")
    ax.axhline(0.0, color="0.65", lw=0.8, zorder=0)
    ax.set_xlim(float(k.min()), float(k.max()))
    ax.set_ylim(-1.15 * ymax, 1.15 * ymax)
    ax.set_xlabel(r"$k$ (Å$^{-1}$)")
    ax.set_ylabel(rf"$k^{{{n}}}\chi(k)$ (Å$^{{-{n}}}$)")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    _tidy_axis(ax)


def _two_line_pm(text: str) -> str:
    """Wrap ``a ± b`` onto two lines in compact tables to keep R and sigma^2 columns from crowding."""
    if " ± " in text:
        value, err = text.split(" ± ", 1)
        return f"{value}\n± {err}"
    return text


def _draw_cn_panel(ax, fit: FitData) -> None:
    ax.axis("off")
    rows = cn_rows(fit)
    headers = ["Shell", "N", "R (Å)", r"$\sigma^2$ (Å$^2$)",
               "CN status"]
    cell_text = [[r["shell"], _two_line_pm(r["n_text"]),
                  _two_line_pm(r["r_text"]),
                  _two_line_pm(r["sigma2_text"]), r["status"]]
                 for r in rows]
    n_rows = len(rows) + 1
    table_h = min(0.70, 0.17 * n_rows + 0.12)
    table_y = 0.94 - table_h
    tbl = ax.table(cellText=cell_text, colLabels=headers,
                   cellLoc="center", bbox=[0.0, table_y, 1.0, table_h],
                   colWidths=[0.22, 0.18, 0.20, 0.22, 0.18])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1, 1.35)
    _table_cell_style(tbl, rows)
    ax.text(0.0, max(table_y - 0.035, 0.01),
            _cn_footnote(fit, compact=True),
            transform=ax.transAxes, va="top", fontsize=7.2,
            color="0.25")


def _series_payload(label: str, res: PipelineResult, color: str,
                    kmin: float, kmax: float, kweight: int,
                    dk: float) -> dict:
    energy, mu = _xanes_arrays(res)
    k, chi, r, mag = _spectrum(res, kmin, kmax, kweight, dk)
    return {
        "label": label,
        "color": color,
        "energy": energy,
        "mu": mu,
        "k": k,
        "chi": chi,
        "r": r,
        "mag": mag,
        "kweight": int(kweight),
    }


def _write_ft_csv(series: list[dict], out: Path, stem: str) -> Path:
    """Save the exact data plotted in the |FT| panel to CSV for reproducibility and replotting."""
    r_ref = series[0]["r"]
    cols = {"R": r_ref}
    for s in series:
        cols[_clean_stem(s["label"])] = np.interp(r_ref, s["r"], s["mag"])
    path = out / f"{stem}_ft.csv"
    keys = list(cols)
    lines = [",".join(keys) + "\n"]
    lines += [",".join(f"{cols[k][i]:.6g}" for k in keys) + "\n"
              for i in range(len(r_ref))]

    xafs_writer.write_text(path, "".join(lines), encoding="utf-8-sig",
                           newline="")
    return path


# ================================================================

# ================================================================

def make_paper_figure(
    sample: PipelineResult | str | Path,
    *,
    absorber: str,
    refs: Sequence[tuple[str, PipelineResult | str | Path]] = (),
    sample_label: str | None = None,
    edge: str | None = None,
    kmin: float = 3.0,
    kmax: float = 12.0,
    kweight: int = 3,
    dk: float = 1.0,
    rbkg: float | None = None,
    xanes_window: tuple[float, float] = (-30.0, 60.0),
    ft_guides: Iterable[Any] = (),
    fit: FitResult | dict | str | Path | None = None,
    fit_path_files: Sequence[str | Path] | None = None,
    fit_kweight: int | None = None,
    structure: dict | None = None,
    strict_disclosure: bool = False,
    fit_r_plot: tuple[float, float] | None = None,
    rmax_plot: float = 6.0,
    shade_rbkg: bool = True,
    title: str | None = None,
    out: str | Path = ".",
    stem: str = "paper",
    dpi: int = 300,
    verbose: bool = True,
) -> dict[str, Path]:
    """Generate the main publication figure and CN fit tables (CSV/Markdown/PNG).

        Parameters
        ----------
        sample :
            ``PipelineResult`` or raw spectrum path (processed via ``process_sample``).
        absorber :
            Absorbing element symbol (used for S2 edge finding, S0^2 lookup, and default edge labels).
        refs :
            ``[(label, PipelineResult | path), ...]``; references share the sample's
            ``kmin``/``kmax``/``kweight`` and ``rbkg`` (inherited if omitted).
        ft_guides :
            |FT| panel guides accepting ``FTGuide``, dict, ``"LABEL=X"``, or ``"LABEL=X..Y"``.
        fit :
            ``FitResult``, fit JSON path, or dict; omits panels (d), (e), and table when None.
        fit_path_files :
            Required when passing a ``FitResult``; ignored when passing JSON (which embeds ``path_files``).
        fit_kweight :
            Overrides the k-weight used to display panels (d)/(e) and FT without altering the fit.
        structure :
            Structure/CIF provenance dict merged over any ``structure`` inside fit JSON
            (argument takes precedence). Descriptive only; never affects fitting or gating.
        strict_disclosure :
            If True, raises ``ValueError`` when CN disclosure is incomplete
            (see ``docs/CN_REPORTING_STANDARD.md``); otherwise logs warnings only.
        fit_r_plot :
            R-axis range for the R-space fit panel; defaults to ``0 .. max(3.5, rmax + 0.8)``.
    """
    _style()
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_absorber(absorber)
    edge_label = (edge or cfg.edge or "").strip()
    sample_stem = _clean_stem(Path(sample).stem if isinstance(sample, (str, Path))
                              else (getattr(sample, "stem", "") or "sample"))
    sample_label = sample_label or sample_stem
    stem = stem or f"{sample_stem}_paper"
    guides = _coerce_guides(ft_guides)


    import run_xafs
    eff_kmax, _ = run_xafs.bounded_kmax(kmax, absorber, verbose=verbose)
    res_sample = _as_result(sample, absorber=absorber, kmin=kmin, kmax=eff_kmax,
                            kweight=kweight, rbkg=rbkg)
    actual_rbkg = (float(rbkg) if rbkg is not None
                   else float(res_sample.rbkg["rbkg"]))
    series = [_series_payload(sample_label, res_sample, SERIES_COLORS[0],
                              kmin, eff_kmax, kweight, dk)]
    for i, (label, source) in enumerate(refs, start=1):
        res_ref = _as_result(source, absorber=absorber, kmin=kmin, kmax=eff_kmax,
                             kweight=kweight, rbkg=actual_rbkg)
        series.append(_series_payload(
            label, res_ref, SERIES_COLORS[i % len(SERIES_COLORS)],
            kmin, eff_kmax, kweight, dk))

    fit_data = load_fit(fit, path_files=fit_path_files,
                        fit_kweight=fit_kweight, structure=structure)

    has_fit = fit_data is not None
    if has_fit and len(fit_data.path_files) < len(fit_data.paths):
        raise ValueError(
            "fit JSON lacks sufficient path_files; cannot rebuild panels (d)(e). "
            "Confirm fit JSON contains path_files or pass fit_path_files.")

    disclosure_issues = validate_cn_disclosure(fit_data) if has_fit else []
    disclosure_advisories = (validate_cn_advisories(fit_data)
                             if has_fit else [])
    if disclosure_issues:
        if strict_disclosure:
            raise ValueError(
                "CN disclosure standard not met:\n  - "
                + "\n  - ".join(disclosure_issues))
        if verbose:
            print("[paper] CN disclosure warnings:")
            for issue in disclosure_issues:
                print(f"        - {issue}")
    if disclosure_advisories and verbose:
        print("[paper] CN disclosure advisories (non-blocking):")
        for note in disclosure_advisories:
            print(f"        - {note}")


    if has_fit:
        fig = plt.figure(figsize=(15.5, 8.8))
        gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[0, 2])
        ax_d = fig.add_subplot(gs[1, 0])
        ax_e = fig.add_subplot(gs[1, 1])
        ax_f = fig.add_subplot(gs[1, 2])
    else:
        fig = plt.figure(figsize=(15.0, 4.8))
        gs = GridSpec(1, 3, figure=fig, wspace=0.32)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[0, 2])
        ax_d = ax_e = ax_f = None

    e0 = _sample_e0(res_sample)
    _plot_xanes(ax_a, series, e0, xanes_window)
    _panel_title(ax_a, "a", "XANES")
    if edge_label:
        ax_a.text(0.02, 0.95, f"{cfg.symbol} {edge_label}-edge",
                  transform=ax_a.transAxes, ha="left", va="top",
                  fontsize=9, color="0.35")

    _plot_k(ax_b, series, kmin, kmax, kweight)
    _panel_title(ax_b, "b", rf"$k^{{{kweight}}}\chi(k)$")

    _plot_ft(ax_c, series, guides, rmax_plot, actual_rbkg, shade_rbkg)
    _panel_title(ax_c, "c", rf"$|\mathrm{{FT}}\,(k^{{{kweight}}}\chi(k))|$")

    if has_fit:
        k_fit = np.asarray(res_sample.chi_k.k, dtype=float)
        chi_fit = np.asarray(res_sample.chi_k.chi, dtype=float)
        sel = (k_fit >= fit_data.kmin) & (k_fit <= fit_data.kmax)
        k_fit = k_fit[sel]
        chi_fit = chi_fit[sel]
        model_k = rebuild_model_k(fit_data, k_fit)
        ft_data = athena.ft_to_r_space(
            k_fit, chi_fit, None, fit_data.kmin, fit_data.kmax,
            fit_data.kweight, dk)
        ft_model = athena.ft_to_r_space(
            k_fit, model_k, None, fit_data.kmin, fit_data.kmax,
            fit_data.kweight, dk)
        r_fit = np.asarray(ft_data.r, dtype=float)
        data_mag = np.abs(ft_data.chi_r)
        model_mag = np.abs(ft_model.chi_r)

        r_lo, r_hi = (fit_r_plot if fit_r_plot is not None
                      else (0.0, max(3.5, fit_data.rmax + 0.8)))
        if r_hi <= r_lo:
            r_hi = r_lo + 4.0
        path_contribs = rebuild_path_r_contributions(fit_data, k_fit, dk=dk)
        _plot_fit_r(ax_d, r_fit, data_mag, model_mag, fit_data, r_hi,
                    path_contribs=path_contribs)
        _panel_title(ax_d, "d", "R-space fit")

        _plot_fit_k(ax_e, k_fit, chi_fit, model_k, fit_data)
        _panel_title(ax_e, "e", rf"$k^{{{fit_data.kweight}}}\chi(k)$ fit")

        _draw_cn_panel(ax_f, fit_data)
        _panel_title(ax_f, "f", "Coordination numbers")

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)
        rect_top = 0.93
    else:
        rect_top = 0.97
    fig.tight_layout(rect=(0.0, 0.02, 1.0, rect_top))

    fig_path = out_dir / f"{stem}.png"
    xafs_writer.safe_savefig(fig, fig_path, dpi=dpi)
    plt.close(fig)

    outputs: dict[str, Path] = {
        "figure": fig_path,
        "ft_csv": _write_ft_csv(series, out_dir, stem),
    }
    if has_fit:
        outputs["cn_table_png"] = plot_cn_table(
            fit_data, out_dir, f"{stem}_cn_table", dpi=dpi)
        outputs["cn_table_csv"] = write_cn_csv(
            fit_data, out_dir, f"{stem}_cn_table")
        outputs["cn_table_md"] = write_cn_markdown(
            fit_data, out_dir, f"{stem}_cn_table")

    if verbose:
        print(f"[paper] sample = {sample_label}  E0 = {e0:.2f} eV  "
              f"Rbkg = {actual_rbkg:.2f} Å  "
              f"k = {kmin:g}–{kmax:g} Å^-1  kweight = {kweight}")
        for s in series:
            m = (s["r"] >= 0) & (s["r"] <= rmax_plot)
            peak = (s["r"][m][int(np.argmax(s["mag"][m]))]
                    if np.any(m) else float("nan"))
            print(f"        {s['label']:<24} |FT| max = {np.nanmax(s['mag'][m]):7.2f}  "
                  f"main peak = {peak:.3f} Å")
        if has_fit:
            print(f"[paper] fit = {len(fit_data.paths)} path(s), "
                  f"Rf = {fit_data.r_factor:.4f}, "
                  f"CN status = {fit_data.cn_status or 'not stated'}")
        for key, path in outputs.items():
            print(f"        wrote {path}")
    return outputs


# ================================================================
# 7. CLI
# ================================================================

def _parse_ref(text: str) -> tuple[str, str]:
    label, sep, path = text.partition("=")
    if not sep or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError(
            f"--ref format must be LABEL=PATH; received: {text!r}")
    return label.strip(), path.strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="General XAFS paper figures: XANES / k^n chi(k) / |FT| / "
                    "R-space fit / k-space fit / CN table",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--sample", required=True,
                   help="Sample spectrum file (XDI / prj / two-column mu(E), etc.)")
    p.add_argument("--sample-label", default=None, help="Sample legend label")
    p.add_argument("--ref", action="append", default=[], type=_parse_ref,
                   metavar="LABEL=PATH",
                   help="Reference spectrum, repeatable; for example --ref 'M foil=foil.dat'")
    p.add_argument("--absorber", required=True, help="Absorber element symbol")
    p.add_argument("--edge", default=None, help="Edge label (defaults from absorber table)")
    p.add_argument("--kmin", type=float, default=3.0)
    p.add_argument("--kmax", type=float, default=12.0)
    p.add_argument("--kweight", type=int, default=3,
                   help="k weight for panels (a)-(c)")
    p.add_argument("--dk", type=float, default=1.0, help="FT window taper width")
    p.add_argument("--rbkg", type=float, default=None,
                   help="Background Rbkg; sample is automatic by default and references inherit it")
    p.add_argument("--xanes-window", type=float, nargs=2,
                   default=(-30.0, 60.0), metavar=("LO", "HI"),
                   help="XANES x-axis range relative to E0 (eV)")
    p.add_argument("--guide", action="append", default=[],
                   metavar="LABEL=X[..Y]",
                   help="|FT| markers; intervals use LABEL=X..Y and may repeat")
    p.add_argument("--fit-json", default=None,
                   help="S7 fit JSON; adds panels (d)(e) and the CN table")
    p.add_argument("--fit-kweight", type=int, default=None,
                   help="Override fit-JSON k weight for display only")
    p.add_argument("--structure-json", default=None,
                   help="Structure/CIF provenance JSON; merged with the fit JSON's own "
                        "structure block and written to captions, CN table, and CSV")
    p.add_argument("--strict-disclosure", action="store_true",
                   help="Raise an error on incomplete CN disclosure; default prints warnings only")
    p.add_argument("--fit-r-plot", type=float, nargs=2, default=None,
                   metavar=("LO", "HI"), help="R-space fit panel x-axis range")
    p.add_argument("--rmax-plot", type=float, default=6.0,
                   help="Upper x-axis limit for panel (c) |FT|")
    p.add_argument("--no-rbkg-shade", action="store_true",
                   help="Do not annotate the unexplained R < Rbkg region")
    p.add_argument("--title", default=None, help="Overall figure title")
    p.add_argument("--out", default=".", help="Output directory")
    p.add_argument("--stem", default=None, help="Output filename prefix")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    guides = [parse_guide(g) for g in args.guide]
    structure = None
    if args.structure_json:
        sp = Path(args.structure_json)
        structure = _normalize_structure(
            json.loads(sp.read_text(encoding="utf-8")), sp.resolve().parent)
    sample_stem = _clean_stem(Path(args.sample).stem)
    stem = args.stem or f"{sample_stem}_paper"
    make_paper_figure(
        sample=args.sample,
        absorber=args.absorber,
        refs=[(label, path) for label, path in args.ref],
        sample_label=args.sample_label,
        edge=args.edge,
        kmin=args.kmin,
        kmax=args.kmax,
        kweight=args.kweight,
        dk=args.dk,
        rbkg=args.rbkg,
        xanes_window=tuple(args.xanes_window),
        ft_guides=guides,
        fit=args.fit_json,
        fit_kweight=args.fit_kweight,
        structure=structure,
        strict_disclosure=args.strict_disclosure,
        fit_r_plot=(tuple(args.fit_r_plot) if args.fit_r_plot else None),
        rmax_plot=args.rmax_plot,
        shade_rbkg=not args.no_rbkg_shade,
        title=args.title,
        out=args.out,
        stem=stem,
        dpi=args.dpi,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
