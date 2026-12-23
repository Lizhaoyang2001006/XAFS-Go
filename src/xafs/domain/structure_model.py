# -*- coding: utf-8 -*-
"""structure_model.py - Structure model and provenance validation for formal CN analysis (P0a).

Design boundaries
-----------------
P0a defines only the minimal contract controlling whether a structure model may enter
formal CN quantification:

- Diagnostic fitting continues to use existing motif/L1 paths unaffected.
- Formal CN explicitly requires a ``StructureModel``.
- P0a neither computes N₀, nor runs fixed-N consistency checks, nor emits formal N values.
- Only models with ``provenance_status == "verified_source_cif"`` and a matching CIF
  SHA-256 hash may advance to subsequent stages (P0b/P2 implement full gates).

Conservative by design: missing source CIF, SHA-256, or absorbing site always returns
a rejection code instead of guessing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from motif_provenance import (
    CRYSTAL_SOURCE_TYPES,
    classify_motif,
    is_generated_cif,
    sha256_file,
)
from xafs_core import XAFSError


class CNError(XAFSError):
    """Expected error in the formal CN chain; ``code`` carries a machine-readable rejection reason."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__("CN", f"{code}: {message}")


@dataclass
class ShellN0:
    """Reference coordination number for a single CN shell.

        ``n0_members`` records constituent subshells for P2 Rayleigh grouping review.
    """

    group_id: str
    shell_label: str
    scatterer: str
    r_cif: float
    n0: float
    n0_members: list[dict] = field(default_factory=list)
    sub_rayleigh_grouped: bool = False
    merge_reason: str | None = None


@dataclass
class StructureEdit:
    """Explicit edit record against a source CIF; P0a defines the schema only without executing edits."""

    op: str
    site: str
    old_value: object
    new_value: object
    reason: str
    approved_by: str
    timestamp: str


@dataclass
class StructureModel:
    """Structure model used for formal CN quantification.

        ``source_cif`` is the actual CIF used to compute N₀. A motif's own ``cif_path`` may
        be placed here only after promotion to ``verified_source_cif``.
    """

    model_id: str
    absorber: str
    absorber_site: str | None = None
    model_level: str = "prototype"
    source_type: str = "none"
    source_ref: str | None = None
    source_cif: str | None = None
    source_cif_sha256: str | None = None
    cell: dict | None = None
    spacegroup: str | None = None
    asym_sites: list | None = None
    cif_path: str | None = None
    occupancy_policy: str = "rejected"
    edits: list[StructureEdit] = field(default_factory=list)
    assumptions: dict = field(default_factory=dict)
    n0_shells: list[ShellN0] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    provenance_status: str = "unverified"

    def to_json(self) -> dict:
        """Convert to a JSON-serializable plain dict (no Path/ndarray objects)."""
        return asdict(self)


def model_from_motif(motif, *, source_type: str | None = None,
                     source_ref: str | None = None,
                     source_cif_sha256: str | None = None,
                     absorber_site: str | None = None,
                     occupancy_policy: str | None = None,
                     model_level: str | None = None) -> StructureModel:
    """Build a ``StructureModel`` from a motif using classification rules in ``motif_provenance``.

        From P0b onward, promotion to ``verified_source_cif`` is possible only when
        ``Motif.cif_path`` points to an external real CIF (outside ``_structure_lib/<el>/_cif/``).
        On-the-fly generated CIFs never populate ``source_cif``.
    """
    src = dict(getattr(motif, "source", None) or {})
    fields = classify_motif(motif)
    real_cif = fields["_source_cif"]

    src_type = (source_type or src.get("type") or "none")
    ref = (source_ref if source_ref is not None
           else fields["source_ref"])
    site = (absorber_site if absorber_site is not None
            else fields["absorber_site"])
    sha = (source_cif_sha256 if source_cif_sha256 is not None
           else fields["source_cif_sha256"])
    status = fields["provenance_status"]
    level = model_level if model_level is not None else fields["model_level"]



    is_crystal = getattr(motif, "kind", None) == "crystal"
    if is_crystal and real_cif is not None and sha and site:
        status = "verified_source_cif"
        if level not in ("crystal_cif", "crystal_edited"):
            level = "crystal_edited" if fields.get("edits") else "crystal_cif"
    elif status == "verified_source_cif":
        status = "unverified"
        level = "prototype"

    if status != "verified_source_cif":
        sha = None
    if src_type not in CRYSTAL_SOURCE_TYPES and status == "verified_source_cif":
        src_type = "user_cif"

    if occupancy_policy is None:
        occupancy_policy = fields["occupancy_source"]

    shells: list[ShellN0] = []
    for i, shell in enumerate(getattr(motif, "shell_expect", None) or []):
        element = str(shell.get("el", "?"))
        r_cif = float(shell.get("r", 0.0))
        n_occ_val = shell.get("n_occ")
        n0_val = float(n_occ_val if n_occ_val is not None else shell.get("n", 0.0))
        shells.append(ShellN0(
            group_id=f"g{i}",
            shell_label=f"{element}@{r_cif:.3f}",
            scatterer=element,
            r_cif=r_cif,
            n0=n0_val,
            n0_members=[dict(shell)],
        ))

    warnings: list[str] = []
    if status != "verified_source_cif":
        warnings.append(
            f"P0b provenance classification: provenance_status={status!r}, "
            "not eligible for the formal CN table")
    if fields["_has_generated_cif"]:
        warnings.append(
            "motif _cif files are generated on the fly by structure_lib and "
            "cannot be used as source_cif")

    return StructureModel(
        model_id=str(getattr(motif, "id", "unknown")),
        absorber=str(getattr(motif, "absorber", "")),
        absorber_site=site,
        model_level=level,
        source_type=src_type,
        source_ref=str(ref) if ref is not None else None,
        source_cif=real_cif if status == "verified_source_cif" else None,
        source_cif_sha256=sha,
        cell=dict(getattr(motif, "cell", None) or {}) or None,
        spacegroup=getattr(motif, "spacegroup", None),
        asym_sites=(list(getattr(motif, "asym_sites", None) or [])
                    or None),
        cif_path=(str(getattr(motif, "cif_path", None))
                  if getattr(motif, "cif_path", None) else None),
        occupancy_policy=occupancy_policy,
        edits=list(fields.get("edits") or []),
        assumptions={"p0b": "provenance classified; "
                             "formal CN requires verified source CIF"},
        n0_shells=shells,
        warnings=warnings,
        provenance_status=status,
    )


def validate_formal(model: StructureModel | None) -> dict:
    """P0b provenance check for formal CN; returns ``{ok, code, reason}`` without raising.

        Checks only whether the provenance may qualify; CIF gates, occupancies, bond lengths,
        and consistency fitting are enforced in P2.
    """
    if model is None:
        return {"ok": False, "code": "no_cif",
                "reason": "No StructureModel was provided (no qualified structural source)"}
    if model.provenance_status != "verified_source_cif":
        return {
            "ok": False,
            "code": "unverified_source",
            "reason": (f"provenance_status={model.provenance_status!r}; "
                       "Only verified_source_cif may enter formal CN"),
        }
    if model.model_level not in ("crystal_cif", "crystal_edited"):
        return {
            "ok": False,
            "code": "unverified_source",
            "reason": (f"model_level={model.model_level!r}; "
                       "P0a allows only crystal_cif/crystal_edited"),
        }
    if not model.source_cif:
        return {"ok": False, "code": "no_cif",
                "reason": "Model has no source_cif path"}
    path = Path(model.source_cif)
    if not path.exists():
        return {"ok": False, "code": "source_cif_missing",
                "reason": f"Source CIF does not exist: {path}"}
    if is_generated_cif(path):
        return {
            "ok": False,
            "code": "generated_cif_not_formal",
            "reason": ("source_cif is under _structure_lib/*/_cif/ or carries a generated marker; "
                       "generated CIFs cannot be formal sources"),
        }
    if not model.source_cif_sha256:
        return {"ok": False, "code": "source_hash_missing",
                "reason": "Missing source_cif_sha256; provenance cannot be verified"}
    try:
        actual = sha256_file(path)
    except OSError as exc:
        return {"ok": False, "code": "source_cif_unreadable",
                "reason": f"Failed to read source CIF: {exc}"}
    if actual.lower() != str(model.source_cif_sha256).lower():
        return {
            "ok": False,
            "code": "source_hash_mismatch",
            "reason": ("Current source CIF hash does not match the record: "
                       f"actual={actual} recorded={model.source_cif_sha256}"),
        }
    if not model.absorber_site:
        return {"ok": False, "code": "absorber_site_missing",
                "reason": "Missing explicit absorber_site; multi-site/formal tracks must not auto-select a site"}
    return {"ok": True, "code": None, "reason": None}
