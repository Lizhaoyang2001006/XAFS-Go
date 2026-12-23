# -*- coding: utf-8 -*-
"""cn_table.py -- Formal CN table I/O and refusal-row construction (P0a).

``cn_table.csv`` is the sole authoritative source of formal CN values; diagnostic fitting tables remain in ``xafs_report.export_fit_table`` and must not be conflated.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path

import xafs_writer


SOFTWARE_VERSION = "xafs-cn-p4plus"


CN_TABLE_COLUMNS = [
    "phase_id", "model_level", "source_type", "source_ref",
    "source_cif_sha256", "absorber_site", "shell_group", "shell_label",
    "scatterer", "r_cif", "n0", "n0_members", "n_fit", "n_status",
    "n_ratio", "n_err_formal", "n_err_systematic", "delta_r", "sigma2",
    "delta_e0", "rf", "s02", "s02_source", "s02_calibrated",
    "kmin", "kmax", "kweight", "rmin", "rmax", "n_idp", "n_variables",
    "cn_label", "gate_status", "reject_reason", "flags", "assumptions",
    "data_sha256", "software_version",
]


def _cell(value) -> str:
    """Serialize a table cell value deterministically to string; map None/NaN to the empty string."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return repr(value)
    return str(value)


def refusal_row(gate_status: str, reject_reason: str, **meta) -> dict:
    """Construct a formal-CN refusal row with all numeric CN columns left empty.

    Refusal rows are not CN claims: ``n_fit`` must be empty, ``gate_status`` records the failing stage, and ``reject_reason`` holds the auditable explanation.
    """
    row = {column: "" for column in CN_TABLE_COLUMNS}
    row["gate_status"] = str(gate_status or "no_cif")
    row["reject_reason"] = str(reject_reason or "No formal CN was generated")
    row["n_status"] = "diagnostic"
    row["cn_label"] = "none"
    row["flags"] = "refused"
    for key, value in meta.items():
        if key in row and value is not None:
            row[key] = value
    return row


def write_cn_table(path: str | Path, rows: list[dict]) -> None:
    """Write the formal CN table using UTF-8 with BOM for direct spreadsheet compatibility."""
    path = Path(path)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=CN_TABLE_COLUMNS,
                            extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: _cell(row.get(column, ""))
                         for column in CN_TABLE_COLUMNS})

    xafs_writer.safe_write_text(path, buf.getvalue(),
                                encoding="utf-8-sig", newline="")


def read_cn_table(path: str | Path) -> list[dict]:
    """Read back the formal CN table with all values preserved as strings for byte-level verification."""
    with Path(path).open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def data_sha256(paths) -> str:
    """Compute a deterministic SHA-256 digest over input data bytes (in order with separators), excluding filenames, paths, timestamps, or temporary directories so provenance hashes remain invariant to file relocation."""
    import xafs_io

    digest = hashlib.sha256()
    for item in paths:
        path, _ = xafs_io.split_scan_spec(item)
        try:
            payload = path.read_bytes()
        except OSError:
            payload = b""
        digest.update(payload)
        digest.update(b"\0")
    return digest.hexdigest()
