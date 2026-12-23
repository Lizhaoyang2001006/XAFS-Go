# -*- coding: utf-8 -*-
"""xafs_writer.py -- unified artifact writer (formatting, overwrite protection, concurrency safety)

Architectural split (decoupling I/O from the monolithic CLI entry point):

    run_xafs.py               CLI parsing, dispatch, orchestration
    xafs_report / xafs_io     Content assembly (metrics, tables, plots, stage state)
    xafs_writer               Serialization, encoding, mkdir, atomic write, backup, locking

Centralizing persistence here enforces two guarantees:

1. Rule 5 (preserve existing user records): overwriting an existing file in
   ``--outdir`` backs up the prior version to ``.backup/<timestamp>/`` before
   replacement so reruns never silently destroy ``*_fit_table.csv``,
   ``*_meta.json``, ``fit.json``, or ``*_report.html``. All directories
   (including temp dirs) follow the same protection semantics.
2. Concurrency safety: writes are serialized with a lock and atomically swapped
   via a temporary file so multi-threaded web callers sharing an ``outdir``
   never emit truncated JSON/CSV files.

All functions return ``Path`` to preserve backward compatibility without
altering any file content format.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable





FIT_HEADER = ["Sample", "Shell", "CN", "R (Å)", "σ² (Å²)",
              "ΔE₀ (eV)", "R-factor"]

PROTECT_EXISTING = True
_WRITE_LOCK = threading.RLock()


def _backup_existing(path: Path) -> Path | None:
    """Copy an existing file into a sibling ``.backup/<timestamp>/`` directory and return the backup path."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest_dir = path.parent / ".backup" / stamp
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / path.name
    shutil.copy2(path, dest)
    return dest


def _prepare(path: Path, protect: bool | None) -> Path | None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    do_protect = PROTECT_EXISTING if protect is None else bool(protect)
    if do_protect and path.exists():
        return _backup_existing(path)
    return None


def _atomic_write(path: Path, text: str, *, encoding: str,
                  newline: str | None) -> None:
    """Write to a same-directory temporary file and swap via ``os.replace`` so readers never see partial files."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding=encoding, newline=newline) as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def safe_write_text(path, text: str, *, encoding: str = "utf-8",
                    newline: str | None = None,
                    protect: bool | None = None) -> Path:
    """Write plain text (HTML, ``feff.inp``, stage text), backing up any existing version first."""
    path = Path(path)
    with _WRITE_LOCK:
        _prepare(path, protect)
        _atomic_write(path, text, encoding=encoding, newline=newline)
    return path


def json_default(obj: Any) -> Any:
    """JSON serializer matching legacy ``xafs_io.write_json`` rules for numpy and ``Path`` objects."""
    import numpy as np

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Cannot serialize {type(obj)}")


def safe_write_json(path, payload: Any, *, default=None,
                    protect: bool | None = None) -> Path:
    """Write stage state, meta, or fit JSON with ``indent=2`` and ``ensure_ascii=False``."""
    path = Path(path)
    text = json.dumps(payload, indent=2, ensure_ascii=False,
                      default=default or json_default)
    return safe_write_text(path, text, encoding="utf-8", protect=protect)


def safe_write_csv(path, header: Iterable[str], rows: Iterable[Iterable[Any]],
                   *, encoding: str = "utf-8-sig",
                   protect: bool | None = None) -> Path:
    """Write CSV with ``utf-8-sig`` encoding for direct Excel and Origin compatibility."""
    import io

    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(list(header))
    writer.writerows([list(r) for r in rows])
    return safe_write_text(path, buf.getvalue(), encoding=encoding,
                           newline="", protect=protect)


@contextmanager
def csv_buffer(path, *, encoding: str = "utf-8-sig",
               protect: bool | None = None):
    """Drop-in replacement for ``open(path, "w", newline="", ...)`` paired with ``csv.writer``.

        Usage::

            with xafs_writer.csv_buffer(path, encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(header)
                w.writerows(rows)

        Buffered content is atomically written and backed up via ``safe_write_text``
        only on normal context exit; exceptions inside the block write nothing so
        partial CSVs are never left behind. Preserves exact newline/encoding bytes.

    """
    import io

    buf = io.StringIO(newline="")
    completed = False
    try:
        yield buf
        completed = True
    finally:
        if completed:
            safe_write_text(Path(path), buf.getvalue(), encoding=encoding,
                            newline="", protect=protect)
        buf.close()


def write_fit_table(rows: list, out, stem: str,
                    *, protect: bool | None = None) -> Path:
    """Write the EXAFS fit parameter table CSV (extracted from ``xafs_report.export_fit_table``).

        Appends an 8th column when C3 values are present, keeping bitwise parity
        with historical outputs.

    """
    has_c3 = any(len(r) > 7 and str(r[7]).strip() for r in rows)
    header = list(FIT_HEADER) + (["C3 (Å³)"] if has_c3 else [])
    body = rows if has_c3 else [r[:7] for r in rows]
    return safe_write_csv(Path(out) / f"{stem}_fit_table.csv",
                          header, body, protect=protect)


def write_columns(path, header: str, column_names: Iterable[str],
                  columns: Iterable[Any], *,
                  protect: bool | None = None) -> Path:
    """Write ASCII column data with ``#`` comment headers and scientific notation matching legacy ``xafs_io``."""
    import numpy as np

    path = Path(path)
    arrays = [np.asarray(c, dtype=float) for c in columns]
    if not arrays:
        raise ValueError(f"{path.name}: no columns")
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError(f"{path.name}: column lengths differ")
    lines = [header if header.endswith("\n") else header + "\n",
             "# " + "  ".join(str(x) for x in column_names) + "\n"]
    lines += ["  ".join(f"{a[i]:.6e}" for a in arrays) + "\n"
              for i in range(n)]
    return safe_write_text(path, "".join(lines), encoding="utf-8",
                           protect=protect)


def write_wide_csv(path, index, index_name: str, series: dict,
                   *, protect: bool | None = None) -> Path:
    """Write a wide-format CSV (one independent-variable column plus one column per spectrum) for Origin import.

        Strictly preserves the user-agreed wide layout rather than converting to long format.

    """
    path = Path(path)
    names = list(series)
    n_idx = len(index)
    for n in names:
        if len(series[n]) != n_idx:
            raise ValueError(f"write_wide_csv: column {n!r} length {len(series[n])} differs from index length {n_idx}")
    lines = [",".join([index_name] + names) + "\n"]
    lines += [",".join([f"{index[i]:.6f}"]
                       + [f"{series[n][i]:.6e}" for n in names]) + "\n"
              for i in range(len(index))]
    return safe_write_text(path, "".join(lines), encoding="utf-8-sig",
                           protect=protect)


def safe_savefig(fig, path, *, protect: bool | None = None, **kwargs) -> Path:
    """Persist a matplotlib figure (PNG/PDF/SVG) with overwrite backup matching text artifact semantics.

        Because ``savefig`` writes binary data, it bypasses ``_atomic_write``: it
        first backs up any existing figure via ``_prepare``, writes to a same-dir
        temp file with explicit format from the target extension (bitwise identical
        to ``fig.savefig(path)``), and atomically swaps via ``os.replace``. Cleans
        up the temp file on error to prevent 0-byte or corrupt outputs (Rule 5).

    """
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    save_kw = dict(kwargs)
    if "format" not in save_kw and path.suffix:
        save_kw["format"] = path.suffix.lstrip(".").lower()
    with _WRITE_LOCK:
        _prepare(path, protect)
        try:
            fig.savefig(tmp, **save_kw)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return path




write_text = safe_write_text
write_json = safe_write_json
write_csv = safe_write_csv
savefig = safe_savefig
