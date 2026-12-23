# -*- coding: utf-8 -*-
"""fdmnes_xanes.py — Independent optional CP2K/CIF -> FDMNES -> XANES overlay helper.

Completely decoupled from the main EXAFS pipeline and physical gates.
Produces Unix-LF FDMNES inputs, optional Slurm/PBS batch templates, and
provenance-tracked experimental-vs-theory XANES overlay figures/CSVs.

This file is project-authored MIT-licensed adapter code. It does not contain,
redistribute, or link the external FDMNES executable or source code. The
inspected reference release is 2026-11-05 from https://fdmnes.neel.cnrs.fr;
see docs/FDMNES.md for required citations and installation instructions.

Usage:
    python scripts/fdmnes_xanes.py prepare model.cif --absorber-symbol Pt \
        --edge L3 --radius 6.0 --mode fdm --scf --relativism \
        --single-atom --scheduler slurm -o fdmnes_jobs/site_a

    python scripts/fdmnes_xanes.py overlay --exp sample_xanes.csv \
        --theory SiteA=site_a_conv.txt --theory SiteB=site_b_conv.txt \
        --norm none -o fdmnes_overlay/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

# External software provenance recorded in generated manifests.  The binary is
# intentionally not bundled; users install it from the official upstream site.
FDMNES_SOFTWARE_NAME = "FDMNES"
FDMNES_OFFICIAL_URL = "https://fdmnes.neel.cnrs.fr"
FDMNES_INSPECTED_RELEASE = "2026-11-05"
FDMNES_REQUIRED_CITATIONS = (
    "Bunau & Joly, J. Phys.: Condens. Matter 21, 345501 (2009), "
    "DOI 10.1088/0953-8984/21/34/345501",
    "Guda et al., J. Chem. Theory Comput. 11, 4512-4521 (2015), "
    "DOI 10.1021/acs.jctc.5b00327 (default FDM/MUMS path)",
    "Amestoy et al., Parallel Computing 32, 136-156 (2006), "
    "DOI 10.1016/j.parco.2005.07.004 (MUMS solver)",
)


def _fdmnes_provenance() -> dict[str, Any]:
    """Return external-software attribution for FDMNES-related manifests."""
    return {
        "name": FDMNES_SOFTWARE_NAME,
        "official_url": FDMNES_OFFICIAL_URL,
        "inspected_reference_release": FDMNES_INSPECTED_RELEASE,
        "binary_bundled": False,
        "code_embedded_in_repository": False,
        "required_citations": list(FDMNES_REQUIRED_CITATIONS),
        "note": ("scripts/fdmnes_xanes.py is an independent adapter; install "
                 "FDMNES separately from the official upstream site."),
    }

# Atomic numbers Z=1..98 (matches FDMNES element codes).
_SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
)
ATOMIC_Z = {sym: idx + 1 for idx, sym in enumerate(_SYMBOLS)}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lattice_vectors(a: float, b: float, c: float,
                     alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Return 3x3 matrix whose rows are lattice vectors (a, b, c) in Å."""
    ar, br, gr = np.deg2rad([alpha, beta, gamma])
    ca, cb, cg = np.cos([ar, br, gr])
    sg = math.sin(gr)
    if sg <= 1e-8:
        raise ValueError("Invalid unit-cell angles (sin(gamma) <= 0)")
    va = np.array([a, 0.0, 0.0], dtype=float)
    vb = np.array([b * cg, b * sg, 0.0], dtype=float)
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz_sq = c * c - cx * cx - cy * cy
    if cz_sq <= 0.0:
        raise ValueError("Invalid unit-cell angles (negative cell volume^2)")
    vc = np.array([cx, cy, math.sqrt(cz_sq)], dtype=float)
    return np.vstack([va, vb, vc])


def _parse_xyz(path: Path, cell: tuple[float, ...] | None
               ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read XYZ (including extended XYZ Lattice='...') with explicit or header cell."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"XYZ file too short: {path}")
    n_atoms = int(lines[0].strip())
    comment = lines[1]
    lat_mat = None
    if cell is not None:
        if len(cell) != 6:
            raise ValueError("--cell requires 6 numbers: a b c alpha beta gamma")
        lat_mat = _lattice_vectors(*[float(v) for v in cell])
    else:
        m = re.search(r'Lattice\s*=\s*"([^"]+)"', comment)
        if m:
            vals = [float(v) for v in m.group(1).split()]
            if len(vals) != 9:
                raise ValueError("Extended XYZ Lattice must have 9 floats")
            lat_mat = np.asarray(vals, dtype=float).reshape(3, 3)
    if lat_mat is None:
        raise ValueError(
            "Periodic cell missing for XYZ input; pass --cell a b c alpha beta gamma "
            "or provide extended XYZ Lattice=\"...\" header")

    symbols: list[str] = []
    coords: list[list[float]] = []
    for line in lines[2:2 + n_atoms]:
        parts = line.split()
        if len(parts) < 4:
            continue
        sym = parts[0].strip().capitalize()
        if sym not in ATOMIC_Z:
            raise ValueError(f"Unknown element symbol in XYZ: {sym!r}")
        symbols.append(sym)
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(symbols) != n_atoms:
        raise ValueError(f"XYZ declared {n_atoms} atoms but parsed {len(symbols)}")
    return symbols, np.asarray(coords, dtype=float), lat_mat


def _parse_cif(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read CIF with gemmi and expand full unit-cell symmetry."""
    import gemmi

    doc = gemmi.read_file(str(path))
    block = doc.sole_block()
    cell = gemmi.UnitCell(
        float(block.find_value("_cell_length_a").split("(")[0]),
        float(block.find_value("_cell_length_b").split("(")[0]),
        float(block.find_value("_cell_length_c").split("(")[0]),
        float(block.find_value("_cell_angle_alpha").split("(")[0]),
        float(block.find_value("_cell_angle_beta").split("(")[0]),
        float(block.find_value("_cell_angle_gamma").split("(")[0]),
    )
    lat_mat = _lattice_vectors(
        cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
    st = gemmi.make_small_structure_from_block(block)
    symbols: list[str] = []
    fracs: list[list[float]] = []
    for site in st.get_all_unit_cell_sites():
        sym = site.element.name.strip().capitalize()
        if sym not in ATOMIC_Z:
            continue
        symbols.append(sym)
        fracs.append([float(site.fract.x), float(site.fract.y), float(site.fract.z)])
    if not symbols:
        raise ValueError(f"No valid atomic sites parsed from CIF: {path}")
    coords = np.asarray(fracs, dtype=float) @ lat_mat
    return symbols, coords, lat_mat


def load_periodic_structure(
    path: Path,
    cell: tuple[float, ...] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".cif":
        return _parse_cif(path)
    if suffix in (".xyz", ".extxyz"):
        return _parse_xyz(path, cell)
    raise ValueError(f"Unsupported structure format {suffix!r}; use .cif or .xyz")


def cut_pbc_cluster(
    symbols: list[str],
    coords: np.ndarray,
    lat_mat: np.ndarray,
    absorber_index_1based: int,
    radius: float,
    *,
    drop_image_absorbers: bool = True,
) -> tuple[list[tuple[str, float, float, float, float]], list[dict[str, Any]]]:
    """Build a PBC-wrapped spherical cluster centered on the absorber.

    Returns (cluster_atoms, dropped_images):
      - cluster_atoms: [(sym, x, y, z, dist)] with absorber first at (0, 0, 0).
      - dropped_images: periodic images of the absorber atom excluded when
        ``drop_image_absorbers=True`` (prevents fake M-M scattering in small
        single-atom supercells).
    """
    n = len(symbols)
    idx0 = int(absorber_index_1based) - 1
    if not (0 <= idx0 < n):
        raise ValueError(f"absorber_index={absorber_index_1based} out of range 1..{n}")
    rad = float(radius)
    if not (math.isfinite(rad) and rad > 0.0):
        raise ValueError(f"radius must be positive, got {radius!r}")

    inv_lat = np.linalg.inv(lat_mat)
    center = coords[idx0]
    frac_all = coords @ inv_lat
    frac_center = center @ inv_lat
    # Perpendicular heights determine how many periodic images can enter `radius`.
    recip = np.linalg.inv(lat_mat).T
    heights = 1.0 / np.linalg.norm(recip, axis=1)
    nrep = [max(1, int(math.ceil(rad / h)) + 1) for h in heights]

    cluster: list[tuple[str, float, float, float, float]] = [
        (symbols[idx0], 0.0, 0.0, 0.0, 0.0)
    ]
    dropped: list[dict[str, Any]] = []
    abs_sym = symbols[idx0]
    r_max_sq = rad * rad

    for i in range(n):
        df0 = frac_all[i] - frac_center
        # Wrap base image into [-0.5, 0.5) so search box stays centered.
        df0 = df0 - np.round(df0)
        for na in range(-nrep[0], nrep[0] + 1):
            for nb in range(-nrep[1], nrep[1] + 1):
                for nc in range(-nrep[2], nrep[2] + 1):
                    if i == idx0 and na == 0 and nb == 0 and nc == 0:
                        continue
                    rel = (df0 + np.array([na, nb, nc], dtype=float)) @ lat_mat
                    d2 = float(np.dot(rel, rel))
                    if d2 > r_max_sq or d2 < 1e-8:
                        continue
                    dist = math.sqrt(d2)
                    if drop_image_absorbers and i == idx0:
                        dropped.append({
                            "site_index_1based": i + 1,
                            "symbol": abs_sym,
                            "image": [na, nb, nc],
                            "distance_A": round(dist, 4),
                        })
                        continue
                    cluster.append((
                        symbols[i], float(rel[0]), float(rel[1]), float(rel[2]), dist
                    ))
    cluster.sort(key=lambda row: row[4])
    return cluster, dropped


def render_fdmnes_input(
    *,
    filout: str,
    cluster: list[tuple[str, float, float, float, float]],
    edge: str = "K",
    radius: float = 6.0,
    mode: str = "fdm",
    scf: bool = True,
    relativism: bool = False,
    quadrupole: bool = False,
    energy_range: str = "-10. 0.25 40. 0.5 60.",
    estart: float = -20.0,
) -> str:
    """Render a clean Unix-LF FDMNES input file using Molecule coordinates."""
    edge_u = str(edge).strip().upper()
    if edge_u not in ("K", "L1", "L2", "L3"):
        raise ValueError(f"Unsupported edge={edge!r}; use K, L1, L2, or L3")
    if mode not in ("green", "fdm"):
        raise ValueError(f"Unsupported mode={mode!r}; use green or fdm")
    lines = [
        "! Generated by XAFS-Go scripts/fdmnes_xanes.py (optional standalone workflow)",
        "! Verify DFT structure, absorber site, spin/charge, and cluster radius before publication.",
        "",
        "Filout",
        f"  {filout}",
        "",
        "Range",
        f"  {energy_range}",
        "",
        "Radius",
        f"  {float(radius):.3f}",
        "",
    ]
    if mode == "green":
        lines.append("Green")
    if scf:
        lines.append("SCF")
    if relativism:
        lines.append("Relativism")
    if quadrupole:
        lines.append("Quadrupole")
    if edge_u != "K":
        lines.extend(["", "Edge", f"  {edge_u}"])
    lines.extend([
        "",
        "Absorber",
        "  1",
        "",
        "Molecule",
        "  1  1  1  90  90  90",
    ])
    for sym, x, y, z, dist in cluster:
        lines.append(f"  {ATOMIC_Z[sym]:3d}  {x:11.6f}  {y:11.6f}  {z:11.6f}  ! {sym} d={dist:.4f} A")
    lines.extend([
        "",
        "Convolution",
        "",
        "Estart",
        f"  {float(estart):.2f}",
        "",
        "End",
        "",
    ])
    return "\n".join(lines)


def render_scheduler_script(
    *,
    scheduler: str,
    job_name: str,
    fdmnes_bin: str,
    partition: str = "cpu",
    cpus: int = 1,
    mem: str = "16G",
    walltime: str = "12:00:00",
) -> str:
    if scheduler == "slurm":
        return "\n".join([
            "#!/bin/bash",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --partition={partition}",
            "#SBATCH --nodes=1",
            f"#SBATCH --ntasks={int(cpus)}",
            f"#SBATCH --mem={mem}",
            f"#SBATCH --time={walltime}",
            f"#SBATCH --output={job_name}.%j.out",
            f"#SBATCH --error={job_name}.%j.err",
            "",
            'set -euo pipefail',
            'cd "${SLURM_SUBMIT_DIR:-$PWD}"',
            f'FDMNES_BIN="{fdmnes_bin}"',
            'echo "[FDMNES] start $(date -Is) on $(hostname)"',
            '"$FDMNES_BIN"',
            'echo "[FDMNES] done  $(date -Is)"',
            "",
        ])
    if scheduler == "pbs":
        return "\n".join([
            "#!/bin/bash",
            f"#PBS -N {job_name}",
            f"#PBS -q {partition}",
            f"#PBS -l nodes=1:ppn={int(cpus)},mem={mem},walltime={walltime}",
            "#PBS -j oe",
            "",
            "set -euo pipefail",
            'cd "${PBS_O_WORKDIR:-$PWD}"',
            f'FDMNES_BIN="{fdmnes_bin}"',
            'echo "[FDMNES] start $(date -Is) on $(hostname)"',
            '"$FDMNES_BIN"',
            'echo "[FDMNES] done  $(date -Is)"',
            "",
        ])
    raise ValueError(f"Unsupported scheduler={scheduler!r}")


def _read_two_col_spectrum(path: Path, x_col: str | None = None,
                           y_col: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    text = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    # CSV with header (e.g. XAFS-Go <stem>_xanes.csv)
    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(text)
        fields = [str(f).strip() for f in (reader.fieldnames or [])]
        xk = x_col or next((c for c in ("energy_eV", "energy", "E(eV)") if c in fields), fields[0])
        yk = y_col or next((c for c in ("mu_flat", "mu_norm", "mu") if c in fields), fields[1])
        xs, ys = [], []
        for row in reader:
            try:
                xs.append(float(row[xk]))
                ys.append(float(row[yk]))
            except (KeyError, TypeError, ValueError):
                continue
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    # Whitespace ASCII (e.g. FDMNES *_conv.txt, <stem>_mu.dat)
    xs, ys = [], []
    for line in text:
        s = line.strip()
        if not s or s.startswith(("#", "!")):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        try:
            xv, yv = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        xs.append(xv)
        ys.append(yv)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _normalize_post_edge(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale spectrum by the median intensity of its upper 20% energy tail."""
    if x.size < 5:
        return y.copy(), 1.0
    order = np.argsort(x)
    ys = y[order]
    tail = ys[int(0.8 * ys.size):]
    scale = float(np.nanmedian(tail))
    if not (math.isfinite(scale) and abs(scale) > 1e-12):
        raise ValueError("Post-edge tail median is zero or non-finite; cannot normalize")
    return y / scale, scale


def _parse_kv(items: list[str] | None, *, float_val: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in (items or []):
        if "=" not in item:
            raise ValueError(f"Expected LABEL=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip()) if float_val else v.strip()
    return out


def cmd_prepare(args: argparse.Namespace) -> int:
    struct_path = Path(args.structure)
    cell = tuple(args.cell) if args.cell else None
    symbols, coords, lat_mat = load_periodic_structure(struct_path, cell=cell)

    if args.absorber_index is not None:
        abs_idx = int(args.absorber_index)
    elif args.absorber_symbol:
        target = args.absorber_symbol.strip().capitalize()
        matches = [i + 1 for i, s in enumerate(symbols) if s == target]
        if not matches:
            raise ValueError(f"Element {target!r} not found in {struct_path}")
        abs_idx = matches[0]
        if len(matches) > 1:
            print(f"[warn] Multiple {target} sites found {matches[:8]}; using site {abs_idx}")
    else:
        raise ValueError("Provide --absorber-index or --absorber-symbol")

    cluster, dropped = cut_pbc_cluster(
        symbols, coords, lat_mat, abs_idx, float(args.radius),
        drop_image_absorbers=bool(args.drop_image_absorbers),
    )
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or struct_path.stem
    inp_name = f"{stem}.txt"
    inp_text = render_fdmnes_input(
        filout=stem, cluster=cluster, edge=args.edge,
        radius=float(args.radius), mode=args.mode, scf=bool(args.scf),
        relativism=bool(args.relativism), quadrupole=bool(args.quadrupole),
        energy_range=args.energy_range, estart=float(args.estart),
    )
    (outdir / inp_name).write_text(inp_text, encoding="utf-8", newline="\n")
    (outdir / "fdmfile.txt").write_text(f"1\n{inp_name}\n", encoding="utf-8", newline="\n")

    job_path = None
    if args.scheduler != "none":
        ext = "slurm" if args.scheduler == "slurm" else "pbs"
        job_path = outdir / f"{stem}.{ext}"
        job_text = render_scheduler_script(
            scheduler=args.scheduler, job_name=stem, fdmnes_bin=args.fdmnes_bin,
            partition=args.partition, cpus=args.cpus, mem=args.mem,
            walltime=args.walltime,
        )
        job_path.write_text(job_text, encoding="utf-8", newline="\n")

    manifest = {
        "tool": "scripts/fdmnes_xanes.py",
        "command": "prepare",
        "fdmnes_software": _fdmnes_provenance(),
        "input_structure": struct_path.name,
        "input_sha256": _sha256_file(struct_path),
        "absorber_index_1based": abs_idx,
        "absorber_symbol": symbols[abs_idx - 1],
        "edge": str(args.edge).upper(),
        "mode": args.mode,
        "scf": bool(args.scf),
        "relativism": bool(args.relativism),
        "quadrupole": bool(args.quadrupole),
        "radius_A": float(args.radius),
        "energy_range": args.energy_range,
        "estart_eV": float(args.estart),
        "n_cluster_atoms": len(cluster),
        "drop_image_absorbers": bool(args.drop_image_absorbers),
        "dropped_image_absorbers": dropped,
        "outputs": {
            "fdmfile": "fdmfile.txt",
            "input": inp_name,
            "scheduler_script": (job_path.name if job_path is not None else None),
        },
        "note": "Preparation only; no FDMNES simulation has been executed yet.",
    }
    (outdir / f"{stem}_prepare_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8", newline="\n",
    )
    print(f"Prepared FDMNES job in {outdir}: {len(cluster)} atoms "
          f"(dropped {len(dropped)} periodic absorber images)")
    return 0


def cmd_overlay(args: argparse.Namespace) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp_path = Path(args.exp)
    th_map = _parse_kv(args.theory, float_val=False)
    if not th_map:
        raise ValueError("Provide at least one --theory LABEL=PATH")
    shift_map = _parse_kv(args.shift, float_val=True)

    ex, ey_raw = _read_two_col_spectrum(exp_path, x_col=args.exp_x, y_col=args.exp_y)
    ord_e = np.argsort(ex)
    ex, ey_raw = ex[ord_e], ey_raw[ord_e]
    if ex.size < 5:
        raise ValueError(f"Too few points in experimental spectrum: {exp_path}")

    exp_scale = 1.0
    if args.norm == "post_edge":
        ey_plot, exp_scale = _normalize_post_edge(ex, ey_raw)
    else:
        ey_plot = ey_raw.copy()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or exp_path.stem

    # Determine common overlap grid after shifting each theory curve.
    curves: list[dict[str, Any]] = []
    for label, pstr in th_map.items():
        tp = Path(pstr)
        tx, ty_raw = _read_two_col_spectrum(tp)
        ord_t = np.argsort(tx)
        tx, ty_raw = tx[ord_t], ty_raw[ord_t]
        if tx.size < 5:
            raise ValueError(f"Too few points in theory spectrum: {tp}")
        th_scale = 1.0
        ty_norm = ty_raw.copy()
        if args.norm == "post_edge":
            ty_norm, th_scale = _normalize_post_edge(tx, ty_raw)
        if label in shift_map:
            shift_eV = float(shift_map[label])
            shift_mode = "explicit"
        else:
            # Align theory white-line peak energy to experimental white-line peak.
            shift_eV = float(ex[int(np.argmax(ey_plot))] - tx[int(np.argmax(ty_norm))])
            shift_mode = "auto_peak_align"
        curves.append({
            "label": label, "path": tp, "sha256": _sha256_file(tp),
            "tx_raw": tx, "tx_shifted": tx + shift_eV,
            "ty_raw": ty_raw, "ty_plot": ty_norm,
            "scale_factor": th_scale, "shift_eV": shift_eV,
            "shift_mode": shift_mode,
        })

    lo = max([float(ex.min())] + [float(c["tx_shifted"].min()) for c in curves])
    hi = min([float(ex.max())] + [float(c["tx_shifted"].max()) for c in curves])
    if args.window:
        wlo, whi = [float(v) for v in args.window.split(",")]
        lo, hi = max(lo, wlo), min(hi, whi)
    if hi - lo <= 1.0:
        raise ValueError(f"No valid energy overlap window ([{lo:.2f}, {hi:.2f}] eV)")

    grid = ex[(ex >= lo) & (ex <= hi)]
    y_exp_raw_g = np.interp(grid, ex, ey_raw)
    y_exp_g = np.interp(grid, ex, ey_plot)
    denom = float(np.sum(y_exp_g ** 2))

    # Preserve unmodified *_Raw columns alongside plotted/normalized columns.
    csv_header = ["energy_eV", "exp_Raw", "exp_Plotted"]
    csv_cols = [grid, y_exp_raw_g, y_exp_g]
    metrics: dict[str, Any] = {}
    offset = float(args.offset)

    fig, ax = plt.subplots(figsize=(7.6, 4.8 + 0.5 * max(0, len(curves) - 1)))
    for i, c in enumerate(curves):
        y_th_raw_g = np.interp(grid, c["tx_shifted"], c["ty_raw"])
        y_th_g = np.interp(grid, c["tx_shifted"], c["ty_plot"])
        resid = y_exp_g - y_th_g
        mse = float(np.mean(resid ** 2))
        rf = float(np.sum(resid ** 2) / denom) if denom > 0 else float("nan")
        y_off = i * offset
        ax.plot(grid, y_exp_g + y_off, color="#b22222", lw=1.6,
                label=("Exp" if i == 0 else None))
        lbl = f"{c['label']} (dE={c['shift_eV']:+.2f} eV, Rf={rf:.4f})"
        if args.norm == "post_edge":
            lbl += f" [norm /{c['scale_factor']:.3g}]"
        if offset != 0.0 and i > 0:
            lbl += f" [+{y_off:.2f} offset]"
        ax.plot(grid, y_th_g + y_off, color="#1f4e79", ls="--", lw=1.4, label=lbl)
        csv_header.extend([
            f"{c['label']}_Raw", f"{c['label']}_Plotted",
        ])
        csv_cols.extend([y_th_raw_g, y_th_g])
        metrics[c["label"]] = {
            "source_file": c["path"].name,
            "sha256": c["sha256"],
            "shift_eV": round(c["shift_eV"], 4),
            "shift_mode": c["shift_mode"],
            "norm_scale_factor": round(c["scale_factor"], 6),
            "mse": mse,
            "r_factor": rf,
        }

    notes = [f"norm={args.norm}"]
    if args.norm == "post_edge":
        notes.append(f"exp /{exp_scale:.3g}, upper-20% tail median")
    if offset != 0.0:
        notes.append(f"vertical offset={offset:.2f}")
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel("Normalized absorption (a.u.)" if args.norm == "post_edge"
                  else "Absorption (raw units)")
    ax.set_title(f"Experiment vs FDMNES XANES ({'; '.join(notes)})")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()

    png_path = outdir / f"{stem}_fdmnes_overlay.png"
    csv_path = outdir / f"{stem}_fdmnes_overlay.csv"
    man_path = outdir / f"{stem}_fdmnes_manifest.json"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(csv_header)
        for j in range(grid.size):
            w.writerow([f"{float(col[j]):.8g}" for col in csv_cols])

    manifest = {
        "tool": "scripts/fdmnes_xanes.py",
        "command": "overlay",
        "fdmnes_software": _fdmnes_provenance(),
        "experimental_file": exp_path.name,
        "experimental_sha256": _sha256_file(exp_path),
        "overlap_window_eV": [round(lo, 4), round(hi, 4)],
        "normalization": args.norm,
        "exp_norm_scale_factor": round(exp_scale, 6),
        "vertical_offset": offset,
        "raw_columns_preserved": True,
        "theories": metrics,
        "outputs": {
            "csv": csv_path.name,
            "png": png_path.name,
        },
        "note": ("Visual/shape fingerprint comparison only; does not alter EXAFS "
                 "qualification or prove uniqueness of an unknown interface site."),
    }
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                        encoding="utf-8", newline="\n")
    print(f"Wrote overlay outputs to {outdir}: {csv_path.name}, {png_path.name}, {man_path.name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Optional standalone CP2K/CIF -> FDMNES -> XANES overlay helper")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="Build PBC cluster, FDMNES input, and optional HPC script")
    sp.add_argument("structure", help="CP2K/DFT .cif or .xyz file")
    sp.add_argument("--cell", nargs=6, type=float, default=None,
                    metavar=("A", "B", "C", "ALPHA", "BETA", "GAMMA"),
                    help="Unit cell for plain .xyz inputs (Å and degrees)")
    sp.add_argument("--absorber-index", type=int, default=None,
                    help="1-based absorber atom index")
    sp.add_argument("--absorber-symbol", default=None,
                    help="Absorber element symbol (picks first site if multiple)")
    sp.add_argument("--edge", default="K", choices=["K", "L1", "L2", "L3"])
    sp.add_argument("--radius", type=float, default=6.0)
    sp.add_argument("--mode", default="fdm", choices=["green", "fdm"])
    sp.add_argument("--scf", action="store_true")
    sp.add_argument("--relativism", action="store_true")
    sp.add_argument("--quadrupole", action="store_true")
    sp.add_argument("--energy-range", default="-10. 0.25 40. 0.5 60.")
    sp.add_argument("--estart", type=float, default=-20.0)
    sp.add_argument("--drop-image-absorbers", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Drop periodic images of the central absorber inside radius "
                         "(recommended for SAC/isolated-site models)")
    sp.add_argument("--scheduler", default="none", choices=["none", "slurm", "pbs"])
    sp.add_argument("--fdmnes-bin", default="fdmnes_linux")
    sp.add_argument("--partition", default="cpu")
    sp.add_argument("--cpus", type=int, default=1)
    sp.add_argument("--mem", default="16G")
    sp.add_argument("--walltime", default="12:00:00")
    sp.add_argument("--stem", default=None)
    sp.add_argument("-o", "--outdir", default="fdmnes_job")
    sp.set_defaults(func=cmd_prepare)

    so = sub.add_parser("overlay", help="Compare FDMNES *_conv.txt with experimental XANES")
    so.add_argument("--exp", required=True, help="Experimental <stem>_xanes.csv or 2-col file")
    so.add_argument("--exp-x", default=None)
    so.add_argument("--exp-y", default=None)
    so.add_argument("--theory", action="append", required=True,
                    help="LABEL=PATH to FDMNES *_conv.txt (repeatable)")
    so.add_argument("--shift", action="append", default=None,
                    help="Optional explicit LABEL=dE_eV rigid shift (default: peak align)")
    so.add_argument("--window", default=None, help="Overlap window 'emin,emax' in eV")
    so.add_argument("--norm", default="none", choices=["none", "post_edge"],
                    help="Normalization mode (default: none; post_edge explicitly labeled)")
    so.add_argument("--offset", type=float, default=0.0,
                    help="Explicit vertical offset between theory curves (default: 0)")
    so.add_argument("--stem", default=None)
    so.add_argument("-o", "--outdir", default="fdmnes_overlay")
    so.set_defaults(func=cmd_overlay)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
