# -*- coding: utf-8 -*-
"""absorber.py - Absorber element configuration (single entry point for element generalization).
============================================================================================
Core numerics (athena/artemis/larch_wt) are element-agnostic; all element-specific
parameters reside here:

    symbol        element symbol
    edge          absorption edge ("K" / "L3")
    e0_edge       nominal edge energy (eV), initial E0 and alignment reference
    s02           calibrated S₀² value; **None = uncalibrated**, in which case automatic
                  CN fitting must refuse to run (S₀² and N are completely correlated)
    kmax_ceiling  k upper limit (Å⁻¹); L edges are hard-truncated by the next edge
                  (e.g., Pt L₃ by L₂), while K edges use practical SNR limits
    next_edge     (name, energy) tuple for the next edge, for diagnostics

Onboarding a new element:
    1. Add edge energy to the table (s02=None).
    2. Measure a standard (metal foil or known crystal), calibrate s02, and record it.
    3. Add motifs under ``_structure_lib/<symbol>/``.
    Zero core-code modifications should be required.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from xafs_core import K2, XAFSConfigError


@dataclass(frozen=True)
class AbsorberConfig:
    symbol: str
    z: int
    edge: str
    e0_edge: float
    s02: float | None
    kmax_ceiling: float
    next_edge: tuple | None = None

    @property
    def calibrated(self) -> bool:
        return self.s02 is not None




ABSORBERS = {





    "Fe": AbsorberConfig("Fe", 26, "K", 7112.0, 0.803, 15.0),
    "Co": AbsorberConfig("Co", 27, "K", 7709.0, 0.7308, 15.0),

    "Ni": AbsorberConfig("Ni", 28, "K", 8333.0, 0.7795, 15.0),

    "Cu": AbsorberConfig("Cu", 29, "K", 8979.0, 0.8670, 15.0),

    "Pt": AbsorberConfig("Pt", 78, "L3", 11564.0, 0.8075, 16.0,

                         next_edge=("L2", 13273.0)),


    "Cr": AbsorberConfig("Cr", 24, "K", 5989.0, None, 15.0),
    "Mn": AbsorberConfig("Mn", 25, "K", 6539.0, None, 15.0),
    "Zn": AbsorberConfig("Zn", 30, "K", 9659.0, None, 15.0),
    "Mo": AbsorberConfig("Mo", 42, "K", 20000.0, None, 16.0),
    "Ru": AbsorberConfig("Ru", 44, "K", 22117.0, None, 16.0),
    "Rh": AbsorberConfig("Rh", 45, "K", 23220.0, None, 16.0),
    "Pd": AbsorberConfig("Pd", 46, "K", 24350.0, None, 16.0),
    "Ag": AbsorberConfig("Ag", 47, "K", 25514.0, None, 16.0),
    "Ir": AbsorberConfig("Ir", 77, "L3", 11215.0, None, 16.0,
                         next_edge=("L2", 12824.0)),
    "Au": AbsorberConfig("Au", 79, "L3", 11919.0, None, 16.0,
                         next_edge=("L2", 13734.0)),

    # k_max = sqrt(K2·ΔE) = sqrt(0.2624685×441) = 10.76 Å⁻¹.


    "Ce": AbsorberConfig("Ce", 58, "L3", 5723.0, None, 10.2,
                         next_edge=("L2", 6164.0)),
    "U": AbsorberConfig("U", 92, "L3", 17166.0, None, 16.0,
                        next_edge=("L2", 20948.0)),
}




_FLUORESCENCE_LINES = {"K": "Ka", "L3": "La", "L2": "Lb1", "L1": "Lb3"}


def default_fluorescence_line(edge: str) -> str:
    try:
        return _FLUORESCENCE_LINES[edge.upper()]
    except KeyError:
        raise XAFSConfigError(
            "S4.5", f"Edge {edge} has no default fluorescence line; use --self-absorption-line "
                    f"to specify one explicitly (K->Ka, L3->La, L2->Lb1, L1->Lb3)") from None


def physical_kmax_limit(symbol: str, *, safety_eV: float = 0.0) -> float | None:
    """Derive the physical upper limit of the photoelectron wavevector k (Å⁻¹) from the next absorption edge.

        From kinetic energy ``E - E0 = ħ²k²/(2m_e)``, i.e., ``k = sqrt(K2·(E − E0))`` with
        ``K2 = 2m_e/ħ² = 0.2624685 Å⁻²·eV⁻¹``. L3 edges are hard-truncated by the adjacent L2 edge:
        data beyond ``E(L2)`` contains the next edge step and white line, leaving low-frequency
        background unremovable by AUTOBK.

        Example: Ce L3 (5723 eV) -> L2 (6164 eV), ΔE = 441 eV,
        ``k_max = sqrt(0.2624685 × 441) = 10.76 Å⁻¹``.

        Returns ``None`` for K edges without ``next_edge``, leaving truncation to data quality
        and the static ``kmax_ceiling``.
    """
    cfg = get_absorber(symbol)
    if cfg.next_edge is None:
        return None
    delta = float(cfg.next_edge[1]) - float(cfg.e0_edge) - float(safety_eV)
    if delta <= 0.0:
        return 0.0
    return float(math.sqrt(K2 * delta))


def effective_kmax_limit(symbol: str) -> float:
    """Return the production maximum k: ``min(static kmax_ceiling, physical limit)``.

        The static ``kmax_ceiling`` reflects practical SNR degradation while the physical limit
        enforces the hard next-edge boundary. Both constraints must hold simultaneously.
    """
    cfg = get_absorber(symbol)
    phys = physical_kmax_limit(symbol)
    return float(min(cfg.kmax_ceiling, phys)) if phys is not None \
        else float(cfg.kmax_ceiling)


def get_absorber(symbol: str) -> AbsorberConfig:
    """Look up configuration by element symbol; raise explicitly for unlisted elements instead of guessing parameters."""
    key = symbol.strip().capitalize()
    if key not in ABSORBERS:
        raise XAFSConfigError(
            "absorber", f"Element {symbol} is not configured. Available: {sorted(ABSORBERS)}. "
                        f"Add new elements through the documented absorber.py workflow")
    return ABSORBERS[key]





S02_CHEMICAL_STATES: dict[str, dict[str, float]] = {
    "Fe": {"metal": 0.6566},
}


def resolve_s02(symbol: str, chemical_state: str | None = None) -> float | None:
    """Resolve elemental S₀²; ``chemical_state=None`` equals ``get_absorber().s02``.

        Chemical-state overrides are explicit opt-in and never modify the static table.
        Unknown states or missing calibrations raise ``XAFSConfigError`` without silent fallback.
    """
    cfg = get_absorber(symbol)
    if chemical_state is None:
        return cfg.s02
    state = str(chemical_state).strip().lower()
    states = S02_CHEMICAL_STATES.get(cfg.symbol, {})
    if state not in states:
        available = ", ".join(sorted(states)) or "none"
        raise XAFSConfigError(
            "absorber",
            f"{cfg.symbol} has no S0^2 calibration for chemical state {chemical_state!r}; "
            f"available states: {available}. Supply --s02 explicitly for uncalibrated elements")
    return states[state]


def resolve_s02_spec(symbol: str, spec: str | None
                     ) -> tuple[float | None, str | None]:
    """Parse a CLI chemical-state expression and return ``(s02, source)``.

        Supported syntaxes:
        - ``metal``: global state applied to the current element (errors if uncalibrated).
        - ``Fe=metal,Co=metal``: per-element mapping; returns ``(None, None)`` if the current
          element is absent so the caller falls through to T5/static-table precedence.
    """
    if spec is None or not str(spec).strip():
        return None, None
    text = str(spec).strip()
    cfg = get_absorber(symbol)
    if "=" not in text:
        return (resolve_s02(cfg.symbol, text),
                f"chemical_state:{cfg.symbol}={text.strip().lower()}")
    mapping: dict[str, str] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise XAFSConfigError(
                "absorber",
                f"Mixed --chemical-state format: {text!r}; use either "
                f"'metal' or 'Fe=metal,Co=metal' consistently")
        key, state = part.split("=", 1)
        try:
            el = get_absorber(key).symbol
        except XAFSConfigError:
            raise XAFSConfigError(
                "absorber", f"--chemical-state unknown element: {key!r}") from None
        mapping[el] = state.strip().lower()
    state = mapping.get(cfg.symbol)
    if state is None:
        return None, None
    return (resolve_s02(cfg.symbol, state),
            f"chemical_state:{cfg.symbol}={state}")
