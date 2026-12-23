# -*- coding: utf-8 -*-
"""xafs_fit.py -- fitting-chain orchestration (S6.5 structure ID + S7 auto/specified fitting)
========================================================================================
Separates the reduction pipeline (``xafs_pipeline``, S1-S6) from fitting:

    PipelineResult -> S6.5 structure identification
                   -> S7 fitting (confident match or explicit motif)

Key decisions:
  - Non-confident matches (``ambiguous`` / ``partial`` / ``no_match``) default
    to L1 first-shell fitting only; ``allow_ambiguous=True`` permits forced
    Top-1 fitting with an explicit flag in the output.
  - Automatic fitting groups paths by ``Reff`` and scatterer element, merging
    multiple SS paths per shell into a representative path with summed degeneracy
    so fitted N represents total shell coordination (with a warning noting the
    representative-path approximation).
  - S0^2 is drawn strictly from calibrated values in ``absorber.py``;
    uncalibrated elements refuse quantitative CN claims.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

import artemis
import cn_table
import structure_id
import structure_lib
import xafs_writer
from absorber import get_absorber
from structure_model import CNError, StructureModel, validate_formal
from xafs_core import XAFSConfigError, XAFSDataError, XAFSError

# ---- facade: fit_shell_plan.py ----
from fit_shell_plan import (
    _find_motif,
    _ss_rows,
    _collinear_ms_rows,
    _mixture_rows,
    _hetero_branch_row,
    _hetero_shells_in_window,
    _replace_hetero_rows,
    select_shell_paths,
    _orig_select_shell_paths,
    _normalize_c3_paths,
    _s02_calibrated_flag,
    _t5_s02_hint,
    map_n0_to_plan,
    _num,
    CN_SYSTEMATIC_BUDGET,
    SELF_ABSORPTION_HIGH_EDGE_STEP,
    SELF_ABSORPTION_WARN_EDGE_STEP,
)

# ---- facade: fit_conditional_cn.py ----
from fit_conditional_cn import (
    build_conditional_fit_args,
    compute_n_ratio,
    check_n_ratio,
    parse_defect_model,
    check_defect_model,
    _conditional_fit_qualified,
    run_conditional_cn,
    build_formal_cn_block,
    CN_RATIO_OK_LO,
    CN_RATIO_OK_HI,
    CN_RATIO_WARN_LO,
    CN_RATIO_WARN_HI,
)

# ---- facade: fit_multisite_cn.py ----
from fit_multisite_cn import (
    _site_fractional,
    _site_motif_from_model,
    _first_shell_stats,
    MULTI_SITE_BASE_UNRELIABLE,
    downgrade_multi_site_cn,
    _joint_multi_site_conditional_cn,
    run_multi_site_formal_cn,
)

# ---- facade: fit_single.py ----
from fit_single import (
    classify_fluorescence_scan,
    _self_absorption_diag,
    _max_offdiag_correlation,
    systematic_budget,
    _first_shell_cn,
    xanes_exafs_cross_check,
    rdf_table,
    write_rdf_csv,
    make_s02_evidence,
    _formal_cn_meta,
    _attach_single_site_formal_cn,
    fit_identified,
    run,
)


# ----------------------------------------------------------------

#   patch.object(xafs_fit, "name", fake)



# ----------------------------------------------------------------
import sys as _sys
import types as _types

_FACADE_SUBMODULES = ("fit_shell_plan", "fit_conditional_cn",
                      "fit_multisite_cn", "fit_single")


class _FacadeModule(_types.ModuleType):
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name.startswith("__"):
            return
        for _modname in _FACADE_SUBMODULES:
            _mod = _sys.modules.get(_modname)
            if _mod is not None and hasattr(_mod, name):
                setattr(_mod, name, value)


_sys.modules[__name__].__class__ = _FacadeModule
