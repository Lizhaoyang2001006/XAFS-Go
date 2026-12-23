# -*- coding: utf-8 -*-
"""run_ci.py - Cross-platform CI entry point (py_compile, regression suite, and unit tests).
=======================================================================================
Why this exists:
    Running ``unittest`` directly in PowerShell treats stderr as an error, and
    GitHub Actions, local shells, and servers use different shells. This script
    invokes each step via ``subprocess``, captures output and duration, and exits
    non-zero on any failure.

Usage:
    python run_ci.py               # py_compile + regression_test.py + targeted unittest
    python run_ci.py --quick       # py_compile + targeted/new contract unittest (~30 s)
    python run_ci.py --json-only   # suppress subprocess stdout (write reports only)

Artifacts:
    ci_report.json   machine-readable (steps, elapsed time, exit code, output tail)
    ci_report.md     human-readable summary (ready to paste into PRs)

Exit code: 0 if all steps pass; 1 if any step fails.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from importlib import metadata as _metadata
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_SRC_DIR = ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
import xafs  # noqa: E402,F401
import xafs_writer  # noqa: E402

PY = sys.executable
TAIL_CHARS = 6000


def _run(name: str, cmd: list[str], timeout: int = 3600,
         echo: bool = True) -> dict:
    start = _dt.datetime.now()
    print(f"\n===== {name} =====")
    print("$ " + " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout)
        out = (proc.stdout or "") + (proc.stderr or "")
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or "") if isinstance(exc.stdout, str)
               else "") + f"\n[timeout] exceeded {timeout}s"
        code = 124
    except OSError as exc:
        out = f"[launch error] {exc}"
        code = 127
    elapsed = (_dt.datetime.now() - start).total_seconds()
    if echo and out.strip():
        print(out.strip())
    print(f"--> exit={code}  {elapsed:.1f}s")
    return {"name": name, "cmd": cmd, "exit_code": code,
            "seconds": round(elapsed, 2), "output_tail": out[-TAIL_CHARS:]}


def _compile_step() -> dict:
    """Run py_compile across .py files in the repo root, src/, scripts/, tests/, and tools/ (excluding cache directories)."""
    rel_files = []
    for base, recursive in ((ROOT, False), (ROOT / "src", True),
                            (ROOT / "scripts", False), (ROOT / "tests", False),
                            (ROOT / "tools", False)):
        if not base.is_dir():
            continue
        it = base.rglob("*.py") if recursive else base.glob("*.py")
        for p in sorted(it):
            if p.is_file():
                rel_files.append(p.relative_to(ROOT).as_posix())
    start = _dt.datetime.now()
    print(f"\n===== py_compile ({len(rel_files)} files) =====")
    bad = []
    messages = []
    for name in rel_files:
        proc = subprocess.run(
            [PY, "-m", "py_compile", name], cwd=ROOT,
            capture_output=True, text=True, encoding="utf-8",
            errors="replace")
        if proc.returncode != 0:
            bad.append(name)
            messages.append(f"{name}:\n{proc.stderr or proc.stdout}")
    elapsed = (_dt.datetime.now() - start).total_seconds()
    code = 0 if not bad else 1
    out = "All passed" if not bad else "Failed: " + ", ".join(bad) + "\n" + \
        "\n".join(messages)
    print(out)
    return {"name": "py_compile", "cmd": [PY, "-m", "py_compile", "*.py"],
            "exit_code": code, "seconds": round(elapsed, 2),
            "output_tail": out[-TAIL_CHARS:]}


def _write_reports(steps: list[dict], seconds: float,
                   *, report_dir: Path | None = None,
                   protect: bool = True) -> tuple[Path, Path]:
    versions = {}
    for dist in ("numpy", "scipy", "matplotlib", "xraylarch",
                 "xraydb", "gemmi", "PyYAML", "requests"):
        try:
            versions[dist] = _metadata.version(dist)
        except Exception:  # noqa: BLE001
            versions[dist] = None
    git_commit = None
    git_dirty = None
    try:
        g = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=10)
        if g.returncode == 0:
            git_commit = g.stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, text=True, timeout=10)
        if st.returncode == 0:
            git_dirty = bool(st.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    env = {
        "python": sys.version.split()[0],
        "executable": PY,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    reg = next((s for s in steps if s["name"] == "regression_test.py"), None)
    match = (re.search(r"Ran\s+(\d+)\s+tests?", reg["output_tail"])
             if reg is not None else None)
    n_tests = int(match.group(1)) if match else None
    unit_step = next((s for s in steps if s["name"] == "unit_suites"), None)
    u_match = (re.search(r"Ran\s+(\d+)\s+tests?", unit_step["output_tail"])
               if unit_step is not None else None)
    n_unit = int(u_match.group(1)) if u_match else 0
    ok = all(s["exit_code"] == 0 for s in steps)
    report = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "ok": ok,
        "total_seconds": round(seconds, 2),
        "contract_tests": n_tests,
        "unit_tests": n_unit,
        "environment": env,
        "steps": steps,
    }
    out_dir = Path(report_dir) if report_dir is not None else ROOT
    jpath = out_dir / "ci_report.json"
    xafs_writer.write_json(jpath, report, protect=protect)

    lines = [
        "# XAFS CI Report",
        "",
        f"- Result: **{'PASS' if ok else 'FAIL'}**",
        f"- Time: {report['generated_at']}",
        f"- Total elapsed: {seconds:.1f}s",
        f"- Contract regression: **{n_tests if n_tests is not None else 'unknown'} tests**",
        f"- Focused unit tests: **{n_unit} tests**",
        f"- Environment: Python {env['python']} / {env['platform']}",
        f"- Dependencies: " + ", ".join(f"{k}={v}" for k, v in versions.items()),
        f"- Git: {git_commit or 'unknown'} (dirty={git_dirty})",
        "",
        "| Step | Exit code | Elapsed (s) |",
        "|------|--------|----------|",
    ]
    for s in steps:
        lines.append(f"| {s['name']} | {s['exit_code']} | {s['seconds']} |")
    if not ok:
        lines += ["", "## Failure output", ""]
        for s in steps:
            if s["exit_code"] != 0:
                lines += [f"### {s['name']}", "", "```",
                          s["output_tail"][-3000:], "```", ""]
    mpath = out_dir / "ci_report.md"
    xafs_writer.write_text(mpath, "\n".join(lines) + "\n", encoding="utf-8",
                           protect=protect)
    return jpath, mpath


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    ap = argparse.ArgumentParser(description="XAFS pipeline CI")
    ap.add_argument("--json-only", action="store_true",
                    help="Do not print full subprocess output (write report only)")
    ap.add_argument("--quick", action="store_true",
                    help="Quick mode: run only py_compile and focused unit tests (skip regression_test.py)")
    ap.add_argument("--report-dir", default=None,
                    help="Report output directory (default repository root; avoids polluting workspace .backup/)")
    args = ap.parse_args(argv)
    echo = not args.json_only

    start = _dt.datetime.now()
    steps = [_compile_step()]
    if not args.quick:
        steps.append(_run("regression_test.py",
                          [PY, "regression_test.py"], timeout=3600, echo=echo))
    unit_files = [
        "tests/test_physics_p01_p07.py",
        "tests/test_analytical_probes.py",
        "tests/test_plots_structure.py",
        "tests/test_data_audit.py",
        "tests/test_reliability_contracts.py",
        "tests/test_qualification_process_contracts.py",
    ]
    if (ROOT / "tests" / "test_fdmnes_xanes.py").is_file():
        unit_files.append("tests/test_fdmnes_xanes.py")
    steps.append(_run(
        "unit_suites",
        [PY, "-B", "-m", "unittest", *unit_files],
        timeout=600, echo=echo,
    ))

    seconds = (_dt.datetime.now() - start).total_seconds()
    report_dir = Path(args.report_dir) if args.report_dir else None
    jpath, mpath = _write_reports(
        steps, seconds, report_dir=report_dir,
        protect=(report_dir is None))
    ok = all(s["exit_code"] == 0 for s in steps)
    print(f"\n{'=' * 50}")
    print(f"CI {'PASS' if ok else 'FAIL'}  ({seconds:.1f}s)")
    print(f"  → {jpath}")
    print(f"  → {mpath}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
