"""Run CalculiX (ccx) and parse its .frd result file into numpy arrays."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista_frd


def find_ccx() -> str:
    """Locate the ccx executable (versioned names first, then bare `ccx`)."""
    for name in ("ccx_2.23", "ccx_2.22", "ccx_2.21", "ccx", "ccx_2.20", "ccx_2.19"):
        p = shutil.which(name)
        if p:
            return p
    raise FileNotFoundError("ccx not found on PATH — install via brew or add to PATH")


@dataclass
class CcxResult:
    """Parsed CalculiX result for a single static step."""

    coords: np.ndarray      # (nnodes, 2)
    disp: np.ndarray        # (nnodes, 2)  u_x, u_y
    stress: np.ndarray      # (nnodes, 6)  s_xx, s_yy, s_zz, s_xy, s_yz, s_zx
    strain: np.ndarray      # (nnodes, 6)  e_xx, e_yy, e_zz, e_xy, e_yz, e_zx
    job_dir: Path


def run_ccx(inp_path: str | Path, timeout: int = 600) -> CcxResult:
    """Solve `inp_path` with ccx and return parsed results.

    ccx writes <job>.frd / .dat / .sta next to the input file.  We run it in the
    input file's directory so relative paths and outputs stay colocated.
    """
    inp_path = Path(inp_path).resolve()
    job = inp_path.stem
    ccx = find_ccx()

    proc = subprocess.run(
        [ccx, "-i", job],
        cwd=inp_path.parent,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ccx failed (exit {proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
    frd = inp_path.parent / f"{job}.frd"
    if not frd.exists():
        raise FileNotFoundError(f"ccx ran but produced no {frd}")
    return parse_frd(frd, inp_path.parent)


def parse_frd(frd_path: str | Path, job_dir: str | Path | None = None) -> CcxResult:
    """Parse a CalculiX .frd file into a CcxResult using the FRD reader."""
    frd_path = Path(frd_path)
    mesh = pyvista_frd.read(frd_path)

    coords = np.asarray(mesh.points, dtype=float)[:, :2]
    point_data = mesh.point_data

    if "DISP" not in point_data:
        raise KeyError(f"DISP not found in {frd_path} (point fields: {list(point_data.keys())})")
    disp = np.asarray(point_data["DISP"], dtype=float)[:, :2]

    def _field(name: str) -> np.ndarray:
        if name not in point_data:
            raise KeyError(f"{name} not found in {frd_path} (point fields: {list(point_data.keys())})")
        return np.asarray(point_data[name], dtype=float)

    stress = _field("STRESS")
    strain = _field("TOSTRAIN") if "TOSTRAIN" in point_data else np.zeros_like(stress)

    return CcxResult(
        coords=coords,
        disp=disp,
        stress=stress,
        strain=strain,
        job_dir=Path(job_dir) if job_dir else frd_path.parent,
    )