"""Abaqus/CalculiX deck generation for the clamped cantilever thin-plate benchmark.

Geometry (all in metres):
    L : length along x        H : depth along y        t : thickness (plane stress)

Gmsh creates a structured second-order quadrilateral mesh (Gmsh type 16),
exported as CalculiX CPS8 plane-stress elements. The 2D model lies in the
x-y plane, with y centered on the neutral axis and thickness in z.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CantileverConfig:
    """Physical + discretisation parameters of the cantilever benchmark."""

    L: float = 1.0          # length along x [m]
    H: float = 0.1          # depth along y [m]
    t: float = 0.01         # thickness [m] (plane stress)
    E: float = 70.0e9       # Young's modulus [Pa]
    nu: float = 0.30        # Poisson's ratio [-]
    P: float = 1000.0       # tip load magnitude [N], applied in -y at x = L
    load_x: float | None = None  # point-load cross-section; None preserves tip load
    nx: int = 100           # elements along x
    ny: int = 10            # elements along y
    element: str = "CPS8"   # 8-node quadratic plane-stress quadrilateral

    @property
    def I(self) -> float:
        """Second moment of area of the rectangular cross-section [m^4]."""
        return self.t * self.H**3 / 12.0

    @property
    def A(self) -> float:
        """Cross-sectional area [m^2]."""
        return self.t * self.H

    @property
    def G(self) -> float:
        """Shear modulus [Pa]."""
        return self.E / (2.0 * (1.0 + self.nu))


def build_mesh(cfg: CantileverConfig):
    """Generate a transfinite quadratic-quad mesh with Gmsh.

    Returns ``(coords, elements, clamp_ids, load_ids)``. Coordinates are
    centered about the neutral axis; element connectivity is in CPS8 order.
    """
    import gmsh

    if cfg.element != "CPS8":
        raise ValueError("The Gmsh mesh path currently supports CPS8 only")
    if cfg.nx < 1 or cfg.ny < 1:
        raise ValueError("nx and ny must both be positive")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        gmsh.model.add("cantilever")

        y0, y1 = -cfg.H / 2.0, cfg.H / 2.0
        p1 = gmsh.model.geo.addPoint(0.0, y0, 0.0)
        p2 = gmsh.model.geo.addPoint(cfg.L, y0, 0.0)
        p3 = gmsh.model.geo.addPoint(cfg.L, y1, 0.0)
        p4 = gmsh.model.geo.addPoint(0.0, y1, 0.0)
        bottom = gmsh.model.geo.addLine(p1, p2)
        right = gmsh.model.geo.addLine(p2, p3)
        top = gmsh.model.geo.addLine(p3, p4)
        left = gmsh.model.geo.addLine(p4, p1)
        loop = gmsh.model.geo.addCurveLoop([bottom, right, top, left])
        surface = gmsh.model.geo.addPlaneSurface([loop])
        gmsh.model.geo.synchronize()

        gmsh.model.mesh.setTransfiniteCurve(bottom, cfg.nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(top, cfg.nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(left, cfg.ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(right, cfg.ny + 1)
        gmsh.model.mesh.setTransfiniteSurface(surface, "Left", [p1, p2, p3, p4])
        gmsh.model.mesh.setRecombine(2, surface)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)

        node_tags, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        order = np.argsort(node_tags)
        sorted_tags = np.asarray(node_tags, dtype=np.int64)[order]
        coords = xyz[order, :2]
        tag_to_id = {int(tag): i + 1 for i, tag in enumerate(sorted_tags)}

        element_tags, flat_nodes = gmsh.model.mesh.getElementsByType(16, surface)
        if len(element_tags) != cfg.nx * cfg.ny:
            raise RuntimeError(
                f"Gmsh generated {len(element_tags)} CPS8 quads; "
                f"expected {cfg.nx * cfg.ny}"
            )
        raw_elements = np.asarray(flat_nodes, dtype=np.int64).reshape(-1, 8)
        elements = np.asarray(
            [[tag_to_id[int(tag)] for tag in row] for row in raw_elements],
            dtype=np.int64,
        )

        node_ids = np.arange(1, len(coords) + 1, dtype=np.int64)
        tol = max(cfg.L, cfg.H, 1.0) * 1e-10
        clamp_ids = node_ids[np.isclose(coords[:, 0], 0.0, atol=tol)]
        load_ids = node_ids[np.isclose(coords[:, 0], cfg.L, atol=tol)]
        if len(clamp_ids) != 2 * cfg.ny + 1 or len(load_ids) != 2 * cfg.ny + 1:
            raise RuntimeError("Gmsh boundary node counts do not match the quadratic mesh")
        return coords, elements, clamp_ids, load_ids
    finally:
        gmsh.finalize()


def tip_load_weights(
    cfg: CantileverConfig, load_ids: np.ndarray, coords: np.ndarray
) -> np.ndarray:
    """Consistent nodal weights for a uniform traction on a quadratic edge.

    The consistent quadratic-edge weights are 1:4:1 per element. Shared
    corner nodes accumulate contributions from adjacent elements. Sorting by
    y avoids relying on Gmsh's node-tag order.
    """
    ny = cfg.ny
    if len(load_ids) != 2 * ny + 1:
        raise ValueError("load edge node count does not match quadratic mesh")
    order = np.argsort(coords[load_ids - 1, 1])
    sorted_weights = np.full(2 * ny + 1, 4.0)
    sorted_weights[0] = sorted_weights[-1] = 1.0
    sorted_weights[2:-1:2] = 2.0
    weights = np.empty_like(sorted_weights)
    weights[order] = sorted_weights / (6.0 * ny)
    return weights

def _id_lines(ids: np.ndarray, per_line: int = 16):
    """Yield node-set IDs in chunks within CalculiX's 16-field line limit."""
    values = [str(int(node_id)) for node_id in ids]
    for start in range(0, len(values), per_line):
        yield ", ".join(values[start:start + per_line])


def write_inp(cfg: CantileverConfig, path: str | Path) -> Path:
    """Write the full CalculiX input deck to `path` and return the Path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    coords, elements, clamp_ids, load_ids = build_mesh(cfg)
    load_x = cfg.L if cfg.load_x is None else float(cfg.load_x)
    if not 0.0 < load_x <= cfg.L:
        raise ValueError("load_x must lie in (0, L]")
    x_values = np.unique(coords[:, 0])
    x_load = float(x_values[np.argmin(np.abs(x_values - load_x))])
    tol = max(cfg.L, cfg.H, 1.0) * 1e-10
    load_ids = np.flatnonzero(np.isclose(coords[:, 0], x_load, atol=tol)) + 1
    w = tip_load_weights(cfg, load_ids, coords)
    f_y = -cfg.P * w                       # downward tip load, consistent split

    lines: list[str] = []
    a = lines.append

    # --- nodes -------------------------------------------------------------
    a("*NODE")
    for nid, (x, y) in enumerate(coords, start=1):
        a(f"{nid}, {x:.10g}, {y:.10g}")

    # --- elements ----------------------------------------------------------
    a(f"*ELEMENT, TYPE={cfg.element}, ELSET=EALL")
    for eid, conn in enumerate(elements, start=1):
        a(f"{eid}, " + ", ".join(str(int(n)) for n in conn))

    # --- node sets ---------------------------------------------------------
    a("*NSET, NSET=CLAMP")
    lines.extend(_id_lines(clamp_ids))
    a("*NSET, NSET=LOAD_EDGE")
    lines.extend(_id_lines(load_ids))

    # --- material + section ------------------------------------------------
    a("*MATERIAL, NAME=AL")
    a("*ELASTIC")
    a(f"{cfg.E:.10g}, {cfg.nu:.10g}")
    a("*SOLID SECTION, ELSET=EALL, MATERIAL=AL")
    a(f"{cfg.t:.10g}")

    # --- step: static, clamp, tip load, output requests --------------------
    a("*STEP")
    a("*STATIC")
    a("*BOUNDARY")
    a("CLAMP, 1, 2")                     # fix u_x and u_y on the clamped edge
    a("*CLOAD")
    for nid, fy in zip(load_ids, f_y):
        a(f"{int(nid)}, 2, {fy:.10g}")
    a("*NODE PRINT, NSET=CLAMP")
    a("RF")
    a("*NODE FILE")
    a("U")
    a("*EL FILE")
    a("S, E")
    a("*END STEP")

    path.write_text("\n".join(lines) + "\n")
    return path
