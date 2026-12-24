"""Phase-0 smoke test: clamped cantilever thin plate, FEA vs beam theory.

Builds the CalculiX deck, solves it with ccx, parses the .frd, and compares
the result field against closed-form Euler-Bernoulli / Timoshenko solutions.

Run from the project root (after `pip install -r requirements.txt`):

    venv/bin/python scripts/smoke_cantilever.py

Outputs land in runs/smoke_cantilever/ (deck, .frd, .dat, .sta, plot PNG).
Exit code 0 means every acceptance gate passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# allow running without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from beam_pinn.analytics.beam import (  # noqa: E402
    rel_l2,
    sigma_xx_exact,
    tip_deflection_eb,
    tip_deflection_tim,
    u_x_exact,
    u_y_exact,
)
from beam_pinn.fea.deck import CantileverConfig, build_mesh, tip_load_weights, write_inp  # noqa: E402
from beam_pinn.fea.runner import find_ccx, parse_frd, run_ccx  # noqa: E402

RUN_DIR = Path(__file__).resolve().parents[1] / "runs" / "smoke_cantilever"
JOB_NAME = "cantilever_smoke"

# Acceptance gates (tuned for CPS8, 100x10 mesh, L/H = 10)
GATE_TIP_DEFLECT = 0.03     # tip deflection vs Timoshenko: within 3 %
GATE_UY_NA = 0.02           # u_y along neutral axis (x >= 2H): rel L2 within 2 %
GATE_SXX_FIBRE = 0.05       # sigma_xx on top/bottom fibres (x >= 2H): rel L2 within 5 %
GATE_LOAD_RESULT = 1e-9     # sum of CLOAD must equal -P exactly
GATE_REACTION_BALANCE_REL = 1e-6 # relative clamp RF_y balance tolerance


def parse_clamp_rf_y(dat_path: Path) -> float:
    """Sum the y reactions in CalculiX's NODE PRINT ``forces`` section."""
    lines = dat_path.read_text().splitlines()
    header = "forces (fx,fy,fz) for set CLAMP"
    starts = [i for i, line in enumerate(lines) if line.strip().startswith(header)]
    if len(starts) != 1:
        raise ValueError(f"expected one CLAMP forces section in {dat_path}, found {len(starts)}")
    values = []
    for line in lines[starts[0] + 1:]:
        fields = line.split()
        if len(fields) != 4:
            if values:
                break
            continue
        try:
            int(fields[0])
            values.append(float(fields[2]))
        except ValueError:
            if values:
                break
    if not values:
        raise ValueError(f"no nodal force rows in CLAMP section of {dat_path}")
    return float(np.sum(values))


def main() -> int:
    cfg = CantileverConfig()
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    print(f"ccx executable : {find_ccx()}")
    print(f"geometry       : L={cfg.L} H={cfg.H} t={cfg.t}  E={cfg.E:.3g} Pa  nu={cfg.nu}")
    print(f"load           : P={cfg.P} N in -y at x=L")
    print(f"mesh           : {cfg.nx}x{cfg.ny} {cfg.element} elements")

    # ---- 1. write deck ----------------------------------------------------
    inp_path = write_inp(cfg, RUN_DIR / f"{JOB_NAME}.inp")
    print(f"deck written   : {inp_path}")

    # sanity: load resultant must be exactly -P
    coords, _, _, load_ids = build_mesh(cfg)
    w = tip_load_weights(cfg, load_ids, coords)
    resultant = -cfg.P * w.sum()
    assert abs(resultant - (-cfg.P)) < GATE_LOAD_RESULT, f"load resultant {resultant} != -{cfg.P}"
    print(f"load resultant : {resultant:.12g} N  [OK]")

    # ---- 2. solve ----------------------------------------------------------
    print("running ccx ...")
    run_ccx(inp_path)
    dat_path = RUN_DIR / f"{JOB_NAME}.dat"
    assert dat_path.exists(), f"missing {dat_path}"
    reaction_y = parse_clamp_rf_y(dat_path)
    reaction_error = abs(reaction_y - cfg.P)
    reaction_error_rel = reaction_error / abs(cfg.P)
    print(f"clamp RF_y     : {reaction_y:.12g} N; balance error {reaction_error:.3e} N")
    frd_path = RUN_DIR / f"{JOB_NAME}.frd"
    assert frd_path.exists(), f"missing {frd_path}"
    print(f"solved         : {frd_path}")

    # ---- 3. parse ----------------------------------------------------------
    res = parse_frd(frd_path)
    print(f"nodes parsed   : {res.coords.shape[0]}, stress shape {res.stress.shape}")

    # ---- 4. validate against beam theory ------------------------------------
    I, A, G = cfg.I, cfg.A, cfg.G
    x, y = res.coords[:, 0], res.coords[:, 1]

    # 4a. tip deflection at the neutral-axis tip node (x=L, y=0)
    tip_mask = np.isclose(x, cfg.L) & np.isclose(y, 0.0)
    assert tip_mask.sum() == 1, "expected exactly one neutral-axis tip node"
    uy_tip_fea = float(res.disp[tip_mask, 1][0])
    uy_tip_eb = -tip_deflection_eb(cfg.P, cfg.L, cfg.E, I)
    uy_tip_tim = -tip_deflection_tim(cfg.P, cfg.L, cfg.E, I, G, A)
    err_eb = abs(uy_tip_fea - uy_tip_eb) / abs(uy_tip_eb)
    err_tim = abs(uy_tip_fea - uy_tip_tim) / abs(uy_tip_tim)
    print("\n--- tip deflection (neutral axis, x=L) ---")
    print(f"FEA        : {uy_tip_fea*1e3:+.4f} mm")
    print(f"Euler-Bern.: {uy_tip_eb*1e3:+.4f} mm   (rel err {err_eb*100:.2f} %)")
    print(f"Timoshenko : {uy_tip_tim*1e3:+.4f} mm   (rel err {err_tim*100:.2f} %)")

    # 4b. u_y along the neutral axis, away from the clamp (Saint-Venant: x >= 2H)
    na = np.isclose(y, 0.0) & (x >= 2 * cfg.H)
    uy_exact = u_y_exact(x[na], cfg.P, cfg.L, cfg.E, I)
    e_uy = rel_l2(res.disp[na, 1], uy_exact)
    print("\n--- u_y along neutral axis (x >= 2H) ---")
    print(f"rel L2 error vs Euler-Bernoulli: {e_uy*100:.3f} %")

    # 4c. sigma_xx on top and bottom fibres, away from the clamp
    fibre = (np.isclose(y, cfg.H / 2) | np.isclose(y, -cfg.H / 2)) & (x >= 2 * cfg.H)
    sxx_exact = sigma_xx_exact(x[fibre], y[fibre], cfg.P, cfg.L, I)
    e_sxx = rel_l2(res.stress[fibre, 0], sxx_exact)
    print("\n--- sigma_xx on top/bottom fibres (x >= 2H) ---")
    print(f"rel L2 error vs beam theory: {e_sxx*100:.3f} %")
    print(f"sigma_xx range at clamp  : {res.stress[np.isclose(x, 0), 0].min()*1e-6:.2f} .. "
          f"{res.stress[np.isclose(x, 0), 0].max()*1e-6:.2f} MPa "
          f"(theory +/-{cfg.P*cfg.L*(cfg.H/2)/I*1e-6:.2f} MPa)")

    # 4d. u_x on the neutral axis should be ~0 (pure bending at NA)
    ux_na = np.abs(res.disp[np.isclose(y, 0.0), 0]).max()
    print(f"\nmax |u_x| on neutral axis: {ux_na:.3e} m (should be ~0)")

    # ---- 5. gates ------------------------------------------------------------
    gates = {
        f"tip deflection vs Timoshenko < {GATE_TIP_DEFLECT:.0%}": err_tim < GATE_TIP_DEFLECT,
        f"u_y(NA, x>=2H) rel L2 < {GATE_UY_NA:.0%}": e_uy < GATE_UY_NA,
        f"sigma_xx(fibres, x>=2H) rel L2 < {GATE_SXX_FIBRE:.0%}": e_sxx < GATE_SXX_FIBRE,
        f"clamp RF_y relative balance error < {GATE_REACTION_BALANCE_REL:g}": reaction_error_rel < GATE_REACTION_BALANCE_REL,
    }
    print("\n--- acceptance gates ---")
    ok = True
    for name, passed in gates.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        ok &= passed

    # ---- 6. plot (best-effort; matplotlib optional at runtime) ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        import matplotlib.tri as mtri

        ax = axes[0]
        triangulation = mtri.Triangulation(x, y)
        im = ax.tricontourf(triangulation, res.stress[:, 0] * 1e-6,
                            levels=40, cmap="RdBu_r")
        fig.colorbar(im, ax=ax, label="sigma_xx [MPa]")
        ax.set_title("FEA sigma_xx (clamped cantilever, tip load)")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

        ax = axes[1]
        order = np.argsort(x[na])
        ax.plot(x[na][order], res.disp[na, 1][order] * 1e3, ".", ms=2, label="FEA (NA)")
        xf = np.linspace(2 * cfg.H, cfg.L, 200)
        ax.plot(xf, u_y_exact(xf, cfg.P, cfg.L, cfg.E, I) * 1e3, "-",
                label="Euler-Bernoulli")
        ax.axhline(uy_tip_tim * 1e3, color="k", ls="--", lw=0.8, label="Timoshenko tip")
        ax.set_xlabel("x [m]"); ax.set_ylabel("u_y [mm]")
        ax.set_title("Transverse displacement, neutral axis")
        ax.legend(); ax.grid(alpha=0.3)

        fig.tight_layout()
        png = RUN_DIR / "smoke_fields.png"
        fig.savefig(png, dpi=150)
        print(f"\nplot saved      : {png}")
    except ImportError:
        print("\nmatplotlib not available; skipping plot")

    print("\nSMOKE TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
