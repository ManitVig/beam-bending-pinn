# Beam-Bending PINN — Project Plan

**Goal:** Build a physics-informed neural network (PINN) that reconstructs full-field
displacement and stress of a beam from sparse strain-gauge measurements, following
Go, Noh & Lim (2025), *Mechanical Systems and Signal Processing* 224, 112009
(`literature/full-field-stress.pdf`). This is a research-understanding project: the
deliverable is depth of comprehension of applicative SciML + data-driven engineering,
not a product.

---

## 1. What the reference paper does (compressed)

**Problem class.** Inverse problem: recover the full domain fields from m local strain
sensors. Pure data fitting has trivial/degenerate solutions; physics terms in the loss
constrain the solution space.

**Governing equations (2D, quasi-static linear elasticity, no body force):**

- Equilibrium:      `∇·σ = 0`                                  (Eq. 4)
- Strain–displacement: `ε = ½(∇u + (∇u)ᵀ)`                      (Eq. 2/13)
- Constitutive:     `σ = C : ε`                                 (Eq. 3)
- BCs: Dirichlet `u = u_p` on Γ_DBC (Eq. 5), Neumann `σn = T_p` on Γ_NBC (Eq. 6)

**Architecture — "PINN-based surrogate model" (Sec. 3).** One network per geometry,
trained across *many load cases simultaneously*:

- Input features: `(x, y, ε_s1, ε_s2, …, ε_sm)` — coordinates plus the m sensor
  readings. Each sensor is a strain **rosette**: 3 components `(ε_xx, ε_yy, ε_xy)`.
- Output features: `(u_x, u_y, σ_x, σ_y, σ_xy)`.
- Consequence: at inference you plug in *new* sensor readings for an unseen load and
  get the whole field in milliseconds — no retraining, no solver. This is the key
  idea that makes it a *surrogate* rather than a per-case PINN solve.

**Loss (Eqs. 9–16):** sum of five terms — equilibrium residual, constitutive residual,
DBC, NBC, and data mismatch `‖ε̂ − ε_measured‖²` at sensor points — all computed by
automatic differentiation. Weights are **self-adaptive (SA-PINN**, McClenny &
Braga-Neto 2023): each training point gets a trainable scalar weight λ_i, mask
`m(λ) = λ²`, weights initialized U[0, 100] and trained with their own learning rate.
For multi-case training, each loss term is computed *per load case*, averaged across
cases, then summed.

**Training recipe (Sec. 4):** SiLU activation with layer-wise locally adaptive
activation functions (L-LAAF, scale n=1); min–max normalization of inputs and outputs;
Adam (LR 5e-4 for weights, 5e-3 for the adaptive weights) until total loss ≈ target,
then **L-BFGS** to convergence. Full-batch. 6 hidden layers × 30 neurons (grid search).

**Results worth internalizing:**

- Relative L₂ error (Eq. 20) vs Abaqus ground truth on unseen loads within the trained
  range: excellent at 0 % sensor noise, degraded but trend-accurate at 3 % noise.
- Applied load recovered by integrating the inferred traction on the boundary (Eq. 6):
  ~0.005 % error noiseless, ~2 % with 3 % noise.
- Speedup: 42 ms prediction vs 3.1 s Abaqus (~74×). Training is expensive (125,484 s
  on an RTX 3090 for 100 cases) — training time grows with number of cases (Table 3).
- Sensor-count study (1/3/5 sensors): more sensors → faster convergence and better
  noise robustness; noiseless accuracy is nearly sensor-count-independent in-domain.
- Their two demo geometries: (a) plate with a hole under unknown biaxial traction,
  (b) center-cracked plate under unknown sinusoidal traction (with asymptotic crack-tip
  enrichment functions, Eqs. 21–25). **Geometry complexity is where the real learning
  is** — the beam is our warm-up.

---

## 2. Geometry decision (open question, resolved by default)

"Simply supported cantilever" mixes two distinct BC sets:

- **Cantilever:** clamped at one end (u = 0, ∂u/∂n = 0), free at the other, transverse
  load at the tip → the classical bending benchmark with an exact Euler–Bernoulli
  solution `σ_x(y) = M·y/I`, `u_x(x,y)` known in closed form.
- **Simply supported:** pinned at one end, roller at the other, load anywhere on the
  span → also has an exact solution (piecewise), but the stress state is less canonical
  for "full-field stress reconstruction" teaching.

**Default choice:** Phase 1–4 baseline = **clamped-free cantilever** under tip load
(and later distributed/intermediate loads), because the analytic solution gives us a
free, exact ground-truth check of both the FEA pipeline and the PINN before we ever
touch a hole. The simply-supported variant is a ~20-line deck change and becomes
Variant B. If you actually meant pinned–pinned, say so and we swap the baseline; the
rest of the plan is unaffected.

**Extension target (matching the paper):** plate-with-hole under biaxial traction —
stress concentration at the hole is exactly the "complex geometry" the final report
asks about. Cracked plate (with enrichment) is the optional stretch goal.

---

## 3. Technology stack (researched, with rationale)

| Concern | Choice | Why |
|---|---|---|
| FEA solver | **CalculiX ccx** via `brew tap costerwi/homebrew-calculix && brew install calculix-ccx` | Open source, Abaqus-deck input, formula explicitly tested on Apple M2 (multi-threaded SPOOLES build). Runs 2D plane-stress/plane-strain CPS/CPE elements natively. |
| Meshing | **Gmsh Python API** → explicit CalculiX `.inp` writer | Gmsh handles reproducible 2D geometry/meshing; keeping the short deck writer visible preserves learning of nodes, elements, sets, sections, and solver steps. |
| Result extraction | **meshio** (reads `.frd`) or **PyVista FRDReader** (built-in, auto-computes von Mises + principals) | Closes the loop `.inp → ccx → .frd → numpy arrays` with no proprietary tool. |
| Dataset store | **HDF5 via h5py** (one file per geometry, group per load case) | Re-usable, compressed, lazy-loaded; standard scientific format. Zarr as fallback if we ever want cloud-scale. |
| PINN engine | **PyTorch**, custom implementation (no DeepXDE) | Autodiff for `∇u`, `∇·σ`; `torch.optim.LBFGS` reproduces the paper's Adam→L-BFGS schedule exactly. Writing SA-PINN from scratch is the point of the exercise. |
| Compute | CPU-first (M2), MPS optional | 2D problems with ~2–5 k collocation points are tiny; the paper's 3090 needed 35 h for 100 cases — on CPU we keep cases/points modest and treat wall-clock as a learning variable, not a target. |
| Dashboard | **Streamlit + Plotly** (or PyVista offscreen → image) | Fastest path to interactive field comparison; no frontend build. |
| Env | `uv` or plain venv + `requirements.txt`; Python 3.11+ | Minimal setup, matches your Docker/CLI comfort. |

Alternatives consciously rejected: FEniCS (powerful but heavy install friction on
macOS ARM and hides the deck-level mechanics we want to learn), Abaqus (proprietary,
and the paper's ground truth is replaceable by our own validated FEA), commercial
solvers (no).

---

## 4. Dataset design

One HDF5 file per geometry, e.g. `data/cantilever_tipload.h5`:

```
/case_{i:03d}/
    meta            # attrs: load type, magnitude, position, mesh ref, ccx version
    coords          # (N_nodes, 2)  — mesh node coordinates
    displacement    # (N_nodes, 2)  — FEA ground truth u_x, u_y
    stress          # (N_nodes, 5)  — σ_xx, σ_yy, σ_zz(≈0 plane stress), σ_xy, (+ derived von Mises)
    strain          # (N_nodes, 3)  — ε_xx, ε_yy, ε_xy at nodes
    sensors/        # (m, 3) strain rosette readings per sensor position (+ noise variant)
    analytic/       # exact beam-theory solution on the same grid, for validation only
```

**Load-case parameterization (the "unknown load" dimension the surrogate generalizes
over), starting small and growing:**

- Stage A (sanity): 1 fixed load, compare FEA vs Euler–Bernoulli. No dataset needed yet.
- Stage B (dataset v1): tip load P ∈ 10 evenly spaced values; optionally P applied at
  x ∈ {0.5L, 0.75L, L} → ~10–30 cases. Mirrors the paper's 10×10 = 100-case grid but
  scaled to CPU budget.
- Stage C (noise study): regenerate sensor readings at 0 %, 1 %, 3 % Gaussian noise
  (paper uses 0/3 %) — store as separate `sensors_noisy` arrays, same fields.

**Sensor layout:** m ∈ {1, 3, 5} rosettes placed to mirror the paper's sensor study
(e.g. clustered near the fixed end where bending strain is largest, plus one mid-span
and one near the tip). Sensor positions stored in `meta` so the PINN input dimension
`2 + 3m` is fixed per model.

---

## 5. Phased execution plan

### Current status
- **Phase 0 — Environment & first solve:** complete.
- **Phase 1 — Validation against beam theory:** complete; acceptance criteria demonstrated and report written in `reports/mesh_convergence.md`.
- **Phase 2 — Simulation pipeline & dataset:** complete.

### Phase 0 — Environment & first solve (milestone: ccx runs)
1. Verify/install: `ccx` (brew tap above), Python env, `gmsh`, `meshio`/`pyvista`, `h5py`,
   `torch`, `streamlit`, and `plotly`.
2. Generate a minimal cantilever `.inp` from a Gmsh 2D quadratic-quad mesh (CPS8), clamped edge, tip load,
   `*NODE FILE`/`*EL FILE` requests for U and S. Run `ccx job`. Parse `.frd`.
3. **Acceptance:** displacement field plots cleanly; reaction force at the clamp equals
   the applied tip load to solver tolerance.

### Phase 1 — Validation against beam theory (milestone: FEA is trustworthy)
1. Implement Euler–Bernoulli (and optionally Timoshenko) closed-form fields for the
   cantilever under tip load.
2. Mesh-refinement study: complete. The 20×2 mesh (165 nodes) passes the smoke limits;
   80×8 (640 CPS8 elements, 2,097 nodes) is recommended for production spatial sampling.
3. Check shear-locking / aspect-ratio effects near the clamp (Saint-Venant: comparison
   region ≥ 1 beam-depth from the clamp): complete for the tested mesh family.
4. **Acceptance — demonstrated:** relative L₂ errors are below 2% for the recommended
   mesh in the comparison region ≥ 1 beam-depth from the clamp; the error budget and
   mesh quality results are documented in `reports/mesh_convergence.md`. Clamp-local
   stresses remain outside the validated scope and are diagnostic only.

### Phase 2 — Simulation pipeline & dataset (milestone: reusable dataset)
1. Parameterize the deck generator: load type/magnitude/position as function arguments;
   template the `.inp` (string templates are fine and educational).
2. Batch runner: loop over load cases → run ccx → parse `.frd` → write HDF5 per the
   schema in §4. Idempotent (skip existing cases), resumable.
3. Generate sensor readings (extract strains at sensor node positions from the FEA
   field; rosette = 3 components) + noise variants.
4. **Acceptance:** `dataset build` produces N cases end-to-end unattended; a spot-check
   case re-solves and matches stored fields bit-for-bit.

### Phase 3 — PINN engine (milestone: trained surrogate)
1. Implement the network: input `(x, y, ε_s1..ε_sm)` → output `(u_x, u_y, σ_x, σ_y, σ_xy)`;
   min–max normalization; SiLU + locally adaptive activations (start with n=1, plain
   SiLU if L-LAAF is fiddly); 6×30 default, small grid search later.
2. Implement loss terms by autodiff: `ε = ½(∇u+∇uᵀ)`, `σ = C:ε`, `∇·σ`, DBC, NBC,
   data term. SA-PINN per-point trainable weights with `m(λ)=λ²`, separate weight LR.
3. Training loop: Adam → switch to L-BFGS at loss threshold (paper: 6e-4 for the hole
   case), full-batch first; mini-batch only if memory forces it.
4. **Acceptance:** on a *held-out* load case inside the trained range, relative L₂
   error for displacement and stress within ~1–5 % of FEA ground truth at 0 % noise
   (paper achieves near-exact in-domain); loss histories documented.

### Phase 4 — Verification study (milestone: the science section writes itself)
Replicate the paper's ablations at our scale:
1. Noise robustness: 0 % / 1 % / 3 % sensor noise → error contours.
2. Sensor-count study: m = 1 / 3 / 5 → convergence speed and error.
3. Training-case-density study: e.g. 30 / 16 / 9 cases → interpolation vs extrapolation
   error (paper Fig. 10/16 style contour plots).
4. Load recovery: integrate inferred traction on the boundary (Eq. 6) and compare to
   true applied load — the headline "unknown load prediction" result.
5. Baseline comparison (cheap, high learning value): train the same net with the
   physics losses ablated (data-only PINN) to *demonstrate* why physics terms matter.
6. **Acceptance:** all studies produce figures + tables in `reports/`; conclusions
   consistent with (or thoughtfully divergent from) the paper.

### Phase 5 — Web dashboard (milestone: interactive demo)
1. Streamlit app: pick load case → show FEA ground truth vs PINN prediction vs error
   field for each of `(u_x, u_y, σ_x, σ_y, σ_xy, von Mises)`; slider to inject synthetic
   sensor noise and re-infer live (millisecond inference is the demo's punchline).
2. Render fields with Plotly quiver/contour (or PyVista offscreen screenshots).
3. **Acceptance:** dashboard runs locally, loads dataset lazily, re-inference latency
   displayed and < 100 ms.

### Phase 6 — Report & extension roadmap (milestone: REPORT.md)
1. Write `REPORT.md`: method, dataset, results vs paper, lessons (training cost, loss
   balancing, stress recovery from sparse data), limitations.
2. Extension plan (see §7), starting with the hole geometry.

---

## 6. Proposed repository layout

```
beam-bending-pinn/
├── PLAN.md                     # this file
├── literature/full-field-stress.pdf
├── pyproject.toml / requirements.txt
├── src/beam_pinn/
│   ├── fea/                    # deck generation, ccx runner, frd parsing
│   ├── mesh/                   # structured quad generator; gmsh bridge (later)
│   ├── analytics/              # Euler–Bernoulli / Timoshenko exact solutions
│   ├── dataset/                # HDF5 schema, builder, sensor extraction, noise
│   ├── pinn/                   # network, SA-PINN losses, training loop, inference
│   └── eval/                   # relative L2 error, load recovery, ablations
├── scripts/                    # build_dataset.py, train.py, evaluate.py, demo.py
├── data/                       # HDF5 datasets (gitignored or LFS)
├── dashboards/                 # Streamlit app
├── reports/                    # figures, tables, REPORT.md
└── tests/                      # analytic-solution tests, frd parser tests, roundtrip tests
```

---

## 7. Extension roadmap (beyond the beam)

1. **Simply-supported variant** — pinned/roller BC deck; second exact-solution check.
2. **Plate with hole (paper's case 1)** — gmsh mesh, biaxial traction T₁, T₂ ∈ grid,
   stress-concentration error analysis around the hole rim; this is the direct
   replication of the paper's main example.
3. **Load-type richness** — distributed loads, moment at tip, combined axial+bending
   (tests the NBC loss term harder).
4. **Center-cracked plate (paper's case 2, stretch)** — singular fields; optional
   crack-tip enrichment (Eqs. 21–25) as an advanced PINN exercise.
5. **Conceptual extensions** — noisy-sensor de-noising as a learned prior, transfer
   learning across geometries (paper ref [3]), physics-informed *operator* networks
   (DeepONet/FNO) as a comparison point for "surrogate over PINN-solve", 3D extension.

---

## 8. Risks & mitigations

| Risk | Mitigation |
|---|---|
| PINN convergence is finicky (non-convex, loss balancing) | Follow the paper's proven recipe exactly first (SA weights, Adam→L-BFGS, normalization); ablate only after a baseline trains. |
| CPU training cost on M2 (paper: 35 h on a 3090 for 100 cases) | Start with ~10–30 cases, ~2 k collocation points, 6×30 net; treat wall-clock as a measured variable. Consider MPS backend experiment (2nd-order autodiff can be slower/unsupported there — CPU is the safe default). |
| Stress from sparse strain data is ill-posed near BCs | Evaluate errors away from singular corners first; use von Mises (scalar, smoother) as an early metric; NBC loss on traction boundaries. |
| FEA mesh artifacts pollute "ground truth" | Phase-1 analytic validation gate before any dataset is built. |
| Sensor placement dominates results | Mirror the paper's sensor-count/position study rather than inventing one. |
| Scope creep toward product | Each phase has a hard acceptance criterion; report > polish. |

---

## 9. First concrete actions (next session)

1. `brew tap costerwi/homebrew-calculix && brew install calculix-ccx` (needs your
   consent — terminal access was not granted last time).
2. Create the venv + `requirements.txt` (`numpy scipy meshio pyvista h5py torch
   streamlit plotly matplotlib pytest`).
3. Write `src/beam_pinn/fea/deck.py`: minimal cantilever `.inp` generator + Phase-0
   smoke test (§5 Phase 0 acceptance).
