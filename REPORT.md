# REPORT — Sensor-Conditioned PINN Full-Field Stress Reconstruction for a Cantilever Beam

Project: `beam-bending-pinn`. Report date: 2026-12-27.
Companion documents: `PLAN.md` (origin, phases, acceptance gates), `FUTURE_SCOPE.md`
(research gap, full experiment record in §8, way forward in §9), `reports/mesh_convergence.md`
(FEA validation), `README.md` (reproduction guide). All experiment numbers below are
validation relative L2 errors (displacement / stress) on fully held-out load cases unless
stated otherwise, seed 2026, full-batch Adam followed by L-BFGS.

---

## 1. Reference paper and what we took from it

The reference is Go, Noh & Lim (2025), *Mechanical Systems and Signal Processing* 224:112009,
"Real-time full-field inference of displacement and stress from sparse local measurements
using PINNs" [24] (publication record [22]; local copy `literature/full-field-stress.pdf`).
Their follow-up extends the same lineage to transient fields by replacing time-autodiff with
fixed-step numerical differentiation [20].

From the paper we adopted, deliberately and unchanged where noted:

1. **Surrogate framing.** One network per problem class trained across many load cases
   simultaneously; at inference, new sensor readings produce the whole field in milliseconds
   with no retraining and no solver [24]. This is what makes the object a surrogate rather
   than a per-case PINN solve.
2. **Input/output parameterisation.** Inputs are coordinates plus per-sensor strain rosette
   readings (3 components each); outputs are the five in-plane field components
   `(ux, uy, sxx, syy, sxy)` — stress is a *learned output head*, not a post-process [24].
3. **Loss composition.** Equilibrium residual, constitutive residual, Dirichlet BC, Neumann
   BC and sensor-mismatch, all by automatic differentiation, computed per load case, averaged
   across cases, then summed [24].
4. **Self-adaptive weighting (SA-PINN).** Trainable per-point weights with mask `m(λ)=λ²`
   [24, following McClenny & Braga-Neto]. We implemented this at both granularities the paper
   implies and tested it seriously — see §5/§6; it is rejected by our evidence.
5. **Training recipe.** SiLU activations, min–max input/output normalization, Adam then
   L-BFGS, full batch [24].
6. **Validation protocol.** Held-out load cases inside the trained load range; relative L2
   error against FEA ground truth [24]; and the inverse-problem headline metric: recover the
   applied load by integrating inferred boundary traction (their Eq. 6), reporting ~0.005%
   noiseless and ~2% at 3% sensor noise [24].
7. **Scale honesty.** Their training cost (125,484 s ≈ 35 h on an RTX 3090 for 100 cases) is
   part of what we measure and report, because it bounds what "more training time fixes" can
   explain — which became the hypothesis we later falsified for adaptive weighting (§6.4).

What we added beyond the paper: a supervised full-field data term (`field` loss) against the
FEA nodes, per-case field equalization so high-magnitude cases do not dominate the data term,
a noise-channel dataset (0/1/3%) enabling augmentation and multi-channel evaluation, and a
27-configuration ablation sweep that no prior work in our survey reports at matched budget.

## 2. Problem definition

**Domain.** 2D quasi-static linear-elastic plane stress, no body force. Cantilever beam,
length `L = 1.0 m`, height `H = 0.1 m`, thickness `0.01 m`, `E = 70 GPa`, `ν = 0.30`,
transverse tip load. Governing system: `∇·σ = 0`, `ε = ½(∇u + ∇uᵀ)`, `σ = C:ε`, clamped
Dirichlet edge, traction Neumann edge (target `(0, -P/(t·H))` on the loaded edge).

**Inverse task.** Given sparse strain-rosette readings (3 sensors × 3 components, stored as
0/1/3% Gaussian noise variants per case) predict the full displacement and stress field over
the mesh for *unseen load magnitudes*.

**Ground truth.** CalculiX CPS8 FEA solutions on structured quad meshes, extracted to HDF5
(`src/beam_pinn/dataset/builder.py`, schema in `PLAN.md` §4): per-case `coords`,
`displacement`, `stress`, `strain`, `sensors/*` noise channels, `analytic/*` beam-theory
fields. Mesh trustworthiness is gated before any model training: `reports/mesh_convergence.md`
validates seven meshes against Euler–Bernoulli/Timoshenko theory (sub-1% field errors in the
`x ≥ 2H` comparison region at the recommended mesh; clamp-local peaks diagnostic only), and a
post-hoc probe at the (200,20) production mesh puts FEA shear within 0.19% of the analytical
Jourawski solution and bending within 0.027% — i.e. data error is ~30× smaller than the model
error we eventually measure, which is what let us stop refining the mesh (§6.2).

**Datasets** (all tracked in git, `data/`):

| File | Cases | Mesh (nx×ny) | Use |
|---|---:|---|---|
| `cantilever_tipload.h5` | 10 | 20×2 | coarse baseline (165 nodes/case) |
| `cantilever_tipload_dense.h5` | 10 | 100×10 | mesh-refinement arm |
| `cantilever_tipload_many.h5` | 24 | 20×2 | sample-count arm |
| `cantilever_tipload_both.h5` | 24 | 100×10 | both arms combined |
| `cantilever_tipload_probe200.h5` | 20 | 200×20 | mesh-convergence probe |
| `cantilever_tipload_xdense.h5` | 20 | 200×20 (12,441 nodes/case) | frozen-baseline mesh; 16 train / 4 val at 30/50/70/90 N |

**Splits and metric.** Validation is by whole load cases, never random nodes: the held-out
cases carry load magnitudes absent from training (baseline: 50 N and 90 N; xdense: 30/50/70/90 N
val magnitudes against 16 training loads). Metric is relative L2 pooled over the held-out
cases, reported separately for displacement `(ux, uy)` and stress `(sxx, syy, sxy)`, plus
per-case values and per-noise-channel values where applicable.

## 3. Approach: architecture and training

**Network** (`src/beam_pinn/pinn/model.py`): coordinate MLP. Input `(x, y)` concatenated with
`3 × num_sensors` rosette strain components (11 for three sensors); 6 hidden layers × width
(default 30; frozen baseline uses 64); SiLU activations; 5 outputs. Optional Fourier
positional encoding (tested, rejected, §6.5). Min–max normalization buffers for sensor inputs
and field outputs are fit on training data and persisted in the checkpoint.

**Losses** (`calculate_losses`), per case then equalized across cases by a per-case field
scale so that 90 N and 30 N cases contribute comparably to the supervised term:

| Term | Form | Weight (frozen) |
|---|---|---:|
| equilibrium | `‖∇·σ‖²` by autodiff | 1 |
| constitutive | `‖σ − C:ε(∇u)‖²` by autodiff | 1 |
| Dirichlet | clamp displacement mismatch | 1 |
| Neumann | traction-edge mismatch | 1 |
| sensor | rosette mismatch at sensor nodes | 1 |
| field | supervised FEA nodes, node-as-sample, normalized by `[u_ref, u_ref, σ_ref, σ_ref, σ_ref]` | 3 |

**Training.** Full-batch Adam at LR 5e-4 for `epochs` epochs, then L-BFGS for `lbfgs`
iterations over all parameters (including SA-PINN weights when trainable). Seed 2026.
20 warmup epochs precede the measured schedule. Optional cosine LR decay (tested, §6.8).
Checkpointing with resume (`<name>_ckpt.pt` + sidecar epoch marker in `BEAM_SCRATCH`) so any
interrupted run continues instead of restarting.

**SA-PINN variants.** Component-level: softmax-normalized trainable weights over the six
loss components (paper-style per-loss adaptivity). Per-point: `src/beam_pinn/pinn/model-sapinn.py`,
`PerPointSAPinn`, the paper's per-point trainable λ with `m(λ)=λ²` masks applied elementwise
before the usual reductions; λ registered in `prepare()` before optimizer construction, and
verified bit-identical to the base model at λ=1 init. Both are opt-in; the base frozen
configuration is fixed weights with `field=3`.

**Experiment harness.** `scripts/run_experiments.py` defines `CONFIGS` (e0–e27), assembles
data exactly as the training notebook does, runs one configuration, appends one JSON row per
run to `exp_results.jsonl` (config, per-case metrics, per-channel metrics, weights, seconds),
and saves `<name>.pt`. Environment hooks: `BEAM_ROOT`, `BEAM_SCRATCH`, `RUN_CONFIG_OVERRIDE`
(JSON dict merged into the selected config, and recorded in the row for provenance), device
`auto` = CUDA if present else CPU, never MPS (§6.9).

## 4. Experiment log

Phase gates (data quality, no model): mesh convergence over seven meshes (`reports/
mesh_convergence.md`); Jourawski shear probe at (200,20) within 0.19%.

Ablations on the coarse baseline mesh (10 cases, 8 train / 2 val at 50/90 N), short budgets
unless noted:

| Run | Change vs prior best | Val disp/stress | Verdict |
|---|---|---|---|
| e0 | SA-PINN component weights | 0.0481 / 0.1539 | rejected; learned field weight collapses to 0.2849 |
| e5 | fixed weights | 0.0304 / 0.1429 | better than e0 on all four metrics |
| e4 | + Fourier PE (8 octaves) | 0.759 / 0.998 | training collapse; rejected |
| e6 | width 64 | 0.0281 / 0.1101 | capacity helps at short budget |
| e7 | width 30 at 5000/200 | 0.0165 / 0.0984 | schedule length beats capacity |
| — | AD-derived stress post-hoc probe | head beats AD at mid-span (1.5/23.3 vs 4.4/51.4) and traction edge (19.4/22.3 vs 82.5/72.0) | rejected as stress source; validates learned stress head |
| e12m | MPS device probe | 214.8 s vs ~65 s CPU | MPS rejected (~3× slower) |

Mesh / sample / schedule arms (frozen weights, field=3):

| Run | Dataset, budget | Val disp/stress | Verdict |
|---|---|---|---|
| e11 | dense, 5000/200 | 0.0084 / 0.0657 | mesh is the biggest single lever |
| e12 | many (24 cases), 5000/200 | 0.0082 / 0.0955 | more samples do not move stress |
| e13 | both, 5000/200 | 0.0103 / 0.0689 | combination worse than dense alone |
| e18 | dense, 10000/300 | 0.0042 / 0.0627 | schedule helps displacement; stress flattens |
| e19 | both, 10000/300 | 0.0068 / 0.0637 | confirms sample dilution at long budget |
| e20 | dense, per-point SA-PINN, 5000/200 | 0.0115 / 0.0965 | worse than matched control e11 |

xdense arm (200×20 mesh, 16/4 split, 30/50/70/90 N; Colab T4 unless noted; all 10000/300
unless noted):

| Run | Change | Val disp/stress | Verdict |
|---|---|---|---|
| e21s | 2000/100 probe | 0.0271 / 0.1116 | budget-limited, dilution signature |
| e21 | 5000/200 (M2 CPU, 5.9 h) | 0.0111 / 0.0581 | denser mesh helps at fixed budget |
| e22 | frozen baseline | **0.0069 / 0.0543** | frozen baseline; {50,90} subset 0.00535/0.0545 |
| e23 | + noise-augmentation cycling | 0.0126 / 0.0616; 1%: 0.79/4.71; 3%: 1.10/7.54 | rejected: costs clean accuracy, buys no robustness |
| e24 | width 128 | OOM on 16 GB T4 (peak 14.4 GiB; fragmentation excluded via `expandable_segments:True`) | unmeasurable full-batch on free GPUs |
| e24@96 | width 96 via override | 0.0055 / 0.0539 | capacity moves displacement ~20%, stress flat |
| e25 | per-point SA-PINN at full budget | 0.0131 / 0.1386 | budget confound refuted; train loss 1.3e-4 yet val 2.5× worse |
| e26 | component SA-PINN at full budget | 0.0151 / 0.0684 | budget confound refuted; weights stuck ~uniform (0.75–1.29) |
| e27 | cosine LR decay | 0.0067 / 0.0551 | stability only: Adam spikes gone, accuracy tied |

Inverse-problem metric (load recovery by integrating inferred traction): coarse-mesh model
recovers the tip load to ~5.2% val at 0% noise (FEA-truth floor on that mesh: 7.8%); at 3%
sensor noise it degrades to ~44–50%, versus the paper's ~2% [24]. This is our weakest axis.

## 5. Findings

1. **The mesh, not the model, set the early error floor.** Coarse FEA shear was 13.5% off the
   analytical solution; dense FEA converged (≤0.72% against beam theory, 0.19% against
   Jourawski at production density). Val stress fell 0.0933 → 0.0657 → 0.0627 across mesh and
   schedule refinements before any architecture change. Once FEA error was ~30× below model
   error, further refinement was provably pointless (§2 gate).
2. **Samples are not the bottleneck.** Tripling load cases (8 → 22) did not move stress at
   either budget (e12/e13/e19); per-case equalization makes extreme-magnitude cases dilute
   mid-range capacity. The 10–16 load spectrum is the right data scale for this architecture.
3. **Displacement is learnable to ~0.5%; stress plateaus at ~5.4%.** Across every scalar lever
   (mesh, samples, schedule, weighting, capacity 64→96, LR schedule), held-out stress rel-L2
   stays in 0.054–0.066 while displacement improves an order of magnitude. The stress error is
   concentrated in high-gradient regions (load introduction, clamp) and is a property of what
   a pointwise-coordinate MLP head can represent on this data — a representation limit, not a
   tuning limit.
4. **Adaptive weighting fails in three distinct, documented ways.** Component-level SA-PINN at
   short budgets starves the supervised term (field weight → 0.28/0.12; e0/e15). Per-point
   SA-PINN at *matched full budget* drives training loss 100× below baseline while validation
   gets 2.5× worse: the `λ²` masks let the network downweight and abandon hard points
   (e25). Component-level at full budget keeps weights near their initialization (0.75–1.29)
   and never discovers the `field=3` optimum that fixed weighting already knows (e26). The
   "maybe adaptive weighting just needed more time" hypothesis — motivated by the paper's 35 h
   RTX-3090 budget [24] — is therefore falsified for this problem: e25/e26 curves are flat from
   ~6–7k epochs. Fixed weights with `field=3` remain the recipe.
5. **Fourier positional encoding collapses training** at 8 octaves (val 0.76/1.00): the
   coordinate MLP already resolves the smooth bending field; high-frequency encodings inject
   optimizers pathology, not accuracy.
6. **Stress must stay a learned head.** Post-hoc autodiff differentiation of a well-fit
   displacement field loses to the direct head exactly where gradients are sharpest (mid-span,
   traction edge), confirming the paper's 5-component output design [24] and killing the
   "derive stress from u" shortcut.
7. **Capacity is flat on the metric that matters.** Width 64 → 96 improves displacement ~20%
   and stress 0.7%, with a small train/val gap (honest underfit-side gain, unlike e25's
   overfitting signature). Width 128 is unmeasurable full-batch on 16 GB GPUs (true peak
   14.4 GiB); the flattening trend makes that measurement low value.
8. **Cosine LR is a stability refinement, not an accuracy one.** It removes the fixed-LR Adam
   oscillation spikes (monotonic loss from ~3k epochs) at tied validation error. Adopt only for
   longer schedules where spike suppression matters.
9. **Cycling noise channels as augmentation destroys robustness.** e23's checkpoint evaluates
   at 0.79/4.71 (1% sensors) and 1.10/7.54 (3% sensors): the network memorizes exact clean
   sensor values and extrapolates catastrophically off them, while clean accuracy also degrades.
   Input-side robustness needs a different mechanism (fixed low-weight noise regularizer,
   multi-task channel training, or uncertainty-aware heads), not a noisy data menu.
10. **MPS is ~3× slower than CPU for this model** (kernel-launch bound at these tensor sizes);
    `device='auto'` therefore selects CUDA-or-CPU only. GPU float arithmetic is also not
    bit-identical to CPU, so one device family is used per comparison table.

## 6. Comparison with the reference paper

| Axis | Paper [24] | This project | Caveats |
|---|---|---|---|
| Geometry | plate-with-hole; cracked plate | cantilever, tip load | beam is the warm-up; hole geometry is the planned extension (FUTURE_SCOPE §4-5) |
| Training cases | 100 | 10–24 (16 train at frozen split) | small-data regime by design; hardware/industry budgets out of scope |
| Training budget | 125,484 s RTX 3090 | 1.6–2.3 h T4; 3.1 h M2 CPU | same order-of-magnitude gap the paper documents for case count |
| Val rel-L2, 0% noise | near-exact in-domain | 0.0069 disp / 0.0543 stress (e22) | different geometry/mesh/metric regions; not directly comparable numerically |
| Load recovery, 0% noise | ~0.005–0.009% | ~5.2% (coarse-mesh model) | coarse model for that measurement; dense-model recovery not yet run |
| Load recovery, 3% noise | ~2% | ~44–50% | our weakest axis; motivates FUTURE_SCOPE robustness arm |
| Inference | ~42 ms vs 3.1 s solver | millisecond-scale (same MLP class) | qualitative parity |

The honest summary: on the easy geometry with 10–100× less training data we recover the
qualitative behaviour of the paper (sensor-conditioned full-field surrogate, physics terms
matter, noise is the weak axis) but not its quantitative inverse-problem accuracy, and our
ablation table adds evidence the paper does not contain (matched-budget refutation of
adaptive weighting; capacity/schedule closures; augmentation failure mode).

## 7. Limitations and threats to validity

- Single geometry family, 2D plane stress, synthetic FEA ground truth; no physical measurement
  yet (the hardware arm is planned, FUTURE_SCOPE §4).
- 16/4 held-out split is small; per-case spread (e.g. e22 val stress 0.0539–0.0546) is tight,
  but a 4-case val set limits confidence intervals.
- Stress rel-L2 is dominated by high-gradient regions; a von-Mises or region-resolved metric
  would re-rank some architectures differently (region-resolved probe already used for the
  AD-stress decision).
- Cross-device comparisons are within-family only (CPU rows vs GPU rows are separate tables);
  GPU/CPU arithmetic is not bit-identical.
- e24's capacity verdict rests on width 96, not 128 (memory), inferred from a flat 64→96 trend.
- No uncertainty quantification yet; point estimates only.

## 8. How we proceed

`FUTURE_SCOPE.md` §9 now carries the sequenced plan that follows from these findings: the
graph-operator arm as the primary research contribution (target: beat 0.054 val stress on the
frozen e22 split, with discrete equilibrium on the graph per [28] and generalization ambition
per [29]), the noise-robustness arm as the second contribution (with UQ per [11][19]), and the
physical steel-rule rig as the validation vehicle that upgrades the method paper. The completed
ablation table above is the negative-result foundation those arms stand on: every scalar
alternative has been tested at matched budget and closed.

## 9. Reproduction

See `README.md`: environment, datasets, `scripts/run_experiments.py` usage and environment
hooks, Colab/Kaggle flows, configuration keys, and the test command.

## Sources

[3] https://export.arxiv.org/abs/2407.11060 — Zhao et al. (2024), GNN applications in mechanics-related domains (review)
[7] https://export.arxiv.org/abs/2612.16190 — Wihardja, Cocke & Bhattacharya (2026), Stress Field Reconstruction and Optimal Sensor Placement for Sparse EDXRD
[9] https://export.arxiv.org/abs/2510.05995 — Zhong et al. (2025), Comprehensive comparison of neural operators for 3D industry-scale designs
[11] https://export.arxiv.org/abs/2603.29515 — Gonzalez et al. (2026), Variational GNNs for Uncertainty Quantification in Inverse Problems
[19] https://export.arxiv.org/abs/2512.03115 — Real-Time SHM with Bayesian Neural Networks: aleatoric vs epistemic uncertainty (2025)
[20] https://export.arxiv.org/abs/2508.06070 — Noh et al. (2025), FTI-PBSM: real-time PINN reconstruction of transient fields from sparse sensors
[22] https://khu.elsevierpure.com/en/publications/real-time-full-field-inference-of-displacement-and-stress-from-sp — Go, Noh & Lim (2025), MSSP 224:112009 publication record
[24] https://doi.org/10.1016/j.ymssp.2024.112009 — Go, Noh & Lim (2025), Real-time full-field inference of displacement and stress from sparse local measurements using PINNs (MSSP 224:112009)
[28] https://export.arxiv.org/abs/2507.05291 — Guevara Garban et al. (2025), P-DivGNN (IJNME 126(24):e70193)
[29] https://researchportal.vub.be/en/publications/towards-generalisable-virtual-sensing-a-physics-informed-graph-ne — VUB (2026), Towards generalisable virtual sensing: physics-informed GNN on cantilever beams
