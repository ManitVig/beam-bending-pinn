# FUTURE_SCOPE — Research Directions Beyond the Current Beam-Bending PINN

Prepared 2026-12-25 (overnight research pass). Purpose: identify a defensible research gap
that builds on our reference paper — Go, Noh & Lim (2025), *Mechanical Systems and Signal
Processing* 224:112009, real-time full-field inference of displacement and stress from sparse
local strain measurements using PINNs [24][22] — and on the coordinate-MLP surrogate we have
been building in this repository (`src/beam_pinn/pinn/model.py`: 6×30 MLP, inputs are
(x, y) plus 9 rosette strain channels, outputs are [ux, uy, sxx, syy, sxy], with equilibrium,
constitutive, Dirichlet, Neumann and sensor-matching losses).

The three candidate directions you listed, assessed honestly:

1. Physical steel-rule cantilever with a peripheral hole + strain rosettes + real-time digital twin.
2. CNN architecture for this data structure.
3. Graph neural network (GNN) architecture for this data structure.

Bottom line up front: direction 3 (GNN), done carefully, is the most defensible paper, and the
single biggest open problem in the literature we surveyed is *not* the architecture itself —
it is **sensor-conditioned, physics-consistent full-field reconstruction under real noise, with
uncertainty, validated on physical hardware**. Directions 1 and 2 are components of that paper,
not papers of their own. Details and a concrete plan follow.

---

## 1. What the reference paper actually leaves open

Go, Noh & Lim (2025) train one MLP per problem class; the network takes coordinates and
measured strain at sensor points as input and outputs displacement and stress fields, enabling
millisecond-level inference without retraining when the measured strain changes [24]. They
demonstrate it on 2D linear-elastic plates with a hole and a center-cracked plate, and recover
the unknown applied load by integrating the inferred stress field [22]. Their own follow-up work
extends the same idea to transient PDEs (FTI-PBSM) by replacing automatic differentiation in
time with fixed-step numerical differentiation, improving stability and extrapolation [20].

What that lineage does **not** solve, and what the surrounding literature confirms is still
open:

- **One geometry, one model.** The PINN is retrained per problem class; there is no mechanism
  that generalizes across geometries, hole sizes, or sensor placements within a single model.
  A 2026 VUB study on virtual sensing of cantilever beams explicitly frames per-structure
  recalibration as the pain point and asks whether a single GNN model can generalize across
  unseen geometries and loads without recalibration [29].
- **Noise and missingness are handled ad hoc.** The EDXRD stress-reconstruction paper (Dec
  2026) formulates full-field reconstruction from sparse, noisy strain data as a
  physics-constrained Bayesian inverse problem with optimal sensor placement as a first-class
  output — showing the field is moving from deterministic point estimates toward uncertainty-
  aware reconstruction [7]. A Bayesian-neural-network SHM framework (Dec 2025) similarly argues
  that spatially resolved aleatoric vs epistemic uncertainty is mandatory for trustworthy
  real-time digital twins [19].
- **Equilibrium is enforced softly, if at all, in graph models.** P-DivGNN (IJNME 2025) shows
  that adding a discrete divergence-free penalty to a MeshGraphNets-style architecture drives
  the predicted stress field to a *lower* divergence norm than the FE reference solution itself
  (3.2e-4 vs 9.2e-4 on their linear-elastic test set), with NMSE also improving [28]. That is
  the strongest published evidence that discrete-physics-informed GNNs beat both pure
  data-driven GNNs and, on physics-consistency metrics, the solver they are trained from.

## 2. Direction 2 first: why a plain CNN is the wrong fit

Our data is a structured FE mesh over a rectangle with three point sensors. A CNN seems natural
because the domain is a regular grid. But:

- CNNs on regular grids are exactly what the mesh-graph literature is trying to escape: they
  cannot represent the hole, cannot change resolution without retraining, and treat every pixel
  alike [3]. The moment the geometry gains a hole (direction 1), the "image" assumption breaks.
- Neural-operator comparisons on industry-scale 3D designs found no single architecture
  dominating across problem settings; model selection is still open and problem-dependent [9].
  Swapping an MLP for a CNN without a structural reason to prefer grid semantics would be an
  architecture swap, not a contribution.
- Where CNNs do appear in this niche (U-Net-style stress prediction for open-hole laminates),
  they are conditioned on laminate/stacking-sequence inputs — the novelty is the conditioning,
  not the convolution. (This claim is from a 2026 Composites Science & Technology paper we
  located via search snippets but could not fetch in full; treat as [unverified] until read.)

Verdict: **not a paper**. A CNN baseline is worth having in whatever comparison we run (it is
the natural "structured-grid" ablation against our MLP and any GNN), but "we tried a CNN" is
not a research gap.

## 3. Direction 3: GNNs — the real gap, stated precisely

GNNs are now a mature tool for mechanics: there are dedicated reviews [3], mesh-to-graph
field-prediction frameworks that learn stress/strain/deformation from hundreds of samples [26],
multipole and multigrid graph operators for parametric PDEs [10][16], variational physics-
informed GNNs for heterogeneous solids [2], and diffusion-based hierarchical GNN simulators for
nonlinear solid mechanics that specifically target the long-range/bending failure mode of local
message passing [1]. Graph operators with physics and geometry awareness are an active 2025-26
thread [12][13][14].

The closest works to our exact problem, and why each still leaves room:

- **P-DivGNN** [28]: reconstructs *micro-scale* stress fields from *mean macro-scale* stress on
  periodic microstructure meshes, with a discrete divergence loss. Different input modality
  (no sparse point sensors), different scale (microstructure homogenization), no noise study,
  no physical experiment, no uncertainty.
- **Maurizi et al.** [26]: mesh-to-graph field prediction for composites/lattices under load;
  no sparse-sensor conditioning, no physics loss, no experimental validation.
- **PI-GNN (Engineering with Computers, 2026)** [30]: MeshGraphNets-style surrogate with
  embedded shape functions and a Hellinger–Reissner variational principle for 3D industrial
  components; forward solver replacement, not inverse reconstruction from noisy sparse sensors.
- **VUB virtual sensing (2026)** [29]: graph-attention + LSTM on *dynamic* cantilever beams with
  a physics-informed regularizer; shows physics-informed regularization improves extrapolation
  (11.17% → 9.50% MAPE on longer unseen beams) and beats modal expansion (8.40% vs 19.93%
  in-distribution). Static, multi-axial rosette-based reconstruction with stress output and
  hardware validation is not covered.
- **DS-HGNN (2026)** [31]: dual-stream heterogeneous GNN for stiffened panels with
  physics-guided edge states; thin-walled structural components, forward prediction.
- **DS-PINN (2026)** [32]: decoupled spatiotemporal PINN reconstructing deflection and stress at
  multiple locations from three sparse deflection channels on real beams, with
  simulation-to-experiment fine-tuning; this is the closest *PINN* competitor to a physical
  digital-twin story, but it is still a coordinate/SIREN network, not a graph model, and it
  reconstructs at sensor-like locations rather than full fields.

**The gap, stated as a paper thesis:** a *sensor-conditioned, physics-consistent graph neural
operator* that maps sparse, noisy, multi-axial rosette readings + mesh geometry to full-field
displacement and stress, generalizes across load magnitude (and ideally hole geometry and sensor
placement) within one model, quantifies its own uncertainty, and is validated against a physical
steel-rule experiment — i.e., the union of [7]'s Bayesian inverse framing, [28]'s discrete
physics loss, and [29]'s generalization ambition, but for static elasticity from rosette strain
with hardware in the loop. No surveyed work does all five: (a) sparse point-sensor conditioning,
(b) full-field stress output, (c) discrete equilibrium loss on the graph, (d) uncertainty
quantification, (e) physical validation.

Why a GNN specifically fits *our* data structure: the FEA mesh in `data/cantilever_tipload.h5`
is already a graph (nodes = coords, edges = element connectivity); sensor readings attach
naturally as node features at three vertices; the hole (direction 1) is just a mesh modification
that a graph handles natively while an MLP retrain or CNN re-grid would not [3]. The mesh-to-graph
mapping is exactly the inductive bias Maurizi et al. exploit [26].

## 4. Direction 1: the physical experiment — component, not headline

The steel-rule cantilever with a peripheral hole and strain rosettes is the right *validation
vehicle*, and it upgrades the paper from "another benchmark" to "hardware-validated". But as a
standalone contribution ("we built a rig and a digital twin") it is engineering, not research:
PINN digital twins of beams are already demonstrated on simulated [5][6] and real [32] data, and
PINN-based DIC shows the measurement side is also crowded [21]. The experimental contribution
only becomes a paper when paired with the reconstruction question in §3: the hole gives a real
stress-concentration ground truth that sparse rosettes cannot see, and the noise (real rosette
data, not the noiseless `noise_0pct` channel we currently train on) makes the uncertainty
quantification meaningful. Our dataset builder already stores 0/1/3% noise variants per case
(`src/beam_pinn/dataset/builder.py`), so the synthetic-noise arm is nearly free.

Also worth noting for the rig: the iPINN sensitivity study from Leibniz Hannover (2025, found
via search) reports that sensor position and training-load-case coverage dominate prediction
accuracy for strain-based deformation reconstruction on a bent aluminum tube — an independent
argument for making sensor-placement generalization part of the model, not an afterthought.
That source was seen only as a conference-page snippet; treat as [unverified].

## 5. Recommended paper (Direction 3, absorbing 1)

Working title: *"Sensor-conditioned physics-informed graph operators for full-field stress
reconstruction from sparse rosette strain, with uncertainty quantification and hardware
validation."*

Architecture and method sketch, grounded in what already works:

1. **Graph construction**: FE mesh → graph (MeshGraphNets-style encoder/processor/decoder, as
   in [28][30]); rosette readings as node features at sensor vertices; load magnitude as a
   global conditioning feature (the reference paper shows the load is recoverable from the
   inferred stress field [22], so conditioning on it is physically motivated).
2. **Physics loss**: discrete divergence-of-stress penalty on interior nodes, following P-DivGNN's
   construction of a discrete divergence operator from nodal values [28]; plus strain–displacement
   and constitutive consistency, which PI-GNN embeds via mixed variational principles [30]. Our
   existing `calculate_losses` terms (equilibrium, constitutive, sensor) transfer conceptually;
   the autograd-based residuals become graph-operator residuals.
3. **Uncertainty**: variational/ensemble output heads. Variational GNNs for UQ in inverse
   problems are already established in this exact application area [11]; aleatoric vs epistemic
   separation is what SHM digital twins are argued to need [19].
4. **Generalization protocol**: train across load magnitudes (we have 10 cases at different P),
   hold out entire load cases (as the current notebook does with case_004/case_008), then extend
   the dataset builder to generate hole-geometry and sensor-placement variants — the builder
   already parameterizes `sensors` positions and geometry config [see `build_dataset`].
   Cross-geometry generalization is the VUB paper's ambition [29]; doing it *statically, with
   rosettes and stress output* is the delta.
5. **Hardware arm**: steel rule + peripheral hole + 3 rosettes; compare reconstruction against
   the FE model and against DIC if available; report the noise-robustness curve using the
   0/1/3% noise channels before the physical data arrives.

Baselines for the comparison table (all reproduced or re-trainable): our current coordinate MLP
(the reference-paper architecture [24]), a pure data-driven MeshGraphNets GNN (no physics loss,
cf. [28]'s P-GNN ablation), a CNN/U-Net grid model, and modal-expansion-style analytical beam
theory where applicable [29]. Metrics: relative L2 on fields (as now), divergence norm of
predicted stress [28], calibration of predictive uncertainty [11][19], and inference latency
(the reference paper's millisecond claim [24] is part of the value proposition).

Risk assessment: the pieces all exist in the literature; the novelty is the specific combination
plus hardware validation. The main technical risk is the small-data regime (10 load cases):
mitigate by (a) generating more FEA cases with the existing builder (loads, positions, hole
sizes, sensor placements are all parameters), and (b) physics losses, which are precisely what
makes small-data graph surrogates work [2][28][30].

Fallback paper if the hardware arm slips: drop §5.5 and submit as a pure method paper on
sensor-conditioned physics-informed graph operators with synthetic-noise robustness — still
publishable given [29] and [28] are recent but incomplete in this exact corner.

## 6. Sequenced plan (next ~8 weeks, part-time)

1. Weeks 1-2: finish and inspect the current MLP baseline (training run in progress); freeze its
   held-out numbers as the reference-paper-architecture baseline.
   (DONE 2026-12-27: frozen as e22 - xdense 16/4 split, val 0.0069 disp / 0.0543 stress; the
   completed ablation table that supersedes weeks 1-2 lives in REPORT.md sec. 4 and sec. 8
   below.)
2. Weeks 2-4: implement graph dataset extraction from the HDF5 (mesh → edge list, sensor node
   features) in `src/beam_pinn/`; MeshGraphNets-style baseline GNN, no physics loss.
3. Weeks 4-6: add discrete divergence + constitutive losses (port P-DivGNN's operator
   construction [28]); ablate physics on/off; add variational head [11].
4. Weeks 5-7 (parallel): extend `build_dataset` for hole geometry + sensor-placement variants;
   generate ~40-60 FEA cases.
5. Weeks 7-8: order hardware (steel rule, hole saw or pre-drilled rule, 3x single-axis or
   2x 45° rosette gauges,DAQ via HX711/Arduino or similar); write the reconstruction-comparison
   notebook. Hardware lead time is the only true external dependency; start the order early.

Venue targets: MSSP (the reference paper's journal [24]), Mechanical Systems and Signal
Processing methods tracks, or Engineering with Computers / CACAIE for the more computational
framing [27][30]. For a first submission as an undergraduate co-author, MSSP or
Engineering with Computers are realistic; the hardware validation is what differentiates from
the many simulation-only GNN papers.

## 7. What would change our mind

- If P-DivGNN's authors (or the VUB group) extend to sparse rosette conditioning + static
  elasticity + hardware before we finish, the gap narrows to "hardware validation only" — we
  would then reposition around the uncertainty-quantification arm [11][19] instead.
- If the steel rule shows 3D effects (width-wise strain variation) that a 2D plane-stress graph
  operator cannot represent, the honest move is a 2.5D or shell-aware graph — more work, but
  also a bigger paper. The mesh builder's plane-stress assumption is the first thing to check
  against physical data.

---

## 8. Experimental status and frozen baseline (2026-12-26)

All numbers below are validation relative L2 (disp / stress) on the two held-out load
cases (50 N, 90 N), seed 2026, full-batch Adam + L-BFGS, measured with the runner in
`~/.hermes/cache/scratch/run_experiments.py` against HDF5 datasets produced by the repo's
own builder.

**Frozen baseline (e18):** dense mesh (nx=100, ny=10 - the builder's default), 10-load
spectrum (10-100 N), width 64, fixed unit loss weights with field=3, per-case field
equalization, 10000 Adam epochs + 300 L-BFGS: **val 0.0042 disp / 0.0627 stress**
(train 0.0062 / 0.0627).

**Closed levers (each tested against the frozen config, one variable at a time):**

| Lever | Result | Verdict |
|---|---|---|
| Coarse (nx20, ny2) -> dense mesh | stress 0.0933 -> 0.0657 at 5k budget; -> 0.0627 at 10k | Biggest single lever. Coarse FEA shear was 13.5% off analytical (Jourawski); dense FEA converged (0.72%). The old 9.3% "floor" was a data artifact. |
| Samples 8 -> 22 loads | worse at both budgets: e13 0.0103/0.0689 (5k), e19 0.0068/0.0637 (10k) vs e11 0.0084/0.0657, e18 0.0042/0.0627 | Closed. Equalization gives 5-15 N extremes equal weight, diluting mid-range capacity; 10-load spectrum wins. |
| Schedule 5k -> 10k | disp 0.0084 -> 0.0042; stress 0.0657 -> 0.0627 | Kept. Curve flattens ~10%/1000 epochs at 10k; 20k untested, expected marginal. |
| Component-level SA-PINN (softmax weights) | field weight collapses to 0.28 (e0) / 0.12 (e15); val worse both times | Rejected. The mechanism starves the data term. |
| Per-point SA-PINN (paper mechanism, m(lambda)=lambda^2) | e20: 0.0115/0.0965 vs e11 0.0084/0.0657 at matched budget; lambda^2 means show physics terms starved instead (equilibrium 0.28, constitutive 0.16, field 0.58) | Rejected. Second independent mechanism of the same failure: adaptive weighting misallocates capacity away from the term the task needs. SA-PINN family closed with two-mechanism evidence. |
| Fourier positional encoding (8 octaves) | e4: training collapse, val 0.76/1.00 | Rejected. |
| AD-derived stress (autograd + Hooke from displacement) | region-resolved post-hoc vs dense FEA truth: head beats AD at mid-span (1.5/23.3 vs 4.4/51.4) and at the traction edge (19.4/22.3 vs 82.5/72.0); tie at clamp (data-limited, both ~100% sxy) | Rejected as stress source. Validates the paper's direct 5-component head + soft constitutive loss design; differentiation amplifies smooth-field error where gradients are sharpest. |
| MPS (Apple GPU) training | ~3x slower than CPU for this tiny model | Rejected. |

**Load recovery (paper's inverse-problem metric, Go et al. Sec 4.1):** coarse-mesh model
recovers the tip load to ~5.2% val at 0% noise (FEA-truth floor on that mesh: 7.8%);
paper reports 0.005-0.009% on a 16,772-node mesh with 100 training cases and 125k s of
GPU training. At 3% sensor noise our model degrades to ~44-50% val vs the paper's ~2%:
**noise robustness is the weakest axis** and the most relevant one for a physical
steel-rule twin. Per-point masks failed, so weighting is not the fix; input-side
robustness is. Cycling augmentation over the noise_1pct/3pct sensor channels was
tested (e23) and rejected - see the 2026-12-27 part-2 update below; a fixed-weight
noise regularizer or multi-task channel training remain untested candidates.

**Update (2026-12-27, GPU runs):** e21s (xdense, 2000/100) confirmed budget-limited wide-split
training (val 0.0271/0.1116, with the dilution signature). e21 (xdense, 5000/200, CPU 5.9 h) gave
val 0.0111/0.0581 and a {50,90} subset of 0.00925/0.0591 - better than e13's 0.0103/0.0689 at
matched budget, so the denser mesh helps at fixed budget, and the dilution signature disappears at
full budget. e22 (xdense, 10000/300, Colab GPU, 1.75 h - ~6.7x faster than the throttled laptop
CPU) gave val 0.0069/0.0543 over the four val loads and a {50,90} subset of 0.00535/0.0545:
**new stress champion** (vs e18's 0.0627) with displacement still marginally behind e18's
narrow-split 0.0042. **New frozen baseline: e22's config** (xdense (200,20) mesh, 16/4 split at
30/50/70/90 N, width 64, fixed weights field=3, 10000 Adam + 300 L-BFGS). Val stress is now flat
across loads (0.0539-0.0546); val displacement still decays with load (0.0094 at 30 N to 0.0034 at
90 N). Adam oscillation spikes are visible at fixed lr on this point density; cosine decay is an
untested refinement. Colab workflow: `notebooks/run_experiments.ipynb` clones the repo (datasets
are tracked since the .gitignore change) and runs any CONFIGS entry on CUDA.

**Update (2026-12-27, GPU runs, part 2 - matched-budget verdicts, Colab T4):** e23
(noise augmentation cycling noise_0/1/3% sensor channels per epoch, otherwise the e22
config, 1.6 h) gave clean val **0.0126/0.0616** vs e22's 0.0069/0.0543 - worse on both
axes - and per-channel evaluation of the same checkpoint gave 1% **0.79/4.71** and 3%
**1.10/7.54**: the net memorizes clean sensor values and extrapolates catastrophically
off them, so cycling buys no robustness while costing clean accuracy; loss spikes at
channel switches (0.44 at ep 1800, 0.82 at ep 7500) mark the perturbation. Rejected as
implemented. e25 (per-point SA-PINN at e22's full 10000/300 budget - the budget-confound
test) gave val **0.0131/0.1386**, 2.5x worse stress than e22, despite a final training
loss of 1.3e-4 (~100x below e23's 1.2e-2 and far below e22's plateau): per-point lambda^2
masks let the model downweight and effectively abandon hard high-gradient points to crush
training loss - visible in per-case train stress (0.079-0.238) and a starved sensor weight
(0.09). e26 (component-level SA-PINN, trainable softmax, same budget) kept its weights at
0.75-1.29 across all six components (near-uniform from init, never discovering the field=3
optimum) and gave val **0.0151/0.0684**. Budget confound refuted for both variants; the
family is now closed with three distinct failure signatures (component starvation at short
budgets e0/e15, hard-point suppression at full budget e25, weight stagnation at full budget
e26), and the paper's ~35 h RTX-3090 budget does not rescue it: e25/e26 curves are flat
from ~6-7k epochs.

**Update (2026-12-27, GPU runs, part 3 - capacity and schedule probes, Colab T4):** e24
ran at width 96 via RUN_CONFIG_OVERRIDE; width 128 OOMs full-batch even on a 16 GB T4
(true peak ~14.4 GiB - expandable_segments:True recovers the 2.1 GiB of stranded
fragmentation but does not change the peak), so 96 is the measurable capacity step. e24@96
gave val **0.0055/0.0539** vs e22's 0.0069/0.0543 at 1.3x epoch cost: displacement improves
~20% while stress stays flat within 1%, with a small train/val gap (no overfitting
signature). Capacity 64 -> 96 therefore does not move the stress floor: the ~0.054 val
stress is a representation limit, not a capacity, data or mesh limit, and the flattening
64 -> 96 trend makes a width-128 verdict (which free GPUs cannot measure full-batch) low
value. e27 (cosine lr decay toward 5e-6, otherwise the e22 config) eliminated the
fixed-lr Adam oscillation spikes - monotonic loss from ~3k epochs to a 1.09e-3 finish -
but left val tied with e22 (**0.0067/0.0551**): a stability refinement, not an accuracy
one; adopt only if longer runs need spike suppression.

**Replica run 1 (2026-12-28, Colab T4, both.h5 20/4 split, 2334 collocation points,
minmax residual scaling, seed 2026):** 20,000 Adam iterations (iteration cap) + 500 L-BFGS
closure evals in 15,545 s (~4.3 h). The weight-excluding (unweighted) total fell 1.04e1 ->
1.72e-3 but did NOT reach the 6e-4 paper gate: **FAILED CONVERGENCE GATE**, reported loudly
by the runner and recorded in the results row, never silently frozen. Tail decay is ~1.6-1.7x
per 10k iterations, so the target is roughly one more doubling away (~+15-25k iterations) -
the gate miss is iteration-limited, not divergent. Periodic loss spikes (unweighted jumping
to 1e-2..7e-2 near iterations 3600, 12600, 16800, 17200, 19500, each recovering) are the
lambda gradient-ascent oscillating at the paper's 5e-3; kept for fidelity and noted. Lambda
means finished above the U[0,100] init (grad 122, const 109, nbc 140, dbc 80, data 71):
ascent is unbounded above, as documented. L-BFGS dropped the weighted loss 58.5% in 500
evals and was still descending at max_iter, so it reports converged=False honestly.
Evaluation numbers (field rel-L2, load recovery) were not captured with this paste; the
run's checkpoint and resume path now exist (CHECKPOINT_EVERY=2000, RESUME=True) so the
recommended follow-up - MAX_ADAM_ITERS 40-50k, LBFGS_MAX_ITER 2000 - is disconnect-safe on
a single or split Colab session.

**Replica run 2 (2026-12-28/29, Kaggle T4, same config as run 1, MAX_ADAM_ITERS 40k,
LBFGS_MAX_ITER 2000):** the Adam gate MET at iteration 37,501 (weight-excluding total
5.992e-4 <= 6e-4), confirming run 1's iteration-limited reading (~17.5k extra iterations,
as predicted). 31,610 s (~8.8 h). The lambda-ascent spikes persisted throughout (largest at
iteration 35,100: unweighted 2.9e-1, recovered by 35,200) without preventing convergence.
Lambda means grew further above the U[0,100] init (grad 197, const 145, dbc 165, nbc 221,
data 92). The L-BFGS stage remained truncated at 2,000 closure evals: weighted loss
8.85e5 -> 5.56e4 (93.7% relative drop) with converged=False reported honestly - the paper
refines until convergence, so `continue_lbfgs()` now exists to extend the stage from a
restored checkpoint and report its own status. The Kaggle session paused before the eval
cell could run; the notebooks now carry a self-contained recovery cell (checkpoint + seed
regenerated collocation, no training symbols) so evaluation survives session loss.
Evaluation numbers for run 2 were not captured at paste time.

**Replica evaluation (workstation GTX 1650S, run-2 weights, eval-only, 2026-12-29):** clean
held-out (both.h5, 30/50/70/90 N) pooled rel-L2 **0.0293 disp / 0.0805 stress** (per-case
0.0104-0.0506 / 0.0632-0.1195). With 3% sensor noise: 5.79 / 23.92 - the clean-trained
replica is NOT input-noise robust, the same verdict as extended-arch e23 and the standing
motivation for FUTURE_SCOPE P2. Load recovery after the sign-convention fix (the signed
edge-traction resultant is -P because the tip load acts in -y; the first workstation row
compared against +P and doubled every error): **5.7 / 12.7 / 11.0 / 8.5%** at 0% noise
(magnitudes within 6-13% of the applied loads), versus the paper's 0.005-0.009% and the
extended-arch coarse model's ~5.2% - same order, far from the paper. Field metrics are worse
than extended-arch e22 (0.0069/0.0543 on the same held-out magnitudes): the supervised field
loss the paper omits is doing real work on this geometry, and the paper-faithful variant pays
that price. Cross-device reproducibility: 1650S gated at 37,515 Adam iterations vs the T4's
37,501, and final lambda means agree within ~0.5% (196.6/145.5/164.8/220.9/91.4 vs
197.1/145.2/164.6/220.8/91.5).

**Replica run 3b (2026-12-29, workstation, L-BFGS continuation from the restored
checkpoint):** 3,425 closure evals (stopped by torch's internal tolerances; the conservative
relative-drop criterion still reports converged=False, rel drop 3.27e-1), weighted loss
2.11e4 -> 1.42e4; checkpoint re-saved. Clean held-out improved to **0.0156 disp / 0.0737
stress** (from 0.0293/0.0805): the truncated refinement stage was leaving real accuracy on
the table, displacement nearly halved. Load recovery unchanged within case scatter
(6.8-11.7% vs 5.7-12.7% before), i.e. the inverse-problem error is not optimizer-
truncation-limited. The gap to extended-arch e22 (0.0069/0.0543) narrows but persists: the
omitted supervised field loss still matters.

**Ablation run (2026-12-30/31, workstation 1650S, AblatedModel primary two-component
configuration, both.h5 20/4, 2,334 collocation points, min-max scaling):** Adam gate met at
34,603 iterations (unweighted 5.999e-4; 66,435 s ~ 18.5 h on the 1650S); L-BFGS stopped
early at 12,210 closure evals on torch's internal tolerances (weighted loss 7.62e5 ->
9.05e3, rel drop 98.8%, grad_inf 3.58e5) and the audited classifier reports
converged=False - budget not exhausted but gradient not stationary. Held-out results:
clean **0.0218 disp / 0.0699 stress** vs replica 0.0156/0.0737, i.e. comparable clean
accuracy with six of nine sensor features deleted; stored 3%-noise channel
**0.0466/0.1473** vs replica 5.5583/28.0291 - the 356x/380x distribution-shift blow-up is
eliminated, leaving only 2.1x clean degradation; independent per-feature component-wise 3%
noise (5 fixed seeds, training-only sigmas): **0.0245 +/- 0.0025 disp / 0.0769 +/- 0.0019
stress**, 1.1x clean. Load recovery: clean 4.5-8.7%; stored 3% 4.0-46.8% (worst case_013,
where the small-signal eyy feature at 0.9L receives 28% of its own std under global-RMS
noise scaling); no sign inversions and no 10^4%-class outliers anywhere. Verdict: removing
the zero-signal exy input removes the shift blow-up (reports/noise_sensitivity_diagnosis.md);
the residual stored-channel sensitivity lives on the small-signal eyy feature, not on exy.

**Open:** with e23-e27 closed, every scalar lever on the frozen architecture is exhausted
(mesh density, sample count/split, schedule length, loss weighting, capacity, lr schedule).
The graph-operator arm (FUTURE_SCOPE Sec 3) now has both a clean target - beat 0.054
stress rel-L2 on converged dense data (e22 baseline) - and a completed ablation table
showing no scalar alternative gets there; that negative-result table is itself part of the
paper framing. The second open axis is input-side robustness: 3%-noise load recovery
(~44-50% val today vs ~2% in the paper). A regularizer probe (weight decay or val-based
early stopping) remains a cheap optional check against the e25 overfitting signature.

## 9. Proceeding plan given the completed ablations (added 2026-12-27)

With the scalar ablations closed (REPORT.md sec. 4: mesh, samples, schedule, weighting,
capacity and lr schedule all rejected at matched budget; frozen baseline e22 = 0.0069 disp /
0.0543 stress val), the sec. 5-6 plan is re-sequenced as:

1. **P1 - operator arm baseline (next GPU window).** Graph/Fourier operator head on the same
   xdense 16/4 split and the same rel-L2 metric (configs e30+): MeshGraphNets-style
   encoder/processor/decoder over the FE mesh graph, no physics loss first, then the discrete
   divergence penalty of [28]. Success criterion: val stress below 0.054 at equal-or-lower GPU
   cost; if operators also plateau there, the representation-limit claim of REPORT.md sec. 5.3
   extends to them and we reposition per sec. 7.
2. **P2 - noise-robustness arm (parallel, cheap).** e23 showed cycling augmentation destroys
   clean accuracy and buys nothing; test fixed low-weight sensor-noise regularization and
   multi-task channel training on the e22 config (e31/e32), evaluated per-channel exactly as
   e23 was. Target: 3%-noise load recovery toward the paper's ~2% [24] instead of today's
   ~44-50%.
3. **P3 - dataset extension.** Extend `build_dataset` for hole-geometry and sensor-placement
   variants (~40-60 FEA cases) so cross-geometry generalization is measurable per [29]; start
   the hardware order (steel rule, rosettes, DAQ) per sec. 6 step 5 early - lead time is the
   only true external dependency.
4. **P4 - uncertainty heads.** Variational/ensemble output heads per [11][19] on the winning
   arm; calibration enters the sec. 5 comparison table.
5. **P5 - paper assembly.** Method paper = P1 + P2 + P4 with P3 hardware as the validation
   vehicle (sec. 5); the no-hardware fallback remains publishable per sec. 5.

Decision rules: if P1 fails to beat 0.054 stress at matched budget, do not chase architecture
variants - reposition around UQ plus hardware validation (the sec. 7 move); if P2's 3%
recovery stays above ~10%, sensor-position optimization becomes the next lever per [7].

## Sources

[1] https://export.arxiv.org/abs/2506.06045 — Würth et al. (2025), Diffusion-Based Hierarchical GNNs for Nonlinear Solid Mechanics (ROBIN)
[2] https://export.arxiv.org/abs/2609.10983 — Yadav, Das & Annabattula (2026), Variational physics-informed GNN for heterogeneous solid mechanics
[3] https://export.arxiv.org/abs/2407.11060 — Zhao et al. (2024), A review of graph neural network applications in mechanics-related domains
[5] https://export.arxiv.org/abs/2401.08667 — Yang et al. (2024), Data-Driven PINNs: A Digital Twin Perspective
[6] https://export.arxiv.org/abs/2405.08406 — Sahin et al. (2024), Hybrid Digital Twin: PINNs as Surrogate of a Reinforced Concrete Beam
[7] https://export.arxiv.org/abs/2612.16190 — Wihardja, Cocke & Bhattacharya (2026), Stress Field Reconstruction and Optimal Sensor Placement for Sparse EDXRD
[9] https://export.arxiv.org/abs/2510.05995 — Zhong et al. (2025), Comprehensive comparison of neural operators for 3D industry-scale designs
[10] https://export.arxiv.org/abs/2006.09535 — Li et al. (2020), Multipole Graph Neural Operator for Parametric PDEs
[11] https://export.arxiv.org/abs/2603.29515 — Gonzalez et al. (2026), Variational GNNs for Uncertainty Quantification in Inverse Problems
[12] https://export.arxiv.org/abs/2508.09627 — Physics- and geometry-aware spatio-spectral graph neural operator (2025)
[13] https://export.arxiv.org/abs/2411.15178 — AMG (2024), Multi-Graph Neural Operator Framework for PDEs on Arbitrary Geometries
[14] https://export.arxiv.org/abs/2504.08277 — Mollified Graph Neural Operators (2025), AD for physics-informed neural operators
[16] https://export.arxiv.org/abs/2605.31013 — Physics-Informed Coarsening for Multigrid Graph Neural Surrogates (2026)
[19] https://export.arxiv.org/abs/2512.03115 — Real-Time SHM with Bayesian Neural Networks: aleatoric vs epistemic uncertainty (2025)
[20] https://export.arxiv.org/abs/2508.06070 — Noh et al. (2025), FTI-PBSM: real-time PINN reconstruction of transient fields from sparse sensors
[21] https://export.arxiv.org/abs/2409.00956 — Li et al. (2024), PINN-DIC: Physics-Informed Neural Network Based Digital Image Correlation
[22] https://khu.elsevierpure.com/en/publications/real-time-full-field-inference-of-displacement-and-stress-from-sp — Go, Noh & Lim (2025), MSSP 224:112009 publication record
[24] https://doi.org/10.1016/j.ymssp.2024.112009 — Go, Noh & Lim (2025), Real-time full-field inference of displacement and stress from sparse local measurements using PINNs (MSSP 224:112009)
[26] https://www.nature.com/articles/s41598-022-26424-3 — Maurizi, Gao & Berto (2022), Predicting stress, strain and deformation fields in materials and structures with GNNs (Sci Rep 12:21834)
[27] https://api.crossref.org/works/10.1111%2FMICE.13312 — Taghizadeh, Nabian & Alemazkoor (2024), Multifidelity GNNs for mesh-based PDE surrogate modeling (CACAIE 40:841-858)
[28] https://export.arxiv.org/abs/2507.05291 — Guevara Garban et al. (2025), P-DivGNN: physics-informed GNNs to reconstruct local fields (IJNME 126(24):e70193)
[29] https://researchportal.vub.be/en/publications/towards-generalisable-virtual-sensing-a-physics-informed-graph-ne — VUB (2026), Towards generalisable virtual sensing: physics-informed GNN on cantilever beams
[30] https://link.springer.com/article/10.1007/s00366-026-02459-2 — PI-GNN (2026), physics-informed graph learning surrogate for 3D structural field prediction (J Eng Comput)
[32] https://europepmc.org/article/MED/42944498 — DS-PINN (2026?), decoupled spatiotemporal PINN for multi-location beam response reconstruction