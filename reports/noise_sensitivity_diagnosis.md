# Noise-sensitivity and L-BFGS convergence diagnosis — paper-replica PINN

Date: 2026-12-30. Scope: why a model that scores 0.0156/0.0737 (disp/stress pooled rel-L2) on
clean held-out sensors collapses to 5.79/23.92 on the stored 3% noise channel, and whether the
L-BFGS stage genuinely converged. Evaluation-only: no retraining, no refit of normalization,
no change to the baseline model, noise channels, physics losses or boundary conditions.

Checkpoint used for the numbers below: a **reduced-budget diagnostic checkpoint**
(`BEAM_SCRATCH=replica_diag`, 600 collocation points, 4,000 Adam iters, gate `cap_reached`,
clean pooled disp 0.8733 / stress 1.7112). Diagnostics A and B are checkpoint-independent
(data + normalization properties). Diagnostics C and D are **not discriminative on this
checkpoint** (its clean baseline is ~untrained, so every noise model scores ≈ its own clean
error); the script now warns and flags this, and the production-checkpoint command is in §8.

## 1. Hypothesis verdicts

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Noisy inputs leave the training normalization box (distribution shift) | **Supported (structural)** | §2: 30.6% of noisy val features outside [−1,1]; max \|normalized noisy\| = 40.0; clean outside = 0.0 |
| H2 | Model is intrinsically sensitive to sensor perturbations | **Confirmed on the production checkpoint, as a secondary amplifier** | §3: amp_disp ≈ 236 and amp_stress ≈ 1579 at a 3%-RMS perturbation; but in-box signal-relative noise (models B/D) only degrades error 1.3–3.6×, so sensitivity is real yet the εxy channel dominates |
| H3 | The noise definition is excessively aggressive per component | **Supported as amplifier** | §2: same σ = 3%×global-RMS for all 9 features ⇒ 0.8% of exx signal at sensor 0 but ~2500% of exy signal |
| H4 | Training/convergence issue causes the noise fragility | **Not supported as primary cause** | §4: L-BFGS non-convergence is real but orthogonal; shift mechanisms exist independently of optimality |

## 2. Distribution shift and noise scale (diagnostics A, B)

Diagnostic A (`noise_distribution_report.csv`): over the 4 held-out cases × 3 sensors ×
3 components, **30.6%** of noisy (3%) normalized features fall outside the training
min–max box [−1, 1]; the largest |normalized noisy| value is **40.0**. Clean validation
values are **never** outside (0.0%) — the shift is noise-induced, not load-case
extrapolation.

Diagnostic B (`noise_scale_analysis.csv`, both.h5, 24 cases pooled): the generator
(`sensors.py`) uses one σ per case = 3% × global field RMS, applied identically to all nine
features, while component signal scales differ by orders of magnitude:

| component | train std | train range | noise σ | σ / train std | σ / range |
|---|---|---|---|---|---|
| exx (sensor 0) | 2.82e-5 | 8.87e-5 | 2.28e-7 | 0.008 | 0.003 |
| eyy (sensor 0) | 8.53e-6 | 2.68e-5 | 2.67e-7 | 0.031 | 0.010 |
| exy (sensor 0) | 8.68e-9 | 2.73e-8 | 2.17e-7 | **25.0** | **7.9** |
| eyy (sensor 2) | 9.47e-7 | 2.98e-6 | 2.67e-7 | 0.28 | 0.09 |
| exy (sensors 1,2) | ~8.7e-9 | ~2.7e-8 | 2.17e-7 | ~25 | ~7.9 |

Root-cause chain: sensors sit exactly on the **top free surface** (y = +H/2, snapped to mesh
nodes with zero offset), where εxy ≈ 1.2e-9 (free-surface shear-free condition; field |εxy|
at sensor x-positions ~1e-9, reaching 1.5e-6 only near load/clamp edges). Min–max
normalization stretches that near-constant 2.7e-8-wide range to [−1, 1], so a global-RMS
σ (1e-5…2e-5 scale) becomes ~8–25 feature ranges in normalized space — inputs land at
|norm| up to 40, deep in extrapolation. Sensor 2's eyy (small-signal component) is the
secondary shift source (0.28 of its std). "3% noise" is therefore not 3% per feature: it is
0.8% of exx signal but ~2500% of exy signal.

## 3. Sensitivity and noise-model decomposition (diagnostics C, D) — production checkpoint

Run on the trained production checkpoint (clean baseline 0.0156 / 0.0737, so the comparison
is discriminative; `diagnostics_cd_discriminative: true`). Pooled errors, mean over 5 fixed
seeds (A_stored is the single stored channel; A_global_rms varies realization-to-realization,
disp 1.62–16.31, so its mean is quoted with that spread in mind):

| noise model | exy σ (abs) | exx σ (abs) | in-box frac | disp | stress | load rel |
|---|---|---|---|---|---|---|
| clean | 0 | 0 | 1.00 | 0.0156 | 0.0737 | ~0.07–0.11 |
| A stored / global RMS | 2.2e-7 (25× std) | 2.3–5.4e-7 | 0.69–0.72 | 5.56 / 6.37 (1.6–16.3) | 28.0 / 38.3 (8.6–101.8) | 231 / 74–587 |
| B train-std (3%/comp) | 2.3e-10 | 6.2–9.3e-7 | 1.00 | 0.056 (0.037–0.087) | 0.189 (0.124–0.236) | 0.14–0.55 |
| C train-range (3%/comp) | ~1.0e-9 | 1.9–3.5e-6 | 0.94–0.97 | 0.338 (0.223–0.395) | 1.226 (0.835–1.538) | 0.77–2.05 |
| D multiplicative 3% | ~4.5e-10 | 5.3e-7–1.7e-6 | 1.00 | 0.025 (0.019–0.035) | 0.096 (0.071–0.121) | 0.08–0.23 |

Decomposition. B perturbs exx **more** than A does (6–9e-7 vs 2.3e-7) while keeping exy clean
and every feature in-box, yet scores 100× better than A (0.056 vs 5.6–6.4). C perturbs exx
~10× more than A and exy ~200× less, scoring 0.34 vs A's 6.4. The catastrophe therefore lives
almost entirely in the **exy direction**: min–max normalization divides the 2.7e-8-wide exy
range into the network input, so the physical-space Jacobian gain on exy is ~1e14 per unit
strain vs ~1e11 for exx (~3000×, `noise_jacobian_report.json`), and A's σ of 2.2e-7 is 25×
that feature's entire training std. Any perturbation of exy is multiplied by that gain before
the network even sees it.

Intrinsic sensitivity is real but secondary: with everything in-box and signal-relative
(B/D), error still degrades 1.3–3.6× over clean (disp 0.016 → 0.025–0.056), and at the
3%-of-RMS finite-perturbation level the field moves ~236× (disp) / ~1579× (stress) its own
relative size per unit relative input change (`diag_c_amp_at_3pct`). So the model is not
locally flat; it is merely not the dominant failure mode.

Historical note: the same script run on the reduced-budget local checkpoint (clean 0.8733)
produced non-discriminative C/D rows (every model ≈ its own untrained baseline); the script
now warns and flags that case (`diagnostics_cd_discriminative: false`) so it cannot be
misread.

## 4. L-BFGS convergence audit (task §7)

Historical test: `lbfgs_converged = bool(drop <= rel_tol)` with
`drop = (start - end)/|start|`. A **negative** drop (loss increase) satisfies `drop <= rel_tol`
and was misclassified as convergence; a small drop also does not imply stationarity. **Fixed**:
`lbfgs_convergence_status()` now classifies `loss_increased` / `converged_stationary`
(grad_inf ≤ tolerance_grad) / `stalled_or_line_search_failed` / `budget_exhausted` /
`stopped_early`; a loss increase is never convergence; torch tolerances are set explicitly
(tolerance_grad=1e-7, tolerance_change=1e-9) and reported; closure evals (line-search calls)
are reported separately from optimizer iterations. Unit-tested
(`test_lbfgs_convergence_status_classification`).

Dynamic audit (`lbfgs_convergence_report.json`): diagnostic ckpt grad_inf = 2.47e5,
grad_l2 = 1.01e6 → not stationary; a 50-eval rerun ends `budget_exhausted`. Direct gradient
probe on the production checkpoint (workstation diagnostic run): grad_inf = 3.20e5,
grad_l2 = 1.50e6 → not stationary, 50-eval rerun also `budget_exhausted`. Production
checkpoints: run 2 and run 3 ledgers report `converged=False` with 93.7%/97.6% weighted-loss
drops → also not stationary. **Verdict: L-BFGS has not genuinely converged in any run to
date**; post-fix reporting is honest, and no historical run actually increased its loss, so
the latent bug never produced a wrong "converged" claim in the record — but the test was wrong
and is now correct. Adam-gate status before L-BFGS: production runs 2/3 met the paper gate
(37,501 / 37,515 iters, unweighted ≤ 6e-4) before freezing λ and refining; the diagnostic ckpt
did not (cap_reached) and is labelled as such everywhere it appears.

## 5. Sensor placement and component magnitudes (task §6)

Requested positions (0.1L, 0.5H), (0.5L, 0.5H), (0.9L, 0.5H); the beam spans y ∈ [−H/2, H/2],
so all three sit on the **top surface**, not the neutral axis; snapped coordinates equal the
requested ones exactly (mesh nodes exist at those points). Component magnitudes at the
sensors (both.h5, pooled over 24 cases): exx mean 2.7e-5 / std 2.5e-5; eyy mean −8.1e-6 /
std 7.5e-6; exy mean −1.5e-8 / std 8.2e-9 (range 2.7e-8) — exy is ~3 orders below exx and
carries no load-discriminating information at any sensor (per-sensor exy std ≈ 8.2e-9 for all
three). exx at 0.1L/0.5L/0.9L spans the bending-moment range (4.3e-7…3.9e-6 at case_005) and
is informative; eyy is Poisson-coupled to exx (partially redundant); exy is zero-signal.
Sensor locations were **not** changed (evidence first, per task).

## 6. Other pipeline checks (task §8)

Sensor ordering identical train/eval (same case dicts and channel keys); component ordering
(exx, eyy, tensor exy) consistent with autodiff `strain_from_gradients`; tensor-shear
convention verified earlier (median strain3/stress3 × G = 0.5); noisy channel selected at
eval via `noise_channel`; normalization buffers come from the checkpoint and are never refit
at eval; no duplication/reshape faults found; same sensor positions train/eval; BC and load
signs consistent (traction target (0, −P/(tH)); load recovery uses the signed −P convention,
fixed and re-verified); the script loads exactly the checkpoint path given and ledger rows
carry their mode; noise realizations are seeded independently per level in the builder and
eval reads the stored channels exactly. The earlier load-sign discrepancy is not present in
current code.

## 7. Classification: implementation errors vs methodology limitations

Implementation errors, **fixed**: L-BFGS convergence test (negative-drop misclassification);
CUDA device normalization in the edge quadrature; load-sign convention; `lambda_report`
requires_grad warning; earlier stale-checkpoint and resume-path issues.

Methodology/data limitations, **not bugs** (candidates for approved extensions only):
global-RMS noise scaling (component-blind); top-surface sensor placement making εxy
zero-signal; min–max normalization of near-constant features (amplifies noise into deep
extrapolation); clean-only training per the paper (noise augmentation is a category-C
extension requiring explicit approval); unbounded λ ascent (observed means 100–220) as a
contributor to ill-conditioning.

## 8. Reproduction

Local diagnostic checkpoint:

    BEAM_SCRATCH=/Users/manitvig/.hermes/cache/scratch/replica_diag \
    REPLICA_OVERRIDE='{"N_COLLOCATION": 600, "MAX_ADAM_ITERS": 4000, "LBFGS_MAX_ITER": 800, "CHECKPOINT_EVERY": 1000}' \
    ./venv/bin/python scripts/run_replica_local.py
    ./venv/bin/python scripts/diagnose_noise_sensitivity.py \
        --ckpt /Users/manitvig/.hermes/cache/scratch/replica_diag/paper_replica_both.pt \
        --out runs/noise_diagnosis

Production checkpoint (workstation; resolves H1 vs H2 decomposition). Executed 2026-12-30 on
the workstation; its outputs live at `runs\noise_diagnosis_prod` on that machine and the
numbers in §3 are from that run:

    set BEAM_SCRATCH=runs\paper_replica_model
    python scripts/diagnose_noise_sensitivity.py --ckpt runs\paper_replica_model\paper_replica_both.pt --out runs\noise_diagnosis_prod

Tests: `PYTHONPATH=src ./venv/bin/python -m pytest tests/ -q` (25 passed).

## 9. Files created / changed

Created: `scripts/diagnose_noise_sensitivity.py`; `runs/noise_diagnosis/`
(`noise_distribution_report.csv`, `noise_scale_analysis.csv`, `noise_sensitivity_report.csv`,
`noise_jacobian_report.json`, `noise_model_comparison.csv`, `lbfgs_convergence_report.json`,
`fig_normalized_inputs.png`, `fig_sensitivity.png`, `fig_noise_scale.png`,
`diagnosis_summary.json`); this report.
Changed: `src/beam_pinn/pinn/model-paper-replica.py` (convergence-audit fix, explicit torch
tolerances, richer status fields in `train_paper_replica` / `continue_lbfgs`);
`tests/test_paper_replica.py` (convergence-classification test).
Untouched: training methodology, noise channels, normalization, existing checkpoints.
