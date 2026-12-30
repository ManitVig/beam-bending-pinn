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
| H2 | Model is intrinsically sensitive to sensor perturbations | **Not established on available checkpoint** | §3: C/D collapse onto the diagnostic ckpt's own untrained clean baseline; Jacobian numbers indicative only; re-run on production ckpt (§8) |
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

## 3. Sensitivity (diagnostics C) — validity caveat

On the diagnostic checkpoint, clean pooled disp = 0.8733 (gate `cap_reached`, unweighted
1e-2), so every noise-model score in `noise_model_comparison.csv` (0.86–1.13) sits on its own
untrained baseline: the comparison has no discriminative power here, and the script now emits
`[diag] WARNING: clean pooled disp ... too high` plus `diagnostics_cd_discriminative: false`
in `diagnosis_summary.json`. The Jacobian report (`noise_jacobian_report.json`) on this
checkpoint gives rel_gain ≈ 873–993 and exy-column norms ~1e14 vs exx ~1e11 — directionally
alarming but reflective of a partially trained net; it must be re-measured on the production
checkpoint (§8) before any claim about intrinsic sensitivity. On the production checkpoint the
observed collapse (clean 0.0156 → 3% noise 5.79) is consistent with H1 dominating plus some
H2 amplification; the decomposition (shift vs sensitivity) is exactly what C/D on that
checkpoint resolve.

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
grad_l2 = 1.01e6 → not stationary; a 50-eval rerun ends `budget_exhausted`. Production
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

Production checkpoint (workstation; resolves H1 vs H2 decomposition):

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
