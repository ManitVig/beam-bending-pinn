"""Noise-sensitivity and L-BFGS convergence diagnostics for the paper-replica PINN.

Task: establish WHY a model that is accurate on clean sensor inputs blows up on the stored
3% noise channel, and audit the L-BFGS convergence test. Evaluation-only: loads a trained
checkpoint, never retrains, never refits normalization, never modifies the baseline model.

Outputs (written under --out, default runs/noise_diagnosis):
  noise_distribution_report.csv   diagnostic A: per val case x sensor x component,
                                  training min/max/mean/std, clean & noisy val values,
                                  normalized values, distance outside the training box
  noise_scale_analysis.csv        diagnostic B: per sensor x component, generator's global
                                  RMS, training std/range, actual noise std and ratios
  noise_sensitivity_report.csv    diagnostic C: finite-perturbation sensitivity
  noise_jacobian_report.json      diagnostic C: input-Jacobian norms / conditioning
  noise_model_comparison.csv      diagnostic D: noise models A-D, fixed seeds, realizations
  lbfgs_convergence_report.json   section 7 audit: static bug note + dynamic grad norms +
                                  short L-BFGS rerun + ledger gate status
  fig_normalized_inputs.png       clean vs noisy normalized input distributions
  fig_sensitivity.png             output change vs perturbation magnitude
  fig_noise_scale.png             per-component noise std vs training signal std
  diagnosis_summary.json          machine-readable summary used for the markdown report

Reproduce (workstation, trained checkpoint):
  set BEAM_SCRATCH=runs\\paper_replica_model
  python scripts/diagnose_noise_sensitivity.py --ckpt runs/paper_replica_model/paper_replica_both.pt

Reproduce (local diagnostic checkpoint):
  BEAM_SCRATCH=<scratch-dir> REPLICA_OVERRIDE='{...}' python scripts/run_replica_local.py
  python scripts/diagnose_noise_sensitivity.py --ckpt <scratch-dir>/paper_replica_both.pt
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
COMPS = ('exx', 'eyy', 'exy')


def load_replica_module():
    spec = importlib.util.spec_from_file_location(
        'model_paper_replica', REPO / 'src' / 'beam_pinn' / 'pinn' / 'model-paper-replica.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def notebook_config():
    nb = json.loads((REPO / 'notebooks' / 'train_paper_replica.ipynb').read_text())
    src = None
    for cell in nb['cells']:
        s = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if s.startswith('import importlib.util'):
            src = s
            break
    ns = {'__name__': 'diag_config'}
    exec(src, ns)
    return ns


def norm_scale(v, lo, hi):
    return 2.0 * (v - lo) / (hi - lo) - 1.0


def case_field_rms(case, h5_path):
    with h5py.File(h5_path, 'r') as h5:
        strain = np.asarray(h5[case['name']]['strain'], dtype=float)
    return float(np.sqrt(np.mean(strain[:, [0, 1, 2]] ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default=str(REPO / 'runs' / 'noise_diagnosis'))
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--jac-nodes', type=int, default=256)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pr = load_replica_module()
    ns = notebook_config()
    dataset = ns['DATASET']
    h5_path = ns['DATASETS'][dataset]
    seed = ns['SEED']

    model = pr.PaperReplicaModel.load(args.ckpt, map_location='cpu')
    model.eval()
    lo, hi = model.sensor_min.numpy(), model.sensor_max.numpy()

    probe = pr.load_cases(h5_path, ns['TRAIN_NAMES'][:1])
    L0, H0 = probe[0]['L'], probe[0]['H']
    # the checkpoint's lambda tensors encode the collocation count it was trained with
    n_col = (int(model.lambdas['grad'].shape[1]) if 'grad' in model.lambdas
             else ns['N_COLLOCATION'])
    collocation = pr.sample_collocation(L0, H0, n_col, seed)
    train_cases = pr.load_cases(h5_path, ns['TRAIN_NAMES'], collocation=collocation,
                                train_noise=ns['TRAIN_NOISE'])
    val_cases = pr.load_cases(h5_path, ns['VAL_NAMES'], collocation=collocation,
                              train_noise=ns['TRAIN_NOISE'])
    rms_by_case = {c['name']: case_field_rms(c, h5_path) for c in val_cases + train_cases}

    # clean baseline: without it, diagnostics C/D cannot be interpreted (an untrained
    # checkpoint scores ~1.0 under every noise model, masking real sensitivity)
    clean_res = pr.evaluate_replica(model, val_cases, noise_channel='noise_0pct',
                                    quadrature=ns['QUADRATURE'])
    clean_disp = float(clean_res['pooled']['disp'])
    clean_stress = float(clean_res['pooled']['stress'])
    discriminative = clean_disp < 0.2
    if not discriminative:
        print(f'[diag] WARNING: clean pooled disp {clean_disp:.4f} is too high; '
              'diagnostics C and D lack discriminative power on this checkpoint',
              flush=True)

    # ---------------- diagnostic A: normalized input distribution ----------------
    train_clean = np.concatenate([c['noise_0pct'] for c in train_cases], 0)  # (n_cases*3, 3)
    rows_a = []
    for c in val_cases:
        clean_v, noisy_v = c['noise_0pct'], c['noise_3pct']
        for s in range(3):
            for k in range(3):
                tcol = train_clean[s::3, k]
                vc, vn = clean_v[s, k], noisy_v[s, k]
                sn_c = norm_scale(vc, lo[s, k], hi[s, k])
                sn_n = norm_scale(vn, lo[s, k], hi[s, k])
                rows_a.append(dict(case=c['name'], sensor=s, comp=COMPS[k],
                                   train_min=tcol.min(), train_max=tcol.max(),
                                   train_mean=tcol.mean(), train_std=tcol.std(),
                                   val_clean=vc, val_noisy=vn,
                                   norm_clean=sn_c, norm_noisy=sn_n,
                                   outside_noisy=max(abs(sn_n) - 1.0, 0.0),
                                   abs_norm_noisy=float(abs(sn_n)),
                                   clean_outside=bool(abs(sn_c) > 1.0)))
    import csv
    with open(out / 'noise_distribution_report.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_a[0].keys()))
        w.writeheader()
        w.writerows(rows_a)
    frac_out = float(np.mean([r['abs_norm_noisy'] > 1.0 for r in rows_a]))
    max_abs = float(max(r['abs_norm_noisy'] for r in rows_a))
    clean_out = float(np.mean([r['clean_outside'] for r in rows_a]))

    # ---------------- diagnostic B: noise scale vs signal ----------------
    rows_b = []
    for s in range(3):
        for k in range(3):
            tcol = train_clean[s::3, k]
            noise = np.concatenate([c['noise_3pct'][:, k] for c in val_cases]) - \
                np.concatenate([c['noise_0pct'][:, k] for c in val_cases])
            rms_mean = float(np.mean([rms_by_case[c['name']] for c in train_cases]))
            rows_b.append(dict(sensor=s, comp=COMPS[k], global_rms_mean=rms_mean,
                               train_std=tcol.std(), train_range=tcol.max() - tcol.min(),
                               noise_std_actual=noise.std(),
                               noise_std_over_train_std=noise.std() / max(tcol.std(), 1e-30),
                               noise_std_over_range=noise.std() / max(tcol.max() - tcol.min(), 1e-30)))
    with open(out / 'noise_scale_analysis.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_b[0].keys()))
        w.writeheader()
        w.writerows(rows_b)

    # ---------------- diagnostic C: finite perturbation + Jacobian ----------------
    rows_c = []
    jac = {}
    fracs = (0.005, 0.01, 0.02, 0.03, 0.05)
    from torch.func import jvp
    for c in val_cases:
        fc = torch.as_tensor(c['field_coords'], dtype=torch.float64)
        v0 = torch.as_tensor(c['noise_0pct'].reshape(-1), dtype=torch.float64)
        with torch.no_grad():
            G0 = model(fc, v0.reshape(3, 3)).detach()
        n0u, n0s = G0[:, :2].norm(), G0[:, 2:].norm()
        for frac in fracs:
            sigma = frac * rms_by_case[c['name']]
            for sd in range(3):
                rng = np.random.default_rng(1000 * sd + int(frac * 1000))
                dv = torch.as_tensor(rng.normal(size=9) * sigma, dtype=torch.float64)
                with torch.no_grad():
                    Gp = model(fc, (v0 + dv).reshape(3, 3)).detach()
                rel_d = float((Gp[:, :2] - G0[:, :2]).norm() / n0u)
                rel_s = float((Gp[:, 2:] - G0[:, 2:]).norm() / n0s)
                rel_in = float(dv.norm() / v0.norm())
                rows_c.append(dict(case=c['name'], frac=frac, seed=sd, sigma=sigma,
                                   input_rel=rel_in, rel_disp_change=rel_d,
                                   rel_stress_change=rel_s,
                                   amp_disp=rel_d / rel_in, amp_stress=rel_s / rel_in))
        # Jacobian on a node subsample
        step = max(1, len(fc) // args.jac_nodes)
        fc_sub = fc[::step]

        def G(v):
            return model(fc_sub, v.reshape(3, 3)).reshape(-1)

        cols = []
        for i in range(9):
            e = torch.zeros(9, dtype=torch.float64)
            e[i] = 1.0
            _, t = jvp(G, (v0,), (e,))
            cols.append(t.detach())
        J = torch.stack(cols, dim=1)
        S = torch.linalg.svdvals(J)
        g0 = G(v0).detach()
        jac[c['name']] = dict(sigma_max=float(S[0]), sigma_min=float(S[-1]),
                              cond=float(S[0] / S[-1]),
                              rel_gain=float(S[0]) / float(g0.norm() / v0.norm()),
                              col_norms=[float(x) for x in J.norm(dim=0)])
    with open(out / 'noise_sensitivity_report.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_c[0].keys()))
        w.writeheader()
        w.writerows(rows_c)
    (out / 'noise_jacobian_report.json').write_text(json.dumps(jac, indent=1))

    # ---------------- diagnostic D: noise model comparison ----------------
    train_std = train_clean.std(0)                      # (3,) pooled over cases x sensors
    train_range = train_clean.max(0) - train_clean.min(0)
    rows_d = []

    def evaluate_noisy(noisy_by_case, tag, sd):
        probe_cases = []
        for c in val_cases:
            cc = dict(c)
            cc['probe'] = noisy_by_case[c['name']]
            probe_cases.append(cc)
        r = pr.evaluate_replica(model, probe_cases, noise_channel='probe',
                                quadrature=ns['QUADRATURE'])
        stds = np.concatenate([noisy_by_case[c['name']] - c['noise_0pct']
                               for c in val_cases], 0).std(0)
        frac_out_i = float(np.mean([
            abs(norm_scale(noisy_by_case[c['name']][s, k], lo[s, k], hi[s, k])) > 1.0
            for c in val_cases for s in range(3) for k in range(3)]))
        load_rel = float(np.mean([rel for _, _, _, rel in r['load_recovery']]))
        rows_d.append(dict(model=tag, seed=sd, disp=r['pooled']['disp'],
                           stress=r['pooled']['stress'], load_rel=load_rel,
                           noise_std_exx=stds[0], noise_std_eyy=stds[1],
                           noise_std_exy=stds[2], frac_outside=frac_out_i))

    # A: stored channel + regenerated with the generator's definition
    evaluate_noisy({c['name']: c['noise_3pct'] for c in val_cases}, 'A_stored', -1)
    for sd in range(args.seeds):
        rng = np.random.default_rng(sd)
        noisy = {c['name']: c['noise_0pct'] +
                 rng.normal(size=c['noise_0pct'].shape) * (0.03 * rms_by_case[c['name']])
                 for c in val_cases}
        evaluate_noisy(noisy, 'A_global_rms', sd)
    # B: component-wise training-std scaled
    for sd in range(args.seeds):
        rng = np.random.default_rng(100 + sd)
        noisy = {c['name']: c['noise_0pct'] + rng.normal(size=c['noise_0pct'].shape) *
                 (0.03 * train_std[None, :]) for c in val_cases}
        evaluate_noisy(noisy, 'B_train_std', sd)
    # C: component-wise range scaled
    for sd in range(args.seeds):
        rng = np.random.default_rng(200 + sd)
        noisy = {c['name']: c['noise_0pct'] + rng.normal(size=c['noise_0pct'].shape) *
                 (0.03 * train_range[None, :]) for c in val_cases}
        evaluate_noisy(noisy, 'C_train_range', sd)
    # D: multiplicative
    for sd in range(args.seeds):
        rng = np.random.default_rng(300 + sd)
        noisy = {c['name']: c['noise_0pct'] * (1 + 0.03 * rng.normal(size=c['noise_0pct'].shape))
                 for c in val_cases}
        evaluate_noisy(noisy, 'D_multiplicative', sd)
    with open(out / 'noise_model_comparison.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_d[0].keys()))
        w.writeheader()
        w.writerows(rows_d)

    # ---------------- L-BFGS convergence audit ----------------
    loss, _ = model.calculate_losses(train_cases)
    loss.backward()
    grads = [p.grad for p in model.theta_params() if p.grad is not None]
    grad_inf = max(float(g.abs().max()) for g in grads)
    grad_l2 = float(torch.sqrt(sum((g ** 2).sum() for g in grads)))
    import copy
    m2 = copy.deepcopy(model)
    cont = pr.continue_lbfgs(m2, train_cases, max_iter=50, rel_tol=1e-3, verbose=False)
    ledger = {}
    jl = Path(args.ckpt).parent / 'paper_replica_results.jsonl'
    if jl.exists():
        for line in jl.read_text().splitlines():
            row = json.loads(line)
            st = row.get('status', {})
            ledger[row.get('name', '?')] = {'gate': st.get('gate'),
                                            'adam_converged': st.get('adam_converged'),
                                            'adam_iters': st.get('adam_iters')}
    audit = dict(
        static=dict(
            historical_test='lbfgs_converged = bool(drop <= rel_tol)',
            historical_bug='a negative drop (loss increase) satisfies drop <= rel_tol and was '
                           'misclassified as convergence; a small drop also does not imply a '
                           'stationary point',
            current_test='lbfgs_convergence_status(): loss_increased / '
                         'converged_stationary (grad_inf <= tolerance_grad) / '
                         'stalled_or_line_search_failed / budget_exhausted / stopped_early; '
                         'a loss increase is never convergence',
            torch_tolerances={'tolerance_grad': pr.LBFGS_TOL_GRAD,
                              'tolerance_change': pr.LBFGS_TOL_CHANGE},
            note='closure evals are line-search calls, not optimizer iterations; both are '
                 'reported separately',
        ),
        dynamic=dict(grad_inf_at_ckpt=grad_inf, grad_l2_at_ckpt=grad_l2,
                     stationary=bool(grad_inf <= pr.LBFGS_TOL_GRAD),
                     short_rerun=cont),
        ledger=ledger,
    )
    (out / 'lbfgs_convergence_report.json').write_text(json.dumps(audit, indent=1))

    # ---------------- plots ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for k, ax in enumerate(axes):
        ax.axhspan(-1, 1, color='0.85', label='training box [-1, 1]')
        xs, cs, ns_ = [], [], []
        for ci, c in enumerate(val_cases):
            for s in range(3):
                xs.append(ci * 3 + s + 0.0)
                cs.append(norm_scale(c['noise_0pct'][s, k], lo[s, k], hi[s, k]))
                ns_.append(norm_scale(c['noise_3pct'][s, k], lo[s, k], hi[s, k]))
        ax.plot(xs, cs, 'o', color='tab:blue', label='clean val', ms=4)
        ax.plot(xs, ns_, 'x', color='tab:red', label='noisy val (3%)', ms=5)
        ax.set_title(f'{COMPS[k]} (sensor-major)')
        ax.set_xticks(range(0, len(val_cases) * 3, 3))
        ax.set_xticklabels([c['name'] for c in val_cases])
    axes[0].set_ylabel('normalized sensor value')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / 'fig_normalized_inputs.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for key, color in (('rel_disp_change', 'tab:blue'), ('rel_stress_change', 'tab:orange')):
        means, stds = [], []
        for frac in fracs:
            vals = [r[key] for r in rows_c if r['frac'] == frac]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        ax.errorbar([f for f in fracs], means, yerr=stds, marker='o', color=color,
                    label=key)
    ax.set_xscale('log')
    ax.set_xlabel('perturbation magnitude (fraction of per-case field RMS)')
    ax.set_ylabel('relative output change vs clean prediction')
    ax.legend()
    ax.set_title('output sensitivity to sensor perturbation')
    fig.tight_layout()
    fig.savefig(out / 'fig_sensitivity.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(3)
    ax.bar(x - 0.2, [r['train_std'] for r in rows_b if r['sensor'] == 0], 0.4,
           label='training signal std')
    ax.bar(x + 0.2, [r['noise_std_actual'] for r in rows_b if r['sensor'] == 0], 0.4,
           label='applied 3% noise std')
    ax.set_xticks(x, COMPS)
    ax.set_yscale('log')
    ax.set_ylabel('strain [-]')
    ax.legend()
    ax.set_title('noise std vs training signal std (sensor 0; others identical scale)')
    fig.tight_layout()
    fig.savefig(out / 'fig_noise_scale.png', dpi=150)
    plt.close(fig)

    summary = dict(
        ckpt=args.ckpt, dataset=dataset,
        clean_baseline=dict(disp=clean_disp, stress=clean_stress),
        diagnostics_cd_discriminative=bool(discriminative),
        diag_a=dict(frac_noisy_outside=frac_out, max_abs_norm_noisy=max_abs,
                    frac_clean_outside=clean_out),
        diag_b=[{k: v for k, v in r.items()} for r in rows_b],
        diag_c_amp_at_3pct={
            'amp_disp': float(np.mean([r['amp_disp'] for r in rows_c if r['frac'] == 0.03])),
            'amp_stress': float(np.mean([r['amp_stress'] for r in rows_c if r['frac'] == 0.03])),
            'rel_disp': float(np.mean([r['rel_disp_change'] for r in rows_c if r['frac'] == 0.03])),
            'rel_stress': float(np.mean([r['rel_stress_change'] for r in rows_c if r['frac'] == 0.03]))},
        diag_d=[{k: v for k, v in r.items()} for r in rows_d],
        lbfgs=dict(grad_inf_at_ckpt=grad_inf, grad_l2_at_ckpt=grad_l2,
                   stationary=bool(grad_inf <= pr.LBFGS_TOL_GRAD),
                   short_rerun_status=cont['lbfgs']['status'] if 'lbfgs' in cont else cont),
    )
    (out / 'diagnosis_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
