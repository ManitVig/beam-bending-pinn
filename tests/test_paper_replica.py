"""Unit tests for the paper-faithful replica (Go, Noh & Lim 2025, MSSP 224:112009).

Pins the methodology decisions the revision locked down:
  * SA-PINN mask applied to the residual vector before the squared norm (lambda^4 scaling),
    for all five loss terms (Eqs. 11-16).
  * Two residual-scaling configurations ('minmax' default, 'analytic' opt-in), neither
    silently blended; config survives a checkpoint round trip.
  * Load reconstruction: Simpson/trapezoid quadrature exactness on uniform grids and
    recovery of the applied load from the COMPLETE loaded edge of the stored FEA field.
  * Strain convention: stored CalculiX shear is tensorial (tau = 2 G eps), matching the
    autodiff tensor strain used in Eq. (16).
  * Seeding: identical model init and lambda init under the same seed.
  * Convergence reporting: Adam cap without meeting the target is a FAILED gate, never a
    silent freeze; L-BFGS status reported from the closure loss drop.
"""

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    'model_paper_replica', REPO / 'src' / 'beam_pinn' / 'pinn' / 'model-paper-replica.py')
pr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pr)

DENSE = REPO / 'data' / 'cantilever_tipload_dense.h5'


def synthetic_cases(n=2, n_col=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    cases = []
    for ci in range(n):
        col = torch.rand(n_col, 2, generator=g) * torch.tensor([1.0, 0.1])
        col[:, 1] -= 0.05
        cases.append(dict(
            name=f'case_{ci}',
            sensor_strain=torch.randn(3, 3, generator=g) * 1e-4,
            collocation_coords=col,
            clamp_coords=torch.tensor([[0.0, 0.0], [0.0, 0.02]]),
            traction_coords=torch.tensor([[1.0, 0.0], [1.0, 0.02]]),
            traction_normals=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            traction_targets=torch.tensor([[0.0, -1e4], [0.0, -1e4]]),
            sensor_coords=torch.tensor([[0.2, 0.0], [0.5, 0.0], [0.8, 0.0]]),
            field_coords=torch.tensor([[0.1, 0.0], [0.7, 0.01], [1.0, -0.05], [1.0, 0.0], [1.0, 0.05]]),
            field_targets=torch.randn(5, 5, generator=g) * 1e-3,
            P=100.0, t=0.01, L=1.0, H=0.1,
        ))
    return cases


def fitted_model(cases, **kw):
    seed = kw.pop('seed', 0)
    prepare_seed = kw.pop('prepare_seed', 2026)
    torch.manual_seed(seed)
    model = pr.PaperReplicaModel(**kw)
    model.fit_normalization(torch.stack([c['sensor_strain'] for c in cases]),
                            torch.stack([c['field_targets'] for c in cases]))
    model.prepare(cases, seed=prepare_seed)
    return model


def test_mask_exponent_is_four_for_all_five_terms():
    """Eqs. (11)-(16): || m(lambda) r ||^2 with m(lambda)=lambda^2 => lambda^4 scaling.

    Doubling every lambda must multiply every term by 2^4 = 16, for each of the five
    losses independently.
    """
    cases = synthetic_cases()
    model = fitted_model(cases)
    with torch.no_grad():
        for p in model.lam_params():
            p.fill_(1.0)
    _, parts1 = model.calculate_losses(cases)
    with torch.no_grad():
        for p in model.lam_params():
            p.fill_(2.0)
    _, parts2 = model.calculate_losses(cases)
    for key in ('grad', 'const', 'dbc', 'nbc', 'data'):
        ratio = float(parts2[key]) / float(parts1[key])
        assert ratio == pytest.approx(16.0, rel=1e-6), (key, ratio)


def test_quadrature_exactness_and_fallback():
    y = torch.linspace(0.0, 1.0, 9)
    cubic = y ** 3
    assert pr.edge_quadrature(y, cubic, 'simpson') == pytest.approx(0.25, abs=1e-12)
    linear = y
    assert pr.edge_quadrature(y, linear, 'trapezoid') == pytest.approx(0.5, abs=1e-12)
    y_even = torch.linspace(0.0, 1.0, 8)  # simpson falls back to trapezoid, no exception
    val = pr.edge_quadrature(y_even, y_even, 'simpson')
    assert val == pytest.approx(0.5, abs=1e-12)
    with pytest.raises(ValueError):
        pr.edge_quadrature(torch.tensor([0.0, 0.3, 1.0]), torch.zeros(3), 'simpson')


def test_load_recovery_from_complete_fea_edge():
    """Integrating the STORED FEA shear over the complete loaded edge (corners included)
    must return the applied tip load magnitude within quadrature error."""
    if not DENSE.exists():
        pytest.skip('dense dataset not present')
    with h5py.File(DENSE, 'r') as h5:
        g = h5['case_000']
        coords = np.asarray(g['coords'], dtype=np.float64)
        sxy = np.asarray(g['stress'], dtype=np.float64)[:, 3]
        meta = json.loads(g.attrs['metadata'])
    P, t, L = float(meta['magnitude_N']), float(meta['geometry']['t']), float(meta['geometry']['L'])
    tol = 1e-9 * L
    right = np.abs(coords[:, 0] - L) < tol
    assert right.sum() > 3, 'loaded edge should include corner nodes'
    force = pr.load_recovery_from_stress(torch.from_numpy(coords[right]),
                                         torch.from_numpy(sxy[right]), t)
    assert abs(abs(force) - P) / P < 0.01, (force, P)


def test_load_recovery_shear_selection_guard():
    """(n,3) stress blocks integrate only the shear column; wrong widths raise."""
    coords = torch.tensor([[1.0, -0.05], [1.0, 0.0], [1.0, 0.05]], dtype=torch.float64)
    block = torch.stack((torch.zeros(3), torch.zeros(3), torch.full((3,), -1e4)), -1)
    f_block = pr.load_recovery_from_stress(coords, block, 0.01)
    f_1d = pr.load_recovery_from_stress(coords, block[:, 2], 0.01)
    assert f_block == pytest.approx(f_1d)
    assert f_block == pytest.approx(-10.0, rel=1e-9)  # -1e4 Pa * 0.1 m * 0.01 m
    with pytest.raises(ValueError):
        pr.load_recovery_from_stress(coords, torch.zeros(3, 2), 0.01)


def test_strain_convention_tensorial():
    """Stored CalculiX shear strain is tensorial: median(strain3/stress3) * G == 1/2."""
    if not DENSE.exists():
        pytest.skip('dense dataset not present')
    with h5py.File(DENSE, 'r') as h5:
        g = h5['case_000']
        stress = np.asarray(g['stress'], dtype=np.float64)
        strain = np.asarray(g['strain'], dtype=np.float64)
        meta = json.loads(g.attrs['metadata'])
    E, nu = float(meta['material']['E']), float(meta['material']['nu'])
    G = E / (2 * (1 + nu))
    sxy = stress[:, 3]
    mask = np.abs(sxy) > 0.05 * np.abs(sxy).max()
    ratio = float(np.median(strain[mask, 2] / sxy[mask]))
    assert ratio * G == pytest.approx(0.5, rel=0.05)


def test_scaling_modes_distinct_and_persisted():
    cases = synthetic_cases()
    m_minmax = fitted_model(cases, residual_scaling='minmax')
    m_analytic = fitted_model(cases, residual_scaling='analytic')
    s1 = pr._residual_scales(m_minmax)
    s2 = pr._residual_scales(m_analytic)
    assert s1 != s2
    assert all(v > 0 for v in s1 + s2)
    with pytest.raises(ValueError):
        pr.PaperReplicaModel(residual_scaling='nonsense')
    path = Path('/tmp/replica_scaling_roundtrip.pt')
    m_minmax.save(path)
    back = pr.PaperReplicaModel.load(path)
    assert back.residual_scaling == 'minmax'
    assert back.config['residual_scaling'] == 'minmax'


def test_seeding_determinism():
    cases = synthetic_cases()
    torch.manual_seed(7); np.random.seed(7)
    a = fitted_model(cases, seed=7, prepare_seed=11)
    torch.manual_seed(7); np.random.seed(7)
    b = fitted_model(cases, seed=7, prepare_seed=11)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    for k in a.lambdas:
        assert torch.equal(a.lambdas[k], b.lambdas[k])


def test_convergence_gate_reporting():
    cases = synthetic_cases(n=1, n_col=16)
    model = fitted_model(cases)
    status = pr.train_paper_replica(model, cases, device='cpu', epochs=3, adam_target=1e-30,
                                    lbfgs_max_iter=2, log_every=0, verbose=False)
    assert status['gate'] == 'cap_reached'
    assert status['adam_converged'] is False
    assert status['adam_iters'] == 3
    assert status['lbfgs_evals'] > 0
    assert 'lbfgs_converged' in status and 'lbfgs_rel_drop' in status
    model2 = fitted_model(cases)
    status2 = pr.train_paper_replica(model2, cases, device='cpu', epochs=50, adam_target=1e30,
                                     lbfgs_max_iter=2, log_every=0, verbose=False)
    assert status2['gate'] == 'ok'
    assert status2['adam_converged'] is True
    assert status2['adam_iters'] == 1
    assert all(not p.requires_grad for p in model2.lam_params())


def test_lbfgs_nonfinite_guard_aborts_and_reports():
    """A non-finite objective must abort L-BFGS with an explicit stop reason instead of
    stepping on NaN until the budget and corrupting the run."""
    cases = synthetic_cases(n=1, n_col=16)
    model = fitted_model(cases)
    original = model.calculate_losses
    calls = {'n': 0}

    def nan_after_some_calls(cases_arg):
        calls['n'] += 1
        if calls['n'] <= 4:  # Adam phase and first L-BFGS evals stay finite
            return original(cases_arg)
        nan = torch.tensor(float('nan'))
        return nan, {'total': nan}

    model.calculate_losses = nan_after_some_calls
    status = pr.train_paper_replica(model, cases, device='cpu', epochs=3, adam_target=1e30,
                                    lbfgs_max_iter=50, log_every=0, verbose=False)
    assert status['lbfgs_nonfinite'] is True
    assert status['lbfgs']['stop_reason'] == 'loss_nonfinite'
    assert status['lbfgs']['status'] == 'loss_nonfinite'
    assert status['lbfgs_converged'] is False
    assert status['lbfgs_evals'] < 50  # aborted before the iteration budget


def test_lbfgs_line_search_modes_recorded_and_finite():
    """The L-BFGS stage records its line-search mode; strong_wolfe (the default) keeps the
    refinement finite, and the legacy no-line-search mode still runs."""
    cases = synthetic_cases(n=1, n_col=16)
    for mode in ('strong_wolfe', None):
        model = fitted_model(cases)
        status = pr.train_paper_replica(model, cases, device='cpu', epochs=3,
                                        adam_target=1e30, lbfgs_max_iter=5, log_every=0,
                                        verbose=False, lbfgs_line_search=mode)
        assert status['lbfgs']['line_search'] == mode
        assert not status['lbfgs_nonfinite']
        if mode == 'strong_wolfe':
            assert all(v == v for v in status['lbfgs']['loss_trace_tail'])


def test_resume_bundle_records_config(tmp_path):
    """Periodic Adam-phase resume bundles embed the model config for provenance checks."""
    cases = synthetic_cases(n=1, n_col=16)
    model = fitted_model(cases)
    resume = tmp_path / 'resume.pt'
    pr.train_paper_replica(model, cases, device='cpu', epochs=2, adam_target=1e-30,
                           lbfgs_max_iter=1, log_every=0, verbose=False,
                           checkpoint_every=1, resume_path=str(resume))
    ck = torch.load(resume, map_location='cpu', weights_only=False)
    assert isinstance(ck.get('config'), dict) and ck['config']


def test_checkpoint_resume_equivalence(tmp_path):
    """A resumed run must land on the same parameters as an uninterrupted one."""
    cases = synthetic_cases(n=1, n_col=16)
    ck = tmp_path / 'resume.pt'
    m1 = fitted_model(cases)
    s1 = pr.train_paper_replica(m1, cases, device='cpu', epochs=10, adam_target=1e-30,
                                lbfgs_max_iter=2, log_every=0, verbose=False,
                                checkpoint_every=4, resume_path=str(ck))
    assert ck.exists()
    m2 = fitted_model(cases)
    s2 = pr.train_paper_replica(m2, cases, device='cpu', epochs=10, adam_target=1e-30,
                                lbfgs_max_iter=2, log_every=0, verbose=False,
                                checkpoint_every=4, resume_path=str(ck))
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1.detach(), p2.detach())
    assert s1['adam_iters'] == s2['adam_iters'] == 10
    with pytest.raises(ValueError):
        pr.train_paper_replica(m2, cases, device='cpu', epochs=2, checkpoint_every=4,
                               resume_path=None, log_every=0, verbose=False)


SEED_FIXTURE = 2026


def test_lbfgs_convergence_status_classification():
    """A worsening loss must never classify as convergence (historical drop<=tol bug)."""
    s = pr.lbfgs_convergence_status(10.0, 12.0, 10.0, 1e-9, 1e-9, 50, 100)
    assert s['status'] == 'loss_increased' and not s['converged']
    s = pr.lbfgs_convergence_status(10.0, 9.9999999, 9.9999999, 1e-8, 1e-8, 50, 100)
    assert s['status'] == 'converged_stationary' and s['converged']
    s = pr.lbfgs_convergence_status(10.0, 5.0, 5.0, 1.0, 1.0, 100, 100)
    assert s['status'] == 'budget_exhausted' and not s['converged']
    assert s['budget_exhausted']
    s = pr.lbfgs_convergence_status(10.0, 9.99999, 9.99999, 1.0, 1.0, 30, 100)
    assert s['status'] == 'stalled_or_line_search_failed' and not s['converged']


def test_collocation_and_load_cases_determinism():
    """sample_collocation is deterministic; load_cases yields the case keys eval needs."""
    if not DENSE.exists():
        pytest.skip('dense dataset not present')
    c1 = pr.sample_collocation(1.0, 0.1, 64, seed=SEED_FIXTURE)
    c2 = pr.sample_collocation(1.0, 0.1, 64, seed=SEED_FIXTURE)
    assert np.array_equal(c1, c2)
    cases = pr.load_cases(DENSE, ['case_000', 'case_001'], collocation=c1,
                          train_noise='noise_0pct')
    assert len(cases) == 2
    for c in cases:
        assert np.array_equal(c['collocation_coords'], c1)
        for key in ('sensor_strain', 'sensor_coords', 'field_coords', 'field_targets',
                    'clamp_coords', 'traction_coords', 'traction_normals',
                    'traction_targets', 'noise_3pct', 'P', 't', 'L'):
            assert key in c
    noisy = pr.load_cases(DENSE, ['case_000'], collocation=c1, train_noise='noise_3pct')
    assert np.allclose(noisy[0]['sensor_strain'], noisy[0]['noise_3pct'])


def test_continue_lbfgs_runs_and_reports():
    cases = synthetic_cases(n=1, n_col=16)
    model = fitted_model(cases)
    st = pr.continue_lbfgs(model, cases, max_iter=3, rel_tol=1e-3, verbose=False)
    assert st['lbfgs_evals'] > 0
    assert isinstance(st['lbfgs_converged'], bool)
    assert st['lbfgs_loss_start'] > 0
    assert all(not p.requires_grad for p in model.lam_params())


def test_evaluate_replica_shapes_and_clean_channel():
    cases = synthetic_cases()
    model = fitted_model(cases)
    res = pr.evaluate_replica(model, cases, noise_channel='noise_0pct')
    assert set(res['pooled']) == {'disp', 'stress'}
    assert len(res['per_case']) == len(cases)
    assert len(res['load_recovery']) == len(cases)
    for name, fp, ft, rel in res['load_recovery']:
        assert ft == -100.0  # signed: applied tip load acts in -y
        assert rel >= 0.0