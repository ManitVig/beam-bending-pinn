import importlib.util
from pathlib import Path

import pytest
import torch

AB_PATH = (Path(__file__).resolve().parents[1] / 'src' / 'beam_pinn' / 'pinn'
           / 'model_ablated.py')
_spec = importlib.util.spec_from_file_location('model_ablated', AB_PATH)
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)


def synthetic_cases():
    torch.manual_seed(123)
    cases = []
    for ci in range(2):
        col = torch.rand(64, 2) * torch.tensor([1.0, 0.1]) - torch.tensor([0.0, 0.05])
        cases.append(dict(
            name=f'case_{ci}',
            sensor_strain=torch.randn(3, 3) * 1e-4,
            collocation_coords=col,
            clamp_coords=torch.tensor([[0.0, 0.0], [0.0, 0.02]]),
            traction_coords=torch.tensor([[1.0, 0.0], [1.0, 0.02]]),
            traction_normals=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            traction_targets=torch.tensor([[0.0, -1e4], [0.0, -1e4]]),
            sensor_coords=torch.tensor([[0.2, 0.0], [0.5, 0.0], [0.8, 0.0]]),
            field_coords=torch.tensor([[0.1, 0.0], [0.7, 0.01], [1.0, -0.05],
                                       [1.0, 0.0], [1.0, 0.05]]),
            field_targets=torch.randn(5, 5) * 1e-3,
            P=100.0, t=0.01, L=1.0, H=0.1,
        ))
    return cases


def make_model(components=('exx',), scaling='minmax'):
    cases = synthetic_cases()
    torch.manual_seed(7)
    model = ab.AblatedModel(hidden_layers=2, width=8, input_components=components,
                            sensor_scaling=scaling)
    model.fit_normalization(torch.stack([c['sensor_strain'] for c in cases]),
                            torch.stack([c['field_targets'] for c in cases]))
    model.prepare(cases, seed=7)
    return model, cases


def test_input_dimensions():
    model, _ = make_model(('exx',))
    assert model.lins[0].in_features == 5
    assert model.n_feat == 3
    model, _ = make_model(('exx', 'eyy'))
    assert model.lins[0].in_features == 8
    assert model.n_feat == 6


def test_exy_is_ignored():
    model, cases = make_model(('exx',))
    block = cases[0]['sensor_strain']
    changed = block.clone()
    changed[:, 2] += 1e-3
    coords = torch.tensor([[0.2, 0.0], [0.6, 0.01]])
    assert torch.equal(model(coords, block), model(coords, changed))


def test_data_loss_ignores_exy():
    model, cases = make_model(('exx',))
    changed_cases = [dict(c) for c in cases]
    changed_cases[0]['sensor_strain'] = cases[0]['sensor_strain'].clone()
    changed_cases[0]['sensor_strain'][:, 2] += 1e-3
    first = model.calculate_losses(cases)[0]
    second = model.calculate_losses(changed_cases)[0]
    assert torch.equal(first, second)


def test_normalization_modes():
    cases = synthetic_cases()
    sensors = torch.stack([c['sensor_strain'] for c in cases])[:, :, [0]]
    minimum, _ = make_model(('exx',), 'minmax')
    assert torch.allclose(minimum.sensor_min, sensors.amin(0), rtol=1e-6)
    assert torch.allclose(minimum.sensor_max, sensors.amax(0), rtol=1e-6)
    standardized, _ = make_model(('exx',), 'std')
    assert torch.allclose(standardized.sensor_mean, sensors.mean(0), rtol=1e-6)
    assert torch.allclose(standardized.sensor_std, sensors.std(0, unbiased=False), rtol=1e-6)
    assert torch.allclose((sensors.mean(0) - standardized.sensor_mean) /
                          standardized.sensor_std, torch.zeros_like(standardized.sensor_mean))


def test_reject_shear_only():
    with pytest.raises(ValueError):
        ab.AblatedModel(input_components=('exy',))


def test_save_load_roundtrip(tmp_path):
    model, _ = make_model(('exx', 'eyy'), 'std')
    path = tmp_path / 'm.pt'
    model.save(path)
    loaded = ab.AblatedModel.load(path)
    assert loaded.config['input_components'] == list(model.input_components)
    assert loaded.sensor_scaling == model.sensor_scaling
    assert torch.equal(loaded.lambdas['data'], model.lambdas['data'])


def test_train_and_eval_smoke():
    model, cases = make_model()
    status = ab.train_paper_replica(model, cases, device='cpu', epochs=4,
                                    adam_target=1e-9, lbfgs_max_iter=3, verbose=False)
    assert status['gate'] == 'cap_reached' and 'lbfgs' in status
    evaluated = ab.evaluate_replica(model, cases)
    assert set(evaluated['pooled']) == {'disp', 'stress'}
    noise = ab.evaluate_component_noise(model, cases, cases, realizations=2)
    assert set(noise['pooled_mean']) == {'disp', 'stress'}


def test_determinism():
    first, _ = make_model()
    second, _ = make_model()
    assert torch.equal(first.lins[0].weight, second.lins[0].weight)


def test_input_dimensions_three_configs():
    for components, expected_in, expected_feat in (
        (('exx',), 5, 3), (('exx', 'eyy'), 8, 6),
        (('exx', 'eyy', 'exy'), 11, 9),
    ):
        model, _ = make_model(components)
        assert model.lins[0].in_features == expected_in, 'input width mismatch'
        assert model.n_feat == expected_feat, 'feature count mismatch'


def test_two_component_uses_eyy():
    model, cases = make_model(('exx', 'eyy'))
    block = cases[0]['sensor_strain']
    coords = torch.tensor([[0.2, 0.0], [0.6, 0.01]])
    changed_eyy = block.clone()
    changed_eyy[:, 1] += 1e-6
    changed_exy = block.clone()
    changed_exy[:, 2] += 1e-3
    assert not torch.equal(model(coords, block), model(coords, changed_eyy)), 'eyy must affect output'
    assert torch.equal(model(coords, block), model(coords, changed_exy)), 'exy must be ignored'


def test_noise_independent_per_case(monkeypatch):
    model, train_cases = make_model()
    eval_cases = synthetic_cases() + [dict(synthetic_cases()[0], name='case_2')]
    captured = []
    def recorder(_model, cases, **kwargs):
        captured.append([case['probe'].clone() for case in cases])
        return {'pooled': {'disp': 1.0, 'stress': 1.0}}
    monkeypatch.setattr(ab, 'evaluate_replica', recorder)
    result = ab.evaluate_component_noise(model, train_cases, eval_cases, realizations=2)
    assert all(not torch.equal(row[i], row[j]) for row in captured for i in range(3) for j in range(i + 1, 3)), 'case noise must differ'
    assert result['n_realizations'] == 2 and result['seed'] == 2026


def test_noise_sigma_train_only(monkeypatch):
    model, train_cases = make_model(('exx', 'eyy'))
    eval_cases = synthetic_cases()
    monkeypatch.setattr(ab, 'evaluate_replica', lambda *_a, **_k: {
        'pooled': {'disp': 1.0, 'stress': 1.0}})
    result = ab.evaluate_component_noise(model, train_cases, eval_cases, pct=3.0, realizations=1)
    pooled = torch.stack([c['sensor_strain'][:, [0, 1]] for c in train_cases])
    expected = (3.0 / 100.0) * pooled.std(0, unbiased=False)
    assert torch.allclose(torch.tensor(result['sigma']), expected), 'sigma must use train data'
    offset = [dict(c, sensor_strain=c['sensor_strain'] + 1e-2,
                   noise_0pct=c['sensor_strain'] + 1e-2) for c in eval_cases]
    shifted = ab.evaluate_component_noise(model, train_cases, offset, pct=3.0, realizations=1)
    assert shifted['sigma'] == result['sigma'], 'eval data must not change sigma'


def test_noise_reproducible_and_distinct(monkeypatch):
    model, train_cases = make_model()
    eval_cases = synthetic_cases() + [dict(synthetic_cases()[0], name='case_2')]
    def _rec(_model, cases, **_k):
        # deterministic in the captured probes: same seed -> same noise -> same value
        s = float(sum(float(c['probe'].sum()) for c in cases))
        return {'pooled': {'disp': s, 'stress': s * 0.5}}
    monkeypatch.setattr(ab, 'evaluate_replica', _rec)
    first = ab.evaluate_component_noise(model, train_cases, eval_cases, realizations=2, seed=2026)
    again = ab.evaluate_component_noise(model, train_cases, eval_cases, realizations=2, seed=2026)
    other = ab.evaluate_component_noise(model, train_cases, eval_cases, realizations=2, seed=2027)
    assert first['pooled_mean'] == again['pooled_mean'], 'same seed must reproduce results'
    assert first['pooled_mean'] != other['pooled_mean'], 'different seed must differ'
    assert first['n_realizations'] == 2 and again['n_realizations'] == 2 and other['n_realizations'] == 2


def test_provenance_roundtrip(tmp_path):
    cases = synthetic_cases()
    model = ab.AblatedModel(hidden_layers=2, width=8, dataset_name='both', train_names=['c0'],
                            val_names=['c1'], seed=5, adam_lr=1e-3)
    model.fit_normalization(torch.stack([c['sensor_strain'] for c in cases]),
                            torch.stack([c['field_targets'] for c in cases]))
    model.prepare(cases, seed=7)
    path = tmp_path / 'provenance.pt'
    model.save(path)
    loaded = ab.AblatedModel.load(path)
    assert loaded.config['dataset_name'] == 'both'
    assert loaded.config['train_names'] == ['c0'] and loaded.config['val_names'] == ['c1']
    assert loaded.config['seed'] == 5 and loaded.config['adam_lr'] == 1e-3


def test_incompatible_resume_rejected(tmp_path):
    model, _ = make_model(('exx',))
    path = tmp_path / 'resume.pt'
    model.save(path)
    with pytest.raises(ValueError, match='input_components'):
        ab.assert_checkpoint_compatible(path, input_components=('exx', 'eyy'))
    assert ab.assert_checkpoint_compatible(path, input_components=('exx',)) is True
    with pytest.raises(ValueError):
        ab.assert_checkpoint_compatible(path, seed=5)


def test_resume_bundle_provenance(tmp_path):
    """Legacy resume bundles (no config key) pass with a warning; new ones validate."""
    legacy = tmp_path / 'legacy_resume.pt'
    torch.save({'model': {}, 'it': 0}, legacy)
    assert ab.assert_checkpoint_compatible(legacy, input_components=('exx', 'eyy')) is True
    new = tmp_path / 'new_resume.pt'
    torch.save({'model': {}, 'it': 0,
                'config': {'input_components': ['exx'], 'sensor_scaling': 'minmax',
                           'num_sensors': 3, 'hidden_layers': 6, 'width': 30,
                           'dataset_name': 'both', 'train_names': ['a'], 'val_names': ['b'],
                           'seed': 2026}}, new)
    with pytest.raises(ValueError):
        ab.assert_checkpoint_compatible(new, input_components=('exx', 'eyy'))
    assert ab.assert_checkpoint_compatible(new, input_components=('exx',)) is True


def test_lbfgs_report_fields():
    model, cases = make_model()
    status = ab.train_paper_replica(model, cases, device='cpu', epochs=4,
                                    adam_target=1e-9, lbfgs_max_iter=3, verbose=False)
    assert {'gate', 'adam_converged', 'lbfgs_converged'} <= set(status)
    lbfgs = status['lbfgs']
    required = {'status', 'converged', 'relative_drop', 'loss_start', 'loss_final',
                'grad_inf', 'grad_l2', 'closure_evals', 'max_iter',
                'budget_exhausted', 'torch_tolerances', 'stop_reason',
                'loss_trace_tail'}
    assert required <= set(lbfgs)
    assert isinstance(lbfgs['stop_reason'], str) and lbfgs['stop_reason']
    assert isinstance(lbfgs['loss_trace_tail'], list)
    assert all(isinstance(v, float) for v in lbfgs['loss_trace_tail'])
    assert lbfgs['status'] in {'loss_increased', 'converged_stationary',
                               'stalled_or_line_search_failed', 'budget_exhausted',
                               'stopped_early'}
    assert isinstance(lbfgs['budget_exhausted'], bool)
