import torch

from beam_pinn.pinn import Model


def test_shapes_normalization_checkpoint(tmp_path):
    torch.manual_seed(7)
    m = Model(hidden_layers=1, width=8)
    coords = torch.tensor([[0.1, -0.02], [0.4, 0.01], [0.9, 0.03]])
    sensors = torch.tensor([
        [[-0.02, 0.01, 0.0], [0.01, -0.01, 0.02], [0.0, 0.0, -0.01]],
        [[0.03, -0.02, 0.01], [-0.04, 0.02, 0.0], [0.02, 0.01, 0.03]],
    ])
    fields = torch.tensor([
        [[-0.1, 0.0, 1., 2., 3.], [0.2, -0.2, 4., 5., 6.]],
        [[0.3, 0.1, -1., 7., 8.], [-0.4, 0.4, 9., -2., 10.]],
    ])
    m.fit_normalization(sensors, fields)
    assert torch.equal(m.sensor_min, sensors.amin(0))
    assert torch.equal(m.sensor_max, sensors.amax(0))
    assert torch.equal(m.field_min, fields.reshape(-1, 5).amin(0))
    assert torch.equal(m.field_max, fields.reshape(-1, 5).amax(0))
    above = m._scale(m.sensor_max + 1, m.sensor_min, m.sensor_max)
    assert torch.all(above > 1)
    expected = m(coords, sensors[0])
    path = tmp_path / 'nested' / 'checkpoint' / 'model.pt'
    m.save(path)
    loaded = Model.load(path)
    assert torch.allclose(expected, loaded(coords, sensors[0]))
    for name in ('sensor_min', 'sensor_max', 'field_min', 'field_max'):
        assert torch.equal(getattr(m, name), getattr(loaded, name))


def test_positional_encoding_checkpoint_and_default_width(tmp_path):
    m = Model(hidden_layers=1, width=8, positional_encoding=True)
    coords = torch.rand(4, 2)
    sensors = torch.rand(3, 3)
    prediction = m(coords, sensors)
    assert prediction.shape == (4, 5)
    path = tmp_path / 'encoded.pt'
    m.save(path)
    loaded = Model.load(path)
    assert loaded.config['positional_encoding'] is True
    assert torch.allclose(prediction, loaded(coords, sensors))
    baseline = Model()
    assert baseline.net[0].in_features == 2 + baseline.num_sensors * 3


def test_losses_train_and_tensor_shear():
    m = Model(hidden_layers=1, width=8)
    grad = torch.tensor([[0.0, 0.2], [0.0, 0.2]])
    ex, ey, exy = m.strain_from_gradients(grad, torch.zeros_like(grad))
    assert torch.equal(exy, torch.tensor([0.1, 0.1]))
    G = m.E / (2 * (1 + m.nu))
    assert torch.allclose(2 * G * exy, torch.tensor([G * 0.2, G * 0.2]))

    s = torch.zeros(3, 3)
    c = torch.rand(4, 2) * torch.tensor([1., .1])
    sc = torch.rand(3, 2) * torch.tensor([1., .1])
    case = dict(collocation_coords=c, sensor_coords=sc, sensor_strain=s,
                clamp_coords=c[:2], traction_coords=c[:2],
                traction_normals=torch.ones(2, 2), traction_targets=torch.zeros(2, 2),
                field_coords=c, field_targets=torch.zeros(len(c), 5))
    loss, parts = m.calculate_losses([case])
    assert set(parts) == {'total', 'equilibrium', 'constitutive', 'dirichlet', 'neumann', 'sensor', 'field'}
    assert all(torch.isfinite(value) for value in parts.values())
    assert torch.isfinite(loss)
    m.calculate_losses([case], loss_weights={'field': 2.})
    try:
        m.calculate_losses([case], loss_weights={'data': 1.})
    except ValueError:
        pass
    else:
        raise AssertionError('unknown loss weight key should raise ValueError')
    before = next(m.parameters()).detach().clone()
    m.train_step([case], torch.optim.Adam(m.parameters(), lr=1e-4))
    assert not torch.equal(before, next(m.parameters()).detach())


def test_trainable_weights():
    m = Model(hidden_layers=1, width=8, trainable_weights=True)
    c = torch.rand(4, 2) * torch.tensor([1., .1])
    sc = torch.rand(3, 2) * torch.tensor([1., .1])
    s = torch.zeros(3, 3)
    case = dict(collocation_coords=c, sensor_coords=sc, sensor_strain=s,
                clamp_coords=c[:2], traction_coords=c[:2],
                traction_normals=torch.ones(2, 2), traction_targets=torch.zeros(2, 2),
                field_coords=c, field_targets=torch.zeros(len(c), 5))
    _, parts = m.calculate_losses([case])
    assert set(parts) == {'total', 'equilibrium', 'constitutive', 'dirichlet', 'neumann', 'sensor', 'field'}
    assert all(torch.isfinite(value) for value in parts.values())
    w = m.weight_report()
    assert all(value > 0 for value in w.values())
    assert abs(sum(w.values()) - 6.0) < 1e-6
    try:
        m.calculate_losses([case], loss_weights={'field': 2.})
    except ValueError:
        pass
    else:
        raise AssertionError('loss weight override should raise ValueError')
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    before = m.log_weights.detach().clone()
    m.train_step([case], opt)
    assert not torch.equal(before, m.log_weights.detach())


def test_field_case_equalization():
    m = Model(hidden_layers=1, width=8)
    orig = m.forward
    state = {'factor': 1.0}
    m.forward = lambda coords, s: state['factor'] * orig(coords, s)
    c = torch.rand(6, 2) * torch.tensor([1., .1])
    sc = torch.rand(3, 2) * torch.tensor([1., .1])
    s = torch.zeros(3, 3)
    targets = torch.randn(6, 5)
    caseA = dict(collocation_coords=c, sensor_coords=sc, sensor_strain=s,
                 clamp_coords=c[:2], traction_coords=c[:2],
                 traction_normals=torch.ones(2, 2), traction_targets=torch.zeros(2, 2),
                 field_coords=c, field_targets=targets)
    fa = m.calculate_losses([caseA])[1]['field']
    state['factor'] = 0.1
    caseB = dict(caseA, field_targets=0.1 * targets)
    fb = m.calculate_losses([caseB])[1]['field']
    assert torch.isclose(fb, fa, rtol=1e-6, atol=1e-12)
    m.forward = orig
