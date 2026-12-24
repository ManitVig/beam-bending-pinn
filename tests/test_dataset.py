import numpy as np
from beam_pinn.dataset.sensors import extract_rosettes

def test_rosettes_nearest_and_deterministic_noise():
    c = np.array([[0.,0.],[1.,0.]])
    e = np.array([[1.,2.,0.,3.,0.,0.],[4.,5.,0.,6.,0.,0.]])
    idx, z = extract_rosettes(c,e,[[.8,0]],0)
    assert idx.tolist() == [1]
    np.testing.assert_array_equal(z, [[4,5,6]])
    np.testing.assert_array_equal(extract_rosettes(c,e,[[.8,0]],3)[1], extract_rosettes(c,e,[[.8,0]],3)[1])

import json
import pytest
from beam_pinn.dataset.builder import build_dataset
from beam_pinn.fea.deck import CantileverConfig, tip_load_weights


def test_noise_is_deterministic_additive_and_validates():
    c=np.array([[0.,0.],[1.,0.]])
    e=np.array([[1.,2.,0.,3.,0.,0.],[2.,3.,0.,4.,0.,0.]])
    a=extract_rosettes(c,e,[[.2,0]],3,seed=8)[1]
    np.testing.assert_array_equal(a,extract_rosettes(c,e,[[.2,0]],3,seed=8)[1])
    assert not np.array_equal(a,extract_rosettes(c,e,[[.2,0]],3,seed=9)[1])
    with pytest.raises(ValueError): extract_rosettes(c,e,[[0,0]],-1)
    with pytest.raises(ValueError): extract_rosettes(c,e,[[0,0,0]])


def test_load_weights_total_and_position_deck(tmp_path):
    cfg=CantileverConfig(nx=4,ny=2,P=123,load_x=.5)
    coords=np.array([[0.,-.05],[0.,-.025],[0.,0.],[0.,.025],[0.,.05]])
    w=tip_load_weights(cfg,np.array([1,2,3,4,5]),coords)
    assert w.sum()==pytest.approx(1)
    from beam_pinn.fea.deck import write_inp
    deck=write_inp(cfg,tmp_path/'load.inp').read_text()
    assert '0.5' in deck and '41' in deck


def test_builder_resume_metadata_schema_and_verify(tmp_path, monkeypatch):
    from beam_pinn.fea import runner
    class R:
      coords=np.array([[0.,-.05],[.5,0.],[1.,.05]])
      disp=np.zeros((3,2)); stress=np.tile([1.,2.,0.,3.,0.,0.],(3,1)); strain=stress.copy()
    monkeypatch.setattr('beam_pinn.dataset.builder.write_inp',lambda cfg,path: path)
    monkeypatch.setattr('beam_pinn.dataset.builder.run_ccx',lambda inp:R())
    import sys
    monkeypatch.setattr(runner,'find_ccx',lambda:sys.executable)
    p=tmp_path/'d.h5'; cfg=CantileverConfig(nx=2,ny=1)
    build_dataset(p,[10],[.5],config=cfg)
    import h5py
    with h5py.File(p) as h:
      g=h['case_000']; assert g['stress'].shape==(3,5); assert g['strain'].shape==(3,3)
      m=json.loads(g.attrs['metadata']); assert m['snapped_x_m']==.5 and 'solver_version' in m
    build_dataset(p,[10],[.5],config=cfg)
    with pytest.raises(ValueError): build_dataset(p,[11],[.5],config=cfg)
    build_dataset(p,[10],[.5],config=cfg,verify=True)
    with pytest.raises(ValueError): build_dataset(p,[1,2],[.5],config=cfg)


def test_builder_resume_conflicts_on_geometry_and_material(tmp_path, monkeypatch):
    from beam_pinn.fea import runner
    class R:
      coords=np.array([[0.,-.05],[.5,0.],[1.,.05]])
      disp=np.zeros((3,2)); stress=np.tile([1.,2.,0.,3.,0.,0.],(3,1)); strain=stress.copy()
    monkeypatch.setattr('beam_pinn.dataset.builder.write_inp',lambda cfg,path: path)
    monkeypatch.setattr('beam_pinn.dataset.builder.run_ccx',lambda inp:R())
    import sys
    monkeypatch.setattr(runner,'find_ccx',lambda:sys.executable)
    p=tmp_path/'identity.h5'; cfg=CantileverConfig(nx=2,ny=1)
    build_dataset(p,[10],[.5],config=cfg)
    for changed in (CantileverConfig(nx=2,ny=1,E=71e9), CantileverConfig(nx=2,ny=1,H=.12)):
      with pytest.raises(ValueError, match='metadata conflicts'):
        build_dataset(p,[10],[.5],config=changed)

def test_default_sensors_are_on_top_fibre(tmp_path, monkeypatch):
    from beam_pinn.fea import runner
    class R:
      coords=np.array([[0.,-.05],[.5,0.],[1.,.05]])
      disp=np.zeros((3,2)); stress=np.tile([1.,2.,0.,3.,0.,0.],(3,1)); strain=stress.copy()
    monkeypatch.setattr('beam_pinn.dataset.builder.write_inp',lambda cfg,path: path)
    monkeypatch.setattr('beam_pinn.dataset.builder.run_ccx',lambda inp:R())
    import sys
    monkeypatch.setattr(runner,'find_ccx',lambda:sys.executable)
    p=tmp_path/'sensors.h5'; cfg=CantileverConfig(nx=2,ny=1,H=.12)
    build_dataset(p,[10],[.5],config=cfg)
    import h5py
    with h5py.File(p) as h:
      positions=np.array(json.loads(h['case_000'].attrs['metadata'])['sensor_positions_m'])
    np.testing.assert_array_equal(positions[:,1],np.full(3,cfg.H/2))


def test_builder_verify_rejects_changed_sensors_before_resolve(tmp_path, monkeypatch):
    from beam_pinn.fea import runner
    class R:
      coords=np.array([[0.,-.05],[.5,0.],[1.,.05]])
      disp=np.zeros((3,2)); stress=np.tile([1.,2.,0.,3.,0.,0.],(3,1)); strain=stress.copy()
    calls=[]
    monkeypatch.setattr('beam_pinn.dataset.builder.write_inp',lambda cfg,path: path)
    monkeypatch.setattr('beam_pinn.dataset.builder.run_ccx',lambda inp:(calls.append(inp),R())[1])
    import sys
    monkeypatch.setattr(runner,'find_ccx',lambda:sys.executable)
    p=tmp_path/'sensor-verify.h5'; cfg=CantileverConfig(nx=2,ny=1)
    build_dataset(p,[10],[.5],config=cfg)
    assert len(calls)==1
    with pytest.raises(ValueError, match='metadata conflicts'):
      build_dataset(p,[10],[.5],config=cfg,sensors=[[.1,.01],[.5,.01],[.9,.01]],verify=True)
    assert len(calls)==1
