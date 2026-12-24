"""Resumable HDF5 builder for CalculiX cantilever load cases."""
import json
import hashlib
from pathlib import Path
import h5py
import numpy as np
from beam_pinn.fea.deck import CantileverConfig, write_inp
from beam_pinn.fea.runner import run_ccx
from .sensors import extract_rosettes


def build_dataset(path, loads, positions, *, config=None, sensors=None, verify=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    cfg = config or CantileverConfig()
    loads, positions = list(loads), list(positions)
    if len(loads) != len(positions): raise ValueError('loads and positions must have equal lengths')
    if not loads: raise ValueError('at least one load case is required')
    if any(not np.isfinite(v) or v <= 0 for v in loads): raise ValueError('loads must be finite and positive')
    if any(not np.isfinite(v) or not 0 < v <= cfg.L for v in positions): raise ValueError('positions must lie in (0, L]')
    sensors = np.asarray(sensors if sensors is not None else [[.1*cfg.L,.5*cfg.H], [.5*cfg.L,.5*cfg.H], [.9*cfg.L,.5*cfg.H]], float)
    if sensors.ndim != 2 or sensors.shape[1] != 2 or not len(sensors) or not np.isfinite(sensors).all(): raise ValueError('sensors must be a nonempty finite (m, 2) array')
    with h5py.File(path, 'a') as h5:
        for i, (magnitude, x) in enumerate(zip(loads, positions)):
            name = f'case_{i:03d}'; group = h5.get(name)
            case_cfg = CantileverConfig(**{**cfg.__dict__, 'P': float(magnitude), 'load_x': float(x)})
            identity = {'load_type':'point_y', 'magnitude_N':float(magnitude), 'requested_x_m':float(x), 'geometry':{'L':cfg.L,'H':cfg.H,'t':cfg.t}, 'material':{'E':cfg.E,'nu':cfg.nu}, 'mesh':{'nx':cfg.nx,'ny':cfg.ny,'element':cfg.element}, 'sensor_positions_m':sensors.tolist(), 'solver_version':__import__('subprocess').run([__import__('beam_pinn.fea.runner', fromlist=['find_ccx']).find_ccx(), '-v'],capture_output=True,text=True).stdout.strip()}
            if group is not None:
                if group.attrs.get('case_identity') != json.dumps(identity, sort_keys=True): raise ValueError(f'{name}: existing case metadata conflicts with requested case')
                if not verify:
                    continue
            work = path.parent / (path.stem + '_runs') / name
            inp = write_inp(case_cfg, work / (name + '.inp'))
            result = run_ccx(inp)
            raw_s, raw_e = result.stress, result.strain
            stress = np.column_stack((raw_s[:,0], raw_s[:,1], np.zeros(len(raw_s)), raw_s[:,3], np.sqrt(np.maximum(0, raw_s[:,0]**2-raw_s[:,0]*raw_s[:,1]+raw_s[:,1]**2+3*raw_s[:,3]**2))))
            fields = {'coords': result.coords, 'displacement': result.disp,
                      'stress': stress, 'strain': raw_e[:,[0,1,3]]}
            if group is not None:
                if any(not np.array_equal(group[k][...], v) for k, v in fields.items()):
                    raise AssertionError(f'{name}: re-solved fields differ')
                continue
            group = h5.create_group(name)
            x_snap = float(np.unique(result.coords[:,0])[np.argmin(np.abs(np.unique(result.coords[:,0])-x))])
            identity['snapped_x_m'] = x_snap
            identity['solver_version'] = __import__('subprocess').run([__import__('beam_pinn.fea.runner', fromlist=['find_ccx']).find_ccx(), '-v'],capture_output=True,text=True).stdout.strip()
            group.attrs['case_identity'] = json.dumps({k:v for k,v in identity.items() if k != 'snapped_x_m'}, sort_keys=True)
            group.attrs['metadata'] = json.dumps(identity, sort_keys=True)
            for key, value in fields.items(): group.create_dataset(key, data=value, compression='gzip')
            sg = group.create_group('sensors')
            for noise in (0, 1, 3):
                idx, values = extract_rosettes(result.coords, result.strain, sensors, noise, seed=int(hashlib.sha256(f'{i}:{noise}'.encode()).hexdigest()[:8],16))
                sg.create_dataset(f'noise_{noise}pct', data=values)
            sg.create_dataset('node_indices', data=idx)
    return path
