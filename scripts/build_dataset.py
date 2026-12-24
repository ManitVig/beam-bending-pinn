#!/usr/bin/env python3
"""Build a cantilever HDF5 dataset. Example: --loads 100,200 --positions 0.5,1"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beam_pinn.dataset import build_dataset
from beam_pinn.fea.deck import CantileverConfig

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='data/cantilever_tipload.h5')
    p.add_argument('--loads', default='10,20,30,40,50,60,70,80,90,100')
    p.add_argument('--positions', default='1,1,1,1,1,1,1,1,1,1')
    p.add_argument('--nx', type=int, default=20); p.add_argument('--ny', type=int, default=2)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args(); loads = [float(v) for v in a.loads.split(',')]; xs = [float(v) for v in a.positions.split(',')]
    if len(loads) != len(xs): p.error('--loads and --positions must have equal lengths')
    print(build_dataset(a.output, loads, xs, config=CantileverConfig(nx=a.nx, ny=a.ny), verify=a.verify))
if __name__ == '__main__': main()
