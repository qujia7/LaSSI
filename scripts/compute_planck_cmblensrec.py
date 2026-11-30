#!/usr/bin/env python3
"""Compute Planck-like CMB lensing reconstruction noise N_L^kk using
LaSSI's CMBLensRec (Hu-Okamoto 2002 quadratic estimator, vegas MC).

Uses the planckSmicaCmb preset: beam 5', noise 60 uK-arcmin at 143 GHz.

Writes `./output/cmblensrec/cmb_beam5.0_noise60.0_*_plancksmica/cmblensrecnoise.txt`
on success. This is the same cache format the main Fisher pipeline reads.

Runs from the current directory — launch from a scratch workdir if HOME
is read-only (compute/debug nodes).
"""
import os, sys, time as _time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
# Do NOT chdir — caller sets WORKDIR so all ./output/... writes go there.

from headers import *
from cmb import CMB
from cmb_lensing_rec import CMBLensRec

nProc = int(os.environ.get('SLURM_CPUS_PER_TASK',
                           os.environ.get('OMP_NUM_THREADS', 4)))

# Planck SMICA preset (beam=5', noise=60 uK-arcmin, 143 GHz). Match the
# lMin/lMaxT/lMaxP used by driver_fisher_lsst_mnu060.py so the reconstruction
# noise is computed over the same multipole range.
planck_cmb = CMB(beam=5., noise=60., nu1=143.e9, nu2=143.e9,
                 lMin=1., lMaxT=3.e3, lMaxP=5.e3,
                 atm=False, name="plancksmica")

print(f'[compute_planck_cmblensrec] CMB: {planck_cmb}  nProc={nProc}',
      flush=True)

t0 = _time.time()
rec = CMBLensRec(planck_cmb, save=True, nProc=nProc)
dt = _time.time() - t0
print(f'[compute_planck_cmblensrec] Done in {dt/60:.2f} min', flush=True)
print(f'Output dir: {rec.directory}', flush=True)
