#!/usr/bin/env python3
"""Compute LaSSI's lMaxMask for the default LSST DESC SRD V1 10-bin setup
and save it to disk, so downstream scripts that slice the cached data
vector (e.g. (kk, kg, gg)-only Fisher extraction) can apply it without
re-running the full FisherLsst pipeline.

lMaxMask is deterministic: it depends only on the fiducial cosmology's
comoving distance to each bin's z_mean and kMaxG = 0.3 h/Mpc. So this
needs to run exactly once per (nBins, nL) configuration.

Output:
    output/fisher/lMaxMask_nBins{nBins}_nL{nL}_mnu{label}.npy
Stored as uint8. Convention (same as LaSSI):
    0 = keep, nonzero = mask out.

Select fiducial via $LSST_FISHER_SUFFIX (default 'mnu060').

Strategy: instantiate FisherLsst with save=False and monkey-patch out
the expensive generatePowerSpectra / generateCov / generateAllFisher
methods so only the tomo bin + lMaxMask setup runs. That setup (Universe
+ 10 clustering + 10 shear bins) takes ~1 minute, much faster than the
full Fisher pipeline.
"""
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import numpy as np
from headers import *
import fisher_lsst as _fl
from cmb import CMB
from cmb_lensing_rec import CMBLensRec

SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
if SUFFIX == 'mnu060':
    MNU_FID = 0.06
    HIERARCHY = 'degenerate'
    label = 'mnu060'
else:
    MNU_FID = 0.1001
    HIERARCHY = 'normal'
    label = 'default'

nBins = 10
nL = 50
fsky = 0.35
nProc = int(os.environ.get('OMP_NUM_THREADS', 4))

# ---- Monkey-patch expensive methods on FisherLsst ----
_orig_gps = _fl.FisherLsst.generatePowerSpectra
_orig_gdv = _fl.FisherLsst.generateDataVector
_orig_gcv = _fl.FisherLsst.generateCov
_orig_gaf = _fl.FisherLsst.generateAllFisher
_orig_sdv = _fl.FisherLsst.saveDerivativeDataVector

def _skip_powerspectra(self, u, w_k, w_g, w_s, name=None, save=True):
    n = self.nL
    return (np.ones(n),) * 6 + (np.ones(n),) * 3

def _skip_datavector(self, *args, **kwargs):
    return np.ones(self.nData), np.ones(self.nData)

def _skip_cov(self, *args, **kwargs):
    return np.eye(self.nData)

def _skip_genallf(self, save=False):
    self.fisherDataGks = np.zeros((self.fullPar.nPar, self.fullPar.nPar))
    self.fisherDataGs = np.zeros((self.fullPar.nPar, self.fullPar.nPar))
    self.fisherDataGsnonull = np.zeros((self.fullPar.nPar, self.fullPar.nPar))

def _skip_savederiv(self):
    return None

_fl.FisherLsst.generatePowerSpectra = _skip_powerspectra
_fl.FisherLsst.generateDataVector = _skip_datavector
_fl.FisherLsst.generateCov = _skip_cov
_fl.FisherLsst.generateAllFisher = _skip_genallf
_fl.FisherLsst.saveDerivativeDataVector = _skip_savederiv

# ---- Build minimal FisherLsst to get lMaxMask ----
from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.,
                       mnuFid=MNU_FID, hierarchy=HIERARCHY)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)

cmb = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9,
          lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name="cmbs4")
cmbLensRec = CMBLensRec(cmb, save=False, nProc=1)

print(f'[build_lMaxMask] Instantiating FisherLsst (tomo bins only, '
      f'mnu_fid={MNU_FID}, hierarchy={HIERARCHY})...', flush=True)

fish = _fl.FisherLsst(cosmoPar, galaxyBiasPar, shearMultBiasPar, photoZPar,
                      nBins=nBins, nL=nL, fsky=fsky, fNk=cmbLensRec.fN_k_mv,
                      magBias=True, nProc=nProc, save=False, name=label)

mask = fish.lMaxMask.astype(np.uint8)
print(f'[build_lMaxMask] nData={fish.nData}, kept={int((mask==0).sum())} of '
      f'{len(mask)} ({100*(mask==0).mean():.1f}%)')
print(f'  block offsets:')
print(f'    kk: [0, {fish.nKK*fish.nL})')
print(f'    kg: [{fish.nKK*fish.nL}, {(fish.nKK+fish.nKG)*fish.nL})')
print(f'    ks: [{(fish.nKK+fish.nKG)*fish.nL}, '
      f'{(fish.nKK+fish.nKG+fish.nKS)*fish.nL})')
print(f'    gg: [{(fish.nKK+fish.nKG+fish.nKS)*fish.nL}, '
      f'{(fish.nKK+fish.nKG+fish.nKS+fish.nGG)*fish.nL})')
print(f'    gs: [{(fish.nKK+fish.nKG+fish.nKS+fish.nGG)*fish.nL}, '
      f'{(fish.nKK+fish.nKG+fish.nKS+fish.nGG+fish.nGS)*fish.nL})')
print(f'    ss: [{(fish.nKK+fish.nKG+fish.nKS+fish.nGG+fish.nGS)*fish.nL}, {fish.nData})')

out_path = f'output/fisher/lMaxMask_nBins{nBins}_nL{nL}_{label}.npy'
np.save(out_path, mask)
print(f'[build_lMaxMask] Saved {out_path}')

# Also save the block sizes so downstream scripts don't have to re-derive.
sizes = np.array([fish.nKK, fish.nKG, fish.nKS, fish.nGG, fish.nGS, fish.nSS,
                  fish.nL])
sizes_path = f'output/fisher/datavec_sizes_nBins{nBins}_nL{nL}.npy'
np.save(sizes_path, sizes)
print(f'[build_lMaxMask] Saved {sizes_path}')
