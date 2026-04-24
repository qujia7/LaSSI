#!/usr/bin/env python3
"""Regenerate the LaSSI LSST Fisher at mnu_fid = 0.06 eV (matches Planck
NPIPE fiducial / mnu_de chains), degenerate neutrino hierarchy.

The default LaSSI driver uses mnu_fid = 0.1001 eV (normal hierarchy). At
mnu_fid = 0.06 the derivative low point (mnu - 0.02 = 0.04) falls below
the normal-hierarchy physical minimum (~0.058 eV), so we use degenerate
masses here.

Outputs (distinct from default cache, `name='mnu060'` suffix):
  output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_gs.txt
  output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060_fisherdata_gks.txt

Run from $LASSI_ROOT (so relative ./output/ ./input/ paths resolve):
  cd /home/jiaqu/LaSSI
  srun -n 1 -u python scripts/driver_fisher_lsst_mnu060.py
"""

import os
import sys
import time as _time

os.environ.setdefault('MPLBACKEND', 'Agg')

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
# Do NOT chdir here. LaSSI writes caches under ./output and ./figures
# relative to CWD; on compute/debug nodes /home may be read-only, so
# run this from a scratch directory (see scripts/run_driver_mnu060.sh).

from headers import *
from cmb import *
from cmb_lensing_rec import *
from fisher_lsst import *

# ---- Configuration matching run_fig4.py, except mnu_fid ----
nBins = 10
nL = 50
fsky = 0.35
massiveNu = True
wCDM = True
curvature = True
PlanckPrior = True
magBias = True
nProc = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))

MNU_FID = 0.06
HIERARCHY = 'degenerate'
NAME_SUFFIX = 'mnu060'

print(f'[driver_fisher_lsst_mnu060] mnu_fid = {MNU_FID} eV '
      f'({HIERARCHY} hierarchy), nProc={nProc}, suffix={NAME_SUFFIX}',
      flush=True)

t0 = _time.time()

cosmoPar = CosmoParams(massiveNu=massiveNu, wCDM=wCDM, curvature=curvature,
                       PlanckPrior=PlanckPrior, derivStepSize=1.,
                       mnuFid=MNU_FID, hierarchy=HIERARCHY)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)

cmb = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9,
          lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name="cmbs4")
cmbLensRec = CMBLensRec(cmb, save=False, nProc=nProc)
fNk = cmbLensRec.fN_k_mv

# save=True to write fresh cached files; name=NAME_SUFFIX ensures they
# do not clobber the default (mnu_fid=0.1001) cache.
fish = FisherLsst(cosmoPar, galaxyBiasPar, shearMultBiasPar, photoZPar,
                  nBins=nBins, nL=nL, fsky=fsky, fNk=fNk,
                  magBias=magBias, name=NAME_SUFFIX, nProc=nProc, save=True)

print(f'[driver_fisher_lsst_mnu060] FisherLsst built. Elapsed: '
      f'{(_time.time()-t0)/60:.1f} min', flush=True)

# Quick sanity: report Fisher cache file status relative to CWD.
cwd = os.getcwd()
gs_path = f'output/fisher/lsst_kgs_nBins{nBins}_nL{nL}_magbias_outliers0.1_{NAME_SUFFIX}_fisherdata_gs.txt'
gks_path = f'output/fisher/lsst_kgs_nBins{nBins}_nL{nL}_magbias_outliers0.1_{NAME_SUFFIX}_fisherdata_gks.txt'
print(f'[driver_fisher_lsst_mnu060] CWD = {cwd}', flush=True)
for p in [gs_path, gks_path]:
    full = os.path.join(cwd, p)
    print(f'  {"OK  " if os.path.exists(full) else "MISS"} {full}', flush=True)

print(f'[driver_fisher_lsst_mnu060] Done. Total: '
      f'{(_time.time()-t0)/60:.1f} min', flush=True)
