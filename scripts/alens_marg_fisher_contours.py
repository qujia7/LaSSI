#!/usr/bin/env python3
"""Alens marginalization effect on Planck-only, LSST 3x2pt, and 6x2pt
constraints.

Uses cached paper-configuration LaSSI data Fishers:
  output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gs.txt
  output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gks.txt

And the CAMB 11-param Fisher with Alens from
  $LASSI_FISHER_OUT/Fisher_Planck_CAMB_withAlens.txt

Three Planck-prior variants are compared:
  - Planck_stored  : LaSSI's stored Fisher_Planck_TT_TE_EE_lowP.txt (10x10)
  - CAMB_Afix      : CAMB 11x11, drop Alens row/col (Alens fixed = 1)
  - CAMB_Amarg     : CAMB 11x11, marginalize Alens via Schur complement

For each prior, plots are produced for:
  - Planck only
  - Planck + LSST 3x2pt
  - Planck + LSST 6x2pt
across subspaces LCDM, LCDMW0, LCDMW0Wa, LCDMMnu, LCDMCurv, full.
"""

import os, sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)

# matplotlib config + TeX cache to scratch (compute node may have read-only home)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

# ---- Build fullPar exactly as LaSSI does (fisher_lsst.py:122-131) ----
nBins = 10
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)

nuisancePar = galaxyBiasPar.copy()
nuisancePar.addParams(shearMultBiasPar)
nuisancePar.addParams(photoZPar)
fullPar = cosmoPar.copy()
fullPar.addParams(nuisancePar)
assert fullPar.nPar == 140, f'Expected 140, got {fullPar.nPar}'
print(f'fullPar has {fullPar.nPar} params '
      f'({cosmoPar.nPar} cosmo + {nuisancePar.nPar} nuisance)')

F_prior_base = fullPar.fisher.copy()  # block-diag: stored Planck + nuisance priors

# ---- CAMB 11x11 → Afix (10x10) and Amarg (10x10) ----
camb_path = os.path.join(OUT_DIR, 'Fisher_Planck_CAMB_withAlens.txt')
F_camb11 = np.genfromtxt(camb_path)
assert F_camb11.shape == (11, 11), f'Expected 11x11, got {F_camb11.shape}'

F_camb_afix = F_camb11[:10, :10]
FAA = F_camb11[10, 10]
FAi = F_camb11[10, :10]
F_camb_amarg = F_camb11[:10, :10] - np.outer(FAi, FAi) / FAA

# Persist the Alens-marginalized prior for downstream use
amarg_path = os.path.join(OUT_DIR, 'Fisher_Planck_CAMB_Alens_marg.txt')
np.savetxt(amarg_path, F_camb_amarg,
           header=('Planck Fisher with Alens marginalized via Schur complement '
                   'of 11x11 CAMB Fisher.\nParameters: '
                   + ', '.join(cosmoPar.names)))
print(f'Saved Alens-marginalized 10x10 prior to {amarg_path}')

# Sanity: print how much marginalization widens each cosmo param
sig_afix = 1.0 / np.sqrt(np.diag(F_camb_afix))
sig_amarg = 1.0 / np.sqrt(np.diag(F_camb_amarg))
print('\nAlens fixed -> marginalized (unmarg 1-sigma):')
for i, nm in enumerate(cosmoPar.names):
    print(f'  {nm:12s}: {sig_afix[i]:.3e}  ->  {sig_amarg[i]:.3e}  '
          f'(widen x{sig_amarg[i]/sig_afix[i]:.2f})')


def swap_planck_block(planck10):
    """Return a 140x140 prior with the 10x10 cosmo block replaced."""
    F = F_prior_base.copy()
    F[:10, :10] = planck10
    return F


F_prior_stored = F_prior_base.copy()          # stored LaSSI Planck
F_prior_afix = swap_planck_block(F_camb_afix)
F_prior_amarg = swap_planck_block(F_camb_amarg)

# ---- Load cached LSST data Fishers ----
gs_path = ('output/fisher/'
           'lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gs.txt')
gks_path = ('output/fisher/'
            'lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gks.txt')
F_3x2 = np.genfromtxt(gs_path)
F_6x2 = np.genfromtxt(gks_path)
assert F_3x2.shape == (140, 140) and F_6x2.shape == (140, 140)
print(f'Loaded 3x2pt ({gs_path}) and 6x2pt ({gks_path})')

# ---- Combinations ----
combos = {
    'Planck_stored':         F_prior_stored,
    'Planck_CAMB_Afix':      F_prior_afix,
    'Planck_CAMB_Amarg':     F_prior_amarg,
    'Planck_stored_3x2':     F_prior_stored + F_3x2,
    'Planck_CAMB_Afix_3x2':  F_prior_afix + F_3x2,
    'Planck_CAMB_Amarg_3x2': F_prior_amarg + F_3x2,
    'Planck_stored_6x2':     F_prior_stored + F_6x2,
    'Planck_CAMB_Afix_6x2':  F_prior_afix + F_6x2,
    'Planck_CAMB_Amarg_6x2': F_prior_amarg + F_6x2,
}

# Marginalize over nuisances -> 10x10 cosmo covariance
cosmo_invs = {k: np.linalg.inv(F)[:10, :10] for k, F in combos.items()}


SUBSPACES = [
    ('full',     list(range(10))),
    ('lcdm',     cosmoPar.ILCDM),
    ('lcdmw0',   cosmoPar.ILCDMW0),
    ('lcdmw0wa', cosmoPar.ILCDMW0Wa),
    ('lcdmmnu',  cosmoPar.ILCDMMnu),
    ('lcdmcurv', cosmoPar.ILCDMCurv),
]


def plot_suite(tag, keys, colors, labels):
    print(f'\n[{tag}] overlay:')
    for sub_tag, IPar in SUBSPACES:
        par_sub = cosmoPar.extractParams(IPar, marg=False)
        invFishers = np.array(
            [cosmo_invs[k][np.ix_(IPar, IPar)] for k in keys])
        path = os.path.join(OUT_DIR, f'alens_{tag}_{sub_tag}.pdf')
        par_sub.plotContours(par=par_sub, invFishers=invFishers,
                             colors=colors, fisherNames=labels,
                             lim=4., path=path)
        print(f'  saved {path}')


COLORS = ['r', 'b', 'g']
LABELS = ['Planck stored', 'CAMB (Alens fixed)', 'CAMB (Alens marg)']

plot_suite('planckonly',
           ['Planck_stored', 'Planck_CAMB_Afix', 'Planck_CAMB_Amarg'],
           COLORS, LABELS)
plot_suite('3x2pt',
           ['Planck_stored_3x2', 'Planck_CAMB_Afix_3x2', 'Planck_CAMB_Amarg_3x2'],
           COLORS, LABELS)
plot_suite('6x2pt',
           ['Planck_stored_6x2', 'Planck_CAMB_Afix_6x2', 'Planck_CAMB_Amarg_6x2'],
           COLORS, LABELS)

# ---- Final table: marginalized cosmo sigma in each variant ----
print('\n' + '=' * 88)
print('Marginalized 1-sigma on cosmo params (after nuisance marg, full 10D)')
print('=' * 88)
header_keys = list(combos.keys())
print(f'{"param":12s} ' + ' '.join(f'{k:>22s}' for k in header_keys))
for i, nm in enumerate(cosmoPar.names):
    row = [f'{np.sqrt(cosmo_invs[k][i, i]):22.4e}' for k in header_keys]
    print(f'{nm:12s} ' + ' '.join(row))

print('\nDone.')
