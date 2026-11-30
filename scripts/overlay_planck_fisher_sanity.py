#!/usr/bin/env python3
"""Sanity-check overlay: LaSSI stored Planck Fisher vs our CAMB Fisher
(10x10). Uses LaSSI's Parameters.plotContours to draw ellipses for both
on the same axes.

Inputs:
  $LASSI_FISHER_OUT/Fisher_Planck_CAMB.txt            (10x10, from
    scripts/compute_planck_fisher_camb.py)
  input/parameters/Fisher_Planck_TT_TE_EE_lowP.txt    (10x10, LaSSI stored)

Outputs (written to $LASSI_FISHER_OUT, default /scratch/jiaqu/lassi_fisher):
  planck_prior_overlay_full.pdf        — all 10 cosmo params
  planck_prior_overlay_lcdm.pdf        — LCDM subspace
  planck_prior_overlay_lcdmw0wa.pdf    — LCDM+w0+wa
  planck_prior_overlay_lcdmmnu.pdf     — LCDM+m_nu
"""

import os, sys

os.environ.setdefault('MPLBACKEND', 'Agg')  # no display on compute node

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)

# Redirect matplotlib config + TeX cache away from home (compute node may
# have home mounted read-only). MUST be set before importing matplotlib.
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import CosmoParams

# ---- Load both Fishers -----------------------------------------------------
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.)
F_lassi = cosmoPar.fisher
assert F_lassi.shape == (10, 10), f'Expected 10x10, got {F_lassi.shape}'

camb_path = os.path.join(OUT_DIR, 'Fisher_Planck_CAMB.txt')
F_camb = np.genfromtxt(camb_path)
assert F_camb.shape == (10, 10), f'Expected 10x10, got {F_camb.shape}'

invLassi = np.linalg.inv(F_lassi)
invCamb = np.linalg.inv(F_camb)

colors = ['r', 'b']
names = ['LaSSI stored Planck', 'CAMB (6-channel, paper recipe)']


def plot_subspace(IPar, label):
    """Marginalize onto subspace given by IPar and overlay both Fishers."""
    par_sub = cosmoPar.extractParams(IPar, marg=False)
    # marginalize the inverse Fisher by slicing rows/cols (= marg over rest)
    inv_sub_lassi = invLassi[np.ix_(IPar, IPar)]
    inv_sub_camb = invCamb[np.ix_(IPar, IPar)]
    invFishers = np.array([inv_sub_lassi, inv_sub_camb])

    out_path = os.path.join(OUT_DIR, f'planck_prior_overlay_{label}.pdf')
    par_sub.plotContours(par=par_sub, invFishers=invFishers,
                         colors=colors, fisherNames=names,
                         lim=4., path=out_path)
    print(f'  saved {out_path}')


# ---- Plot several subspaces ------------------------------------------------
print('Generating overlay plots:')
plot_subspace(list(range(10)),       'full')
plot_subspace(cosmoPar.ILCDM,        'lcdm')
plot_subspace(cosmoPar.ILCDMW0Wa,    'lcdmw0wa')
plot_subspace(cosmoPar.ILCDMMnu,     'lcdmmnu')
plot_subspace(cosmoPar.ILCDMCurv,    'lcdmcurv')

print('Done.')
