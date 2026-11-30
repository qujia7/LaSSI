#!/usr/bin/env python3
"""Triangle plot (A_L fixed=1 variant).

Same three configurations as fig_triangle_3x2_6x2.py, but the chain
prior is `Fisher_Planck_chain_chain_w0wa_mnu.txt` from the
`mnude_cmb_only` chain, which does NOT sample A_L (so it is effectively
fixed at 1 inside the Planck prior).

  (A) CMB + LSST 3x2pt (gamma gamma, gamma g, gg)
  (B) CMB + LSST 3x2pt (kappa kappa, kappa g, gg)
  (C) CMB + LSST 6x2pt (full)

mnu_fid = 0.06 eV; LCDMMnuW0Wa subspace; nuisance marginalised.
"""
import os, sys

os.environ.setdefault('MPLBACKEND', 'Agg')
OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
PLOT_DIR = os.environ.get('MNU_DE_PLOT_DIR', '/home/jiaqu/mnu_de/plots')
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(PLOT_DIR, exist_ok=True)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT); os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)
from getdist import plots as gdplots
from getdist.gaussian_mixtures import GaussianND

SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
if SUFFIX == 'mnu060':
    MNU_FID = 0.06; HIERARCHY = 'degenerate'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060'
else:
    MNU_FID = 0.1001; HIERARCHY = 'normal'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1'

nBins = 10; nL = 50

cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.,
                       mnuFid=MNU_FID, hierarchy=HIERARCHY)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)
nuisancePar = galaxyBiasPar.copy()
nuisancePar.addParams(shearMultBiasPar)
nuisancePar.addParams(photoZPar)
fullPar = cosmoPar.copy(); fullPar.addParams(nuisancePar)
F_prior_base = fullPar.fisher.copy()

# Load data caches
F_3x2_gs = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gs.txt')
F_6x2    = np.genfromtxt(f'output/fisher/{cache_name}_fisherdata_gks.txt')

derivs = np.genfromtxt(f'output/dDatadPar/dDatadPar_{cache_name}')
cov = np.load(f'output/cov/{cache_name}_cov.npy')
lMaxMask = np.load(f'output/fisher/lMaxMask_nBins{nBins}_nL{nL}_{SUFFIX}.npy')
sizes = np.load(f'output/fisher/datavec_sizes_nBins{nBins}_nL{nL}.npy')
nKK, nKG, nKS, nGG, nGS, nSS, _ = (int(x) for x in sizes)

off_kk = 0
off_kg = off_kk + nKK * nL
off_ks = off_kg + nKG * nL
off_gg = off_ks + nKS * nL
off_gs = off_gg + nGG * nL
off_ss = off_gs + nGS * nL
nData  = off_ss + nSS * nL

def mask_fisher(blocks):
    keep = np.zeros(nData, dtype=bool)
    for a, b in blocks:
        keep[a:b] = True
    keep &= (lMaxMask == 0)
    idx = np.where(keep)[0]
    return derivs[:, idx] @ np.linalg.inv(cov[np.ix_(idx, idx)]) @ derivs[:, idx].T

# kappa-based 3x2pt: kk + kg + gg
F_kkg_3x2 = mask_fisher([(off_kk, off_kg), (off_kg, off_ks), (off_gg, off_gs)])

# Planck chain prior, A_L FIXED at 1 (mnude_cmb_only chain didn't sample A_L)
F10 = np.genfromtxt(os.path.join(OUT_DIR,
                    'Fisher_Planck_chain_chain_w0wa_mnu.txt'))
assert F10.shape == (10, 10)
F_prior_10 = F10

def swap(p10):
    F = F_prior_base.copy(); F[:10, :10] = p10; return F

def cosmo_cov_subspace(F_data, IPar):
    """Marginalise nuisance, fix unused cosmo params, return cov over IPar."""
    F_full = swap(F_prior_10) + F_data
    # Marginalise over nuisance: invert 140x140, take [:10, :10], reinvert
    C_full = np.linalg.inv(F_full)
    C_cosmo10 = C_full[:10, :10]         # 10x10 cosmo cov (marg nuisance)
    # Sub-select IPar (already marginalised over other params in C)
    return C_cosmo10[np.ix_(IPar, IPar)]

# LCDMMnuW0Wa = [Omega_cdm, Omega_b, A_s_ratio, n_s, h, tau, m_nu, w_0, w_a]
IPar = list(cosmoPar.ILCDMMnuW0Wa)
nP = len(IPar)
param_names = ['Omega_cdm', 'Omega_b', 'A_s_ratio', 'n_s', 'h',
               'tau', 'mnu', 'w0', 'wa']
param_labels = [r'\Omega_{cdm}', r'\Omega_b', r'A_s/A_s^{fid}',
                r'n_s', r'h', r'\tau', r'\Sigma m_\nu',
                r'w_0', r'w_a']
fid = cosmoPar.fiducial[IPar]

print(f'fiducials: {dict(zip(param_names, fid))}')

# Three configurations
CONFIGS = [
    ('LSST 3x2pt ($\\gamma\\gamma, \\gamma g, gg$)', F_3x2_gs,   '#1f77b4'),
    ('LSST 3x2pt ($\\kappa\\kappa, \\kappa g, gg$)', F_kkg_3x2, '#ff7f0e'),
    ('LSST 6x2pt (all)',                              F_6x2,     '#2ca02c'),
]

gaussians = []
for label, F_data, color in CONFIGS:
    C_sub = cosmo_cov_subspace(F_data, IPar)
    g = GaussianND(fid, C_sub, names=param_names, labels=param_labels,
                   label=label)
    gaussians.append(g)
    sig = np.sqrt(np.diag(C_sub))
    print(f'\n{label}:')
    for n, f, s in zip(param_names, fid, sig):
        print(f'  {n:12s} = {f:9.4f} +- {s:.4e}')

# Triangle plot
gd = gdplots.get_subplot_plotter(width_inch=12)
gd.settings.axes_fontsize = 10
gd.settings.axes_labelsize = 13
gd.settings.legend_fontsize = 12
gd.settings.alpha_filled_add = 0.6
gd.settings.linewidth = 1.6
gd.settings.solid_contour_palefactor = 0.55
gd.triangle_plot(gaussians, params=param_names, filled=True,
                 contour_colors=[c for _, _, c in CONFIGS],
                 contour_ls=['-'] * len(CONFIGS),
                 legend_labels=[l for l, _, _ in CONFIGS],
                 legend_loc='upper right')

out_path = os.path.join(PLOT_DIR, f'fig_triangle_3x2_6x2_afix_{SUFFIX}.pdf')
gd.export(out_path)
print(f'\nSaved {out_path}')
