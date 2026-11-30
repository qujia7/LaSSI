#!/usr/bin/env python3
"""Reproduce paper Fig. 7 using chain-derived Planck Fisher priors as a
drop-in for the CAMB-computed 11x11.

Compares three priors:
  CAMB_afix        - LaSSI's CAMB-based Fisher, A_L fixed (top-10x10 of 11x11)
  chain_afix       - from mnude_cmb_only (no A_L sampled)
  chain_Alens_marg - from cmb_mnude_Alens (A_L marginalised)

against two data Fishers (LSST 3x2pt and LSST+CMB-S4 6x2pt).

Select which LSST Fisher cache to load via $LSST_FISHER_SUFFIX:
  unset / ''    -> default cache (mnu_fid = 0.1001 eV, normal hierarchy)
  'mnu060'      -> produced by scripts/driver_fisher_lsst_mnu060.py (mnu_fid = 0.06 eV)

The 2-sigma UL is reported as MNU_BASE + 2*sigma, with MNU_BASE matched
to the LSST cache: 0.1001 for default, 0.06 for mnu060.

Outputs: $LASSI_FISHER_OUT/fig7_from_chains[_SUFFIX].pdf
"""

import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
PLOT_DIR = os.environ.get('MNU_DE_PLOT_DIR', '/home/jiaqu/mnu_de/plots')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

# ---- LSST Fisher cache selection ----
SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', '').strip()
if SUFFIX.startswith('mnu060'):
    # 'mnu060' = CMB-S4 lensing noise; 'mnu060so5yr' = SO 5-yr noise
    MNU_BASE = 0.06
    MNU_FID_LASSI = 0.06
    HIERARCHY = 'degenerate'
    tag = f'_{SUFFIX}'
else:
    MNU_BASE = 0.1001
    MNU_FID_LASSI = 0.1001
    HIERARCHY = 'normal'
    tag = ''

print(f'[fig7_from_chains] LSST cache suffix = "{SUFFIX}", '
      f'mnu_fid = {MNU_FID_LASSI} eV, hierarchy = {HIERARCHY}', flush=True)

# ---- LaSSI 140x140 parameter space (matches default driver) ----
nBins = 10
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.,
                       mnuFid=MNU_FID_LASSI, hierarchy=HIERARCHY)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)
nuisancePar = galaxyBiasPar.copy()
nuisancePar.addParams(shearMultBiasPar)
nuisancePar.addParams(photoZPar)
fullPar = cosmoPar.copy()
fullPar.addParams(nuisancePar)
assert fullPar.nPar == 140

F_prior_base = fullPar.fisher.copy()

# ---- LSST data Fishers (cached) ----
def lsst_fisher_path(probe):
    base = f'output/fisher/lsst_kgs_nBins{nBins}_nL50_magbias_outliers0.1'
    if SUFFIX:
        base += f'_{SUFFIX}'
    return f'{base}_fisherdata_{probe}.txt'

F_3x2 = np.genfromtxt(lsst_fisher_path('gs'))
F_6x2 = np.genfromtxt(lsst_fisher_path('gks'))

# ---- Planck prior sources ----
PRIOR_SOURCES = {
    'CAMB_afix': os.path.join(OUT_DIR, 'Fisher_Planck_CAMB_withAlens.txt'),
    'chain_afix': os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu.txt'),
    'chain_Alens_marg': os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt'),
}


def load_prior_10(path):
    F = np.genfromtxt(path)
    if F.shape == (11, 11):
        # A_L fixed: top-left 10x10 block (infinite prior on A_L).
        return F[:10, :10]
    if F.shape == (10, 10):
        return F
    raise ValueError(f'Unexpected prior shape {F.shape} in {path}')


def load_prior_marg_alens(path):
    """A_L marginalised: invert 11x11 to cov, drop A_L row/col, reinvert."""
    F = np.genfromtxt(path)
    assert F.shape == (11, 11), f'expected 11x11 for A_L marg, got {F.shape}'
    C = np.linalg.inv(F)
    return np.linalg.inv(C[:10, :10])


priors_10 = {
    'CAMB_afix': load_prior_10(PRIOR_SOURCES['CAMB_afix']),
    'chain_afix': load_prior_10(PRIOR_SOURCES['chain_afix']),
    'chain_Alens_marg': load_prior_marg_alens(PRIOR_SOURCES['chain_Alens_marg']),
}


def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F


def cosmo_fisher_marg_nuis(F_full):
    cov = np.linalg.inv(F_full)
    return np.linalg.inv(cov[:10, :10])


I_LCDMMnu = list(cosmoPar.ILCDMMnu)
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)
iMnu_in_LCDMMnu = I_LCDMMnu.index(6)
iMnu_in_LCDMMnuW0Wa = I_LCDMMnuW0Wa.index(6)


def sigma_mnu(F_cosmo_10, IPar, iMnu):
    F_sub = F_cosmo_10[np.ix_(IPar, IPar)]
    cov_sub = np.linalg.inv(F_sub)
    return np.sqrt(cov_sub[iMnu, iMnu])


DATASETS = {
    '3x2pt': F_3x2,
    '6x2pt': F_6x2,
}

all_results = {}
for prior_label, F_prior_10 in priors_10.items():
    F_prior_full = swap(F_prior_10)
    for dset_label, F_data in DATASETS.items():
        Fc = cosmo_fisher_marg_nuis(F_prior_full + F_data)
        s_lcdm = sigma_mnu(Fc, I_LCDMMnu, iMnu_in_LCDMMnu)
        s_w0wa = sigma_mnu(Fc, I_LCDMMnuW0Wa, iMnu_in_LCDMMnuW0Wa)
        all_results[(prior_label, dset_label)] = (s_lcdm, s_w0wa)

# ---- Report ----
print(f'\nm_nu fiducial = {MNU_BASE} eV. 2-sigma UL = mnu_fid + 2*sigma.\n')
print(f'{"prior":22s} {"dataset":8s} {"s_LCDM":>10s} {"s_w0wa":>10s} '
      f'{"2s_LCDM":>10s} {"2s_w0wa":>10s} {"R":>6s}')
print('-' * 85)
for (prior, dset), (s1, s2) in all_results.items():
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    print(f'{prior:22s} {dset:8s} {s1:10.4e} {s2:10.4e} {u1:10.4f} '
          f'{u2:10.4f} {s2/s1:6.2f}')

# ---- Plot ----
fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
PRIOR_TITLES = {
    'CAMB_afix': 'LaSSI CAMB prior\n(A$_L$ fixed)',
    'chain_afix': 'Chain prior\n(mnude\\_cmb\\_only, no A$_L$)',
    'chain_Alens_marg': 'Chain prior\n(cmb\\_mnude\\_Alens, A$_L$ marg.)',
}
PRIOR_ORDER = ['CAMB_afix', 'chain_afix', 'chain_Alens_marg']
DATA_ORDER = ['3x2pt', '6x2pt']
DATA_LABEL = {
    '3x2pt': r'CMB+LSST 3$\times$2pt',
    '6x2pt': r'CMB+LSST+CMB-S4 (6$\times$2pt)',
}
u_max_global = max(MNU_BASE + 2.0 * max(s1, s2) for s1, s2 in all_results.values())

for ax, prior_key in zip(axes, PRIOR_ORDER):
    xs = np.arange(len(DATA_ORDER)) * 1.2
    bar_width = 0.6
    for x, d in zip(xs, DATA_ORDER):
        s_lcdm, s_w0wa = all_results[(prior_key, d)]
        u_lcdm = MNU_BASE + 2.0 * s_lcdm
        u_w0wa = MNU_BASE + 2.0 * s_w0wa
        ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
               edgecolor='#7a1a1a', linewidth=0.9)
        ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
               color='#e05a47', hatch='///',
               edgecolor='#7a1a1a', linewidth=0.9)
        R = s_w0wa / s_lcdm
        ax.text(x, u_w0wa + 0.010, f'R = {R:.2f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.text(x, u_lcdm / 2.0, r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.3f}',
                ha='center', va='center', fontsize=10,
                color='white', fontweight='bold')
        ax.text(x, u_w0wa - 0.005, r'$w_0 w_a$: ' + f'{u_w0wa:.3f}',
                ha='center', va='top', fontsize=9, color='#5a0d0d')
    ax.set_xticks(xs)
    ax.set_xticklabels([DATA_LABEL[d] for d in DATA_ORDER], fontsize=10)
    ax.set_title(PRIOR_TITLES[prior_key], fontsize=11)
    ax.grid(axis='y', alpha=0.3)

axes[0].set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
for ax in axes:
    ax.set_ylim(0, u_max_global * 1.3)

legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
axes[0].legend(handles=legend_elems, loc='upper left', fontsize=10, frameon=True)
fig.suptitle(f'Fig. 7 reproduction (LSST Fisher: mnu_fid = {MNU_FID_LASSI} eV)',
             fontsize=13, y=1.02)
plt.tight_layout()

out_path = os.path.join(PLOT_DIR, f'fig7_from_chains{tag}.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
