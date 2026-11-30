#!/usr/bin/env python3
"""Clean 2-bar reproduction of paper Fig 7 using the LaSSI CAMB 11x11
Fisher with A_lens fixed at 1 (top-left 10x10 block) as the Planck prior.
This is the closest apples-to-apples to the paper's setup when A_lens
and other extensions beyond {m_nu, w_0, w_a} are not free.

Output: $LASSI_FISHER_OUT/fig7_afix_reproduction.pdf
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

# ---- fullPar build (same as alens_mnu_degradation_bar.py) ----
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
assert fullPar.nPar == 140

F_prior_base = fullPar.fisher.copy()

# ---- CAMB 11x11 -> afix (A_lens fixed: top-left 10x10 block) ----
F_camb11 = np.genfromtxt(os.path.join(OUT_DIR, 'Fisher_Planck_CAMB_withAlens.txt'))
F_camb_afix = F_camb11[:10, :10]

def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F

F_prior_afix = swap(F_camb_afix)

# ---- Cached LSST data Fishers ----
F_3x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gs.txt')
F_6x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gks.txt')

combos = {
    '3x2pt': F_prior_afix + F_3x2,
    '6x2pt': F_prior_afix + F_6x2,
}

def cosmo_fisher_marg_nuis(F_full):
    cov = np.linalg.inv(F_full)
    return np.linalg.inv(cov[:10, :10])

F_cosmo = {k: cosmo_fisher_marg_nuis(v) for k, v in combos.items()}

I_LCDMMnu     = list(cosmoPar.ILCDMMnu)
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)
iMnu_in_LCDMMnu     = I_LCDMMnu.index(6)
iMnu_in_LCDMMnuW0Wa = I_LCDMMnuW0Wa.index(6)

def sigma_mnu(F_cosmo_10, IPar, iMnu):
    F_sub = F_cosmo_10[np.ix_(IPar, IPar)]
    cov_sub = np.linalg.inv(F_sub)
    return np.sqrt(cov_sub[iMnu, iMnu])

results = {}
for key, Fc in F_cosmo.items():
    s_lcdm = sigma_mnu(Fc, I_LCDMMnu, iMnu_in_LCDMMnu)
    s_w0wa = sigma_mnu(Fc, I_LCDMMnuW0Wa, iMnu_in_LCDMMnuW0Wa)
    results[key] = (s_lcdm, s_w0wa)

MNU_BASE = 0.06
print(f'Using m_nu fiducial = {MNU_BASE} eV.\n')
print(f'{"combo":10s} {"sigma_LCDM":>12s} {"sigma_w0wa":>12s} '
      f'{"2s_up_LCDM":>12s} {"2s_up_w0wa":>12s} {"R":>6s}')
for key, (s1, s2) in results.items():
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    print(f'{key:10s} {s1:12.4e} {s2:12.4e} {u1:12.4f} {u2:12.4f} {s2/s1:6.2f}')

# ---- Plot: 2 bars, Fig 7 style ----
DATA_ORDER = ['3x2pt', '6x2pt']
DATA_LABEL = {
    '3x2pt': r'CMB + LSST 3$\times$2pt' + '\n' + r'($gg, g\gamma, \gamma\gamma$)',
    '6x2pt': r'CMB + LSST + CMB-S4' + '\n' + r'(6$\times$2pt)',
}

fig, ax = plt.subplots(figsize=(8, 6))
xs = np.arange(len(DATA_ORDER)) * 1.2
bar_width = 0.6
u_max = 0.0

for x, d in zip(xs, DATA_ORDER):
    s_lcdm, s_w0wa = results[d]
    u_lcdm = MNU_BASE + 2.0 * s_lcdm
    u_w0wa = MNU_BASE + 2.0 * s_w0wa
    u_max = max(u_max, u_w0wa)
    ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
           edgecolor='#7a1a1a', linewidth=0.9)
    ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
           color='#e05a47', hatch='///',
           edgecolor='#7a1a1a', linewidth=0.9)
    R = s_w0wa / s_lcdm
    ax.text(x, u_w0wa + 0.012, f'R = {R:.1f}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.text(x, u_lcdm / 2.0, r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.3f}',
            ha='center', va='center', fontsize=11,
            color='white', fontweight='bold')
    ax.text(x, u_w0wa - 0.005, r'$w_0 w_a$: ' + f'{u_w0wa:.3f}',
            ha='center', va='top', fontsize=10, color='#5a0d0d')

ax.set_xticks(xs)
ax.set_xticklabels([DATA_LABEL[d] for d in DATA_ORDER], fontsize=11)
ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
ax.set_ylim(0, max(u_max * 1.4, 0.40))
ax.grid(axis='y', alpha=0.3)

legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
ax.legend(handles=legend_elems, loc='upper left', fontsize=11, frameon=True)

ax.set_title('Planck prior: LaSSI CAMB 11x11, A$_L$ fixed',
             fontsize=12, pad=10)

plt.tight_layout()
out_path = os.path.join(PLOT_DIR, 'fig7_afix_reproduction.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
