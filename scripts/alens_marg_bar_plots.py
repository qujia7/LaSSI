#!/usr/bin/env python3
"""Bar plots of marginalized 1-sigma cosmological constraints, comparing:
  - stored LaSSI Planck prior
  - CAMB Planck prior with Alens fixed
  - CAMB Planck prior with Alens marginalized

for each of: Planck-only, Planck+LSST 3x2pt, Planck+LSST 6x2pt.

Additionally, a "widening factor" plot shows sigma(Amarg) / sigma(Afix)
per parameter for each data combination — i.e. how much Alens
marginalization degrades the constraint when we start from the same
CAMB-based prior.

Inputs:
  $LASSI_FISHER_OUT/Fisher_Planck_CAMB_withAlens.txt  (11x11)
  output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_{gs,gks}.txt

Outputs: PDFs in $LASSI_FISHER_OUT:
  alens_bar_sigma_{subspace}.pdf         — grouped bars, all 9 variants
  alens_bar_widening_{subspace}.pdf      — Alens widening factor, 3 data cases
"""

import os, sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

# ---- Build fullPar exactly as LaSSI does ----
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

# ---- CAMB 11x11 → Afix and Amarg ----
F_camb11 = np.genfromtxt(os.path.join(OUT_DIR, 'Fisher_Planck_CAMB_withAlens.txt'))
F_camb_afix = F_camb11[:10, :10]
FAA = F_camb11[10, 10]
FAi = F_camb11[10, :10]
F_camb_amarg = F_camb_afix - np.outer(FAi, FAi) / FAA

def swap_planck(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F

F_prior_stored = F_prior_base.copy()
F_prior_afix = swap_planck(F_camb_afix)
F_prior_amarg = swap_planck(F_camb_amarg)

# ---- Load cached LSST data Fishers ----
F_3x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gs.txt')
F_6x2 = np.genfromtxt('output/fisher/lsst_kgs_nBins10_nL50_magbias_outliers0.1_fisherdata_gks.txt')

# ---- 9 combinations ----
combos = {
    ('planckonly', 'stored'): F_prior_stored,
    ('planckonly', 'afix'):   F_prior_afix,
    ('planckonly', 'amarg'):  F_prior_amarg,
    ('3x2pt', 'stored'): F_prior_stored + F_3x2,
    ('3x2pt', 'afix'):   F_prior_afix + F_3x2,
    ('3x2pt', 'amarg'):  F_prior_amarg + F_3x2,
    ('6x2pt', 'stored'): F_prior_stored + F_6x2,
    ('6x2pt', 'afix'):   F_prior_afix + F_6x2,
    ('6x2pt', 'amarg'):  F_prior_amarg + F_6x2,
}
cosmo_invs = {k: np.linalg.inv(F)[:10, :10] for k, F in combos.items()}


def sig_in_subspace(key, IPar):
    """Marginalized sigma for cosmo params in IPar, using combo 'key'."""
    inv_sub = cosmo_invs[key][np.ix_(IPar, IPar)]
    return np.sqrt(np.diag(inv_sub))


SUBSPACES = [
    ('full',     list(range(10))),
    ('lcdm',     cosmoPar.ILCDM),
    ('lcdmw0',   cosmoPar.ILCDMW0),
    ('lcdmw0wa', cosmoPar.ILCDMW0Wa),
    ('lcdmmnu',  cosmoPar.ILCDMMnu),
    ('lcdmcurv', cosmoPar.ILCDMCurv),
]

DATA_CASES = ['planckonly', '3x2pt', '6x2pt']
PRIOR_VARIANTS = ['stored', 'afix', 'amarg']
PRIOR_LABELS = {
    'stored': 'Planck stored',
    'afix':   'CAMB (A_L fixed)',
    'amarg':  'CAMB (A_L marg)',
}
DATA_LABELS = {
    'planckonly': 'Planck only',
    '3x2pt':      '+ LSST 3x2pt',
    '6x2pt':      '+ LSST 6x2pt',
}
PRIOR_COLORS = {'stored': '#d62728', 'afix': '#1f77b4', 'amarg': '#2ca02c'}
DATA_HATCH = {'planckonly': '', '3x2pt': '//', '6x2pt': 'xx'}


def plot_sigma_bars(sub_tag, IPar):
    """Grouped bars of sigma(param) across 9 combos, log scale."""
    par_sub = cosmoPar.extractParams(IPar, marg=False)
    names = par_sub.namesLatex
    nP = len(IPar)
    nGroup = 9  # 3 data cases x 3 prior variants
    width = 0.85 / nGroup

    fig, ax = plt.subplots(figsize=(max(9, 1.1 * nP), 5.5))
    x = np.arange(nP)
    for di, d in enumerate(DATA_CASES):
        for pi, p in enumerate(PRIOR_VARIANTS):
            sig = sig_in_subspace((d, p), IPar)
            offset = (di * 3 + pi - 4) * width
            ax.bar(x + offset, sig, width=width * 0.95,
                   color=PRIOR_COLORS[p], hatch=DATA_HATCH[d],
                   edgecolor='black', linewidth=0.4,
                   label=f'{DATA_LABELS[d]}, {PRIOR_LABELS[p]}')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, fontsize=11)
    ax.set_ylabel(r'marginalized $\sigma$', fontsize=12)
    ax.set_title(f'Marginalized 1-$\\sigma$  ({sub_tag})', fontsize=12)
    ax.grid(axis='y', which='both', alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left',
              fontsize=8, ncol=1, frameon=True)
    path = os.path.join(OUT_DIR, f'alens_bar_sigma_{sub_tag}.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {path}')


def plot_widening_bars(sub_tag, IPar):
    """Bar plot of sigma(Amarg)/sigma(Afix) per param, for 3 data cases.

    This isolates the Alens-marginalization effect on the *final*
    constraint — starting from the same CAMB prior.
    """
    par_sub = cosmoPar.extractParams(IPar, marg=False)
    names = par_sub.namesLatex
    nP = len(IPar)
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(9, 1.1 * nP), 5.0))
    x = np.arange(nP)
    for di, d in enumerate(DATA_CASES):
        sig_afix = sig_in_subspace((d, 'afix'), IPar)
        sig_amarg = sig_in_subspace((d, 'amarg'), IPar)
        ratio = sig_amarg / sig_afix
        offset = (di - 1) * width
        ax.bar(x + offset, ratio, width=width * 0.95,
               color=PRIOR_COLORS['amarg'], hatch=DATA_HATCH[d],
               edgecolor='black', linewidth=0.4,
               label=DATA_LABELS[d])
    ax.axhline(1.0, color='k', linewidth=0.8, linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, fontsize=11)
    ax.set_ylabel(r'$\sigma_\mathrm{A_L\ marg} \,/\, \sigma_\mathrm{A_L\ fixed}$',
                  fontsize=12)
    ax.set_title(f'Alens marginalization widening ({sub_tag})', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=10, frameon=True)
    path = os.path.join(OUT_DIR, f'alens_bar_widening_{sub_tag}.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {path}')


print('Generating sigma bar plots:')
for sub_tag, IPar in SUBSPACES:
    plot_sigma_bars(sub_tag, IPar)

print('\nGenerating Alens widening-factor bar plots:')
for sub_tag, IPar in SUBSPACES:
    plot_widening_bars(sub_tag, IPar)

print('\nDone.')
