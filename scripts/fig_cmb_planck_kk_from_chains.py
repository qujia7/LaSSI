#!/usr/bin/env python3
"""Two-bar sanity check: CMB + Planck-reconstruction C_L^kk, A_L fixed vs
marginalised. Mirrors mnu_de Session 12 bars 3 and 4 (actplanckspt3g kk)
but using Planck-like lensing reconstruction noise. Expectation: with
A_L marginalised, R -> ~1 (DE-free), matching the mnu_de real-data result.

Approach:
  * Reuse the cached LaSSI LSST derivatives and 6x2pt covariance (from
    the mnu060 run). Extract the kk auto block: cov[0:50, 0:50] and
    derivs[:, 0:50].
  * LaSSI's kk cov block is diagonal with entry
        cov_kk[i,i] = 2 (C_kk + N_S4)^2 / Nmodes[i]
    The S4 reconstruction noise is fNk_S4(L) evaluated at LaSSI's 50
    kk multipole bins.
  * Compute Planck-like N_planck(L) with CMBLensRec (planckSmicaCmb
    preset, beam=5', noise=60 uK-arcmin, 143 GHz). See
    scripts/compute_planck_cmblensrec.py.
  * Swap the S4 noise for Planck noise:
        cov_kk_planck[i,i] = cov_kk_S4[i,i] * ((C_kk + N_planck) / (C_kk + N_S4))^2
    where (C_kk + N_S4) is extracted from the cached cov via
        (C_kk + N_S4)(L_i) = sqrt(cov_kk_S4[i,i] * Nmodes[i] / 2)
  * Build Fisher, combine with chain Planck prior, report sigma(mnu).

Selection via $LSST_FISHER_SUFFIX = 'mnu060' (default) or '' (legacy).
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
from cmb import CMB
from cmb_lensing_rec import CMBLensRec
from utils import generateEllBins

# ---- Configuration ----
SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
if SUFFIX == 'mnu060':
    MNU_BASE = 0.06
    MNU_FID = 0.06
    HIERARCHY = 'degenerate'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060'
else:
    MNU_BASE = 0.1001
    MNU_FID = 0.1001
    HIERARCHY = 'normal'
    cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1'

nBins = 10
nL = 50
fsky = 0.35
lMin_bin = 20.
lMax_bin = 1.e3

# ---- Parameter space (matches driver/fig7 setup) ----
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.,
                       mnuFid=MNU_FID, hierarchy=HIERARCHY)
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

# ---- Load derivatives and LaSSI (CMB-S4) cov ----
dDatadPar_path = f'output/dDatadPar/dDatadPar_{cache_name}'
cov_path = f'output/cov/{cache_name}_cov.npy'
print(f'[fig_cmb_planck_kk] Loading caches...', flush=True)
derivs = np.genfromtxt(dDatadPar_path)
cov = np.load(cov_path)
print(f'  derivs {derivs.shape}, cov {cov.shape}', flush=True)

# kk block = first nKK * nL = 50 entries
nKK = 1
kk = slice(0, nKK * nL)
cov_kk_S4 = cov[kk, kk]
derivs_kk = derivs[:, kk]
assert cov_kk_S4.shape == (nL, nL)

# ---- LaSSI kk L bins (used for both noise curves) ----
L, dL, Nmodes, Le = generateEllBins(lMin_bin, lMax_bin, nL, fsky)
assert len(L) == nL
# LaSSI scales the kk data vector by (kUnit^2 * L^alpha) and the cov by
# (kUnit^2 * L^alpha)^2 -- see fisher_lsst.py L47/1047/1179. These are the
# same constants LaSSI uses internally; they must be undone when extracting
# raw (C + N) from the stored cov diagonal.
KUNIT = 3.0      # fisher_lsst.FisherLsst.kUnit
ALPHA = 1.0      # fisher_lsst.FisherLsst.alpha
scale_kk = (KUNIT**2 * L**ALPHA)**2   # factor multiplying 2 (C+N)^2 / Nmodes

# ---- Reconstruction noises: S4 (already cached) and Planck ----
cmb_s4 = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9,
             lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name='cmbs4')
cmb_planck = CMB(beam=5., noise=60., nu1=143.e9, nu2=143.e9,
                 lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name='plancksmica')

rec_s4 = CMBLensRec(cmb_s4, save=False, nProc=1)
rec_planck = CMBLensRec(cmb_planck, save=False, nProc=1)

N_S4 = rec_s4.fN_k_mv(L)
N_planck = rec_planck.fN_k_mv(L)
print(f'  N_kk_S4[L=100] = {rec_s4.fN_k_mv(100.):.3e}, '
      f'N_kk_planck[L=100] = {rec_planck.fN_k_mv(100.):.3e}', flush=True)

# ---- Back out (C_kk + N_S4) from cov_kk_S4 diagonal ----
# cov_kk_stored[i,i] = scale_kk[i] * 2 (C + N_S4)^2 / Nmodes[i]
diag_S4 = np.diag(cov_kk_S4)
C_plus_N_S4 = np.sqrt(diag_S4 * Nmodes / (2.0 * scale_kk))
C_kk = C_plus_N_S4 - N_S4
assert np.all(C_kk > 0), 'unphysical C_kk extraction'

C_plus_N_planck = C_kk + N_planck
diag_planck = scale_kk * 2.0 * C_plus_N_planck**2 / Nmodes
cov_kk_planck = np.diag(diag_planck)

print(f'  C_kk[L=100]       ~ {np.interp(100., L, C_kk):.3e}', flush=True)
print(f'  (C+N)_S4[L=100]   ~ {np.interp(100., L, C_plus_N_S4):.3e}', flush=True)
print(f'  (C+N)_planck[L=100]~ {np.interp(100., L, C_plus_N_planck):.3e}', flush=True)

# ---- Fisher from kk only, for each experiment ----
def F_kk_from_cov(cov_kk_diag):
    inv = np.linalg.inv(cov_kk_diag)
    return derivs_kk @ inv @ derivs_kk.T

F_kk_S4 = F_kk_from_cov(cov_kk_S4)
F_kk_planck = F_kk_from_cov(cov_kk_planck)

# ---- Chain Planck priors ----
PRIOR_SOURCES = {
    'chain_afix':       os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu.txt'),
    'chain_Alens_marg': os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt'),
}

def load_prior_10(path):
    F = np.genfromtxt(path)
    if F.shape == (11, 11):
        return F[:10, :10]
    return F

def load_prior_marg_alens(path):
    F = np.genfromtxt(path)
    assert F.shape == (11, 11)
    return np.linalg.inv(np.linalg.inv(F)[:10, :10])

priors_10 = {
    'chain_afix':       load_prior_10(PRIOR_SOURCES['chain_afix']),
    'chain_Alens_marg': load_prior_marg_alens(PRIOR_SOURCES['chain_Alens_marg']),
}

def swap(p10):
    F = F_prior_base.copy()
    F[:10, :10] = p10
    return F

def cosmo_fisher_marg_nuis(F_full):
    return np.linalg.inv(np.linalg.inv(F_full)[:10, :10])

I_LCDMMnu = list(cosmoPar.ILCDMMnu)
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)
iMnu_LCDM = I_LCDMMnu.index(6)
iMnu_W0Wa = I_LCDMMnuW0Wa.index(6)

def sigma_mnu(F10, IPar, iMnu):
    return np.sqrt(np.linalg.inv(F10[np.ix_(IPar, IPar)])[iMnu, iMnu])

# ---- Evaluate: prior x (S4, Planck) x (A_L fix, A_L marg) ----
results = {}
for exp_label, F_kk in [('S4', F_kk_S4), ('Planck', F_kk_planck)]:
    for prior_label, F_prior_10 in priors_10.items():
        F_full = swap(F_prior_10) + F_kk
        Fc = cosmo_fisher_marg_nuis(F_full)
        s_lcdm = sigma_mnu(Fc, I_LCDMMnu, iMnu_LCDM)
        s_w0wa = sigma_mnu(Fc, I_LCDMMnuW0Wa, iMnu_W0Wa)
        results[(exp_label, prior_label)] = (s_lcdm, s_w0wa)

# ---- Report ----
print(f'\nCMB prior (chain) + experiment C_L^kk. mnu_fid = {MNU_BASE} eV.\n')
print(f'{"exp":8s} {"prior":22s} {"s_LCDM":>10s} {"s_w0wa":>10s} '
      f'{"2s_LCDM":>10s} {"2s_w0wa":>10s} {"R":>6s}')
print('-' * 80)
for (exp, prior), (s1, s2) in results.items():
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    print(f'{exp:8s} {prior:22s} {s1:10.4e} {s2:10.4e} {u1:10.4f} '
          f'{u2:10.4f} {s2/s1:6.2f}')

# ---- Two separate bar plots: one per experiment ----
EXP_TITLES = {
    'Planck': 'CMB prior (chain) + Planck $C_L^{\\kappa\\kappa}$',
    'S4':     'CMB prior (chain) + CMB-S4 $C_L^{\\kappa\\kappa}$',
}
EXP_NOISE = {
    'Planck': "beam 5', 60 $\\mu$K-arcmin (143 GHz)",
    'S4':     "beam 1', 1 $\\mu$K-arcmin (143 GHz)",
}
BAR_ORDER = ['chain_afix', 'chain_Alens_marg']
BAR_LABELS = {
    'chain_afix':       'CMB + $C_L^{\\kappa\\kappa}$\n(A$_{\\rm lens}$ fixed)',
    'chain_Alens_marg': 'CMB + A$_{\\rm lens}$ + $C_L^{\\kappa\\kappa}$\n(A$_{\\rm lens}$ marginalised)',
}
tag = f'_{SUFFIX}' if SUFFIX else ''


def make_bar_plot(exp, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    xs = np.arange(len(BAR_ORDER)) * 1.2
    u_max_local = max(MNU_BASE + 2.0 * max(results[(exp, k)][0], results[(exp, k)][1])
                      for k in BAR_ORDER)
    for x, key in zip(xs, BAR_ORDER):
        s_lcdm, s_w0wa = results[(exp, key)]
        u_lcdm = MNU_BASE + 2.0 * s_lcdm
        u_w0wa = MNU_BASE + 2.0 * s_w0wa
        ax.bar(x, u_lcdm, width=0.6, color='#3e63d6',
               edgecolor='#7a1a1a', linewidth=0.9)
        ax.bar(x, u_w0wa - u_lcdm, width=0.6, bottom=u_lcdm,
               color='#e05a47', hatch='///',
               edgecolor='#7a1a1a', linewidth=0.9)
        R = s_w0wa / s_lcdm
        ax.text(x, u_w0wa + 0.012, f'R = {R:.2f}',
                ha='center', va='bottom', fontsize=13, fontweight='bold')
        ax.text(x, u_w0wa - 0.005, r'$w_0 w_a$: ' + f'{u_w0wa:.2f}',
                ha='center', va='top', fontsize=10, color='#5a0d0d')
        ax.text(x, u_lcdm / 2.0, r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.2f}',
                ha='center', va='center', fontsize=11,
                color='white', fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xticklabels([BAR_LABELS[k] for k in BAR_ORDER], fontsize=11)
    ax.set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
    ax.set_ylim(0, u_max_local * 1.35)
    ax.grid(axis='y', alpha=0.3)
    ax.set_title(EXP_TITLES[exp] + '\n' + EXP_NOISE[exp], fontsize=12, pad=10)
    legend_elems = [
        Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
              label=r'$\Lambda$CDM + $\sum m_\nu$'),
        Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
              label=r'$w_0 w_a$ degradation'),
    ]
    ax.legend(handles=legend_elems, loc='upper left', fontsize=11, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')


out_planck = os.path.join(PLOT_DIR, f'cmb_planck_kk_from_chains{tag}.pdf')
out_s4 = os.path.join(PLOT_DIR, f'cmb_s4_kk_from_chains_corrected{tag}.pdf')
make_bar_plot('Planck', out_planck)
make_bar_plot('S4', out_s4)
