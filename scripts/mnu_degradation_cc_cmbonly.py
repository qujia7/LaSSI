#!/usr/bin/env python3
"""Two-panel bar plot, CMB-only datasets:
  Left panel  — CMB only (Cosmo_Cleaner Planck prior, no data)
  Right panel — CMB + CMB-S4 lensing auto (kk)

Each panel shows two bars using the CC Planck prior in two A_lens
variants (afix, amarg), with a +A_lens-marg arrow.

First-run behavior: if the kk-only LSST-pipeline Fisher is not cached at
  output/fisher/<name>_fisherdata_kkonly.txt
the script instantiates FisherLsst (reads cached cov/ and dDatadPar/) and
computes it with the kk-only mask, then saves for reuse. Subsequent runs
just load it.

Writes: $LASSI_FISHER_OUT/mnu_degradation_cc_cmbonly.pdf
"""

import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)
_mpl_cache = os.path.join(OUT_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyArrowPatch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

# ---- Build fullPar exactly as LaSSI does ----
nBins = 10
nL = 50
fsky = 0.35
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

# ---- Load CC 10-param Fisher, derive afix and amarg in LaSSI basis ----
A_S_FID = 2.105e-9
d = np.load(os.path.join(OUT_DIR, 'planck_fisher_compare/fishers_10param_alens.npz'))
F10 = d['F_B']
F9_afix  = F10[:9, :9]
FAA = F10[9, 9]
FAi = F10[9, :9]
F9_amarg = F9_afix - np.outer(FAi, FAi) / FAA

J = np.eye(9); J[2, 2] = A_S_FID
F9_afix_lassi  = J.T @ F9_afix  @ J
F9_amarg_lassi = J.T @ F9_amarg @ J

def embed_9_into_10(F9):
    F = np.zeros((10, 10))
    F[:9, :9] = F9
    return F

F_prior_cc_afix_10  = embed_9_into_10(F9_afix_lassi)
F_prior_cc_amarg_10 = embed_9_into_10(F9_amarg_lassi)

# ---- Get kk-only data Fisher (cache or compute) ----
# Cache in scratch (compute nodes can't write to $HOME/LaSSI/output/).
NAME = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1'
kk_path = os.path.join(OUT_DIR, 'planck_fisher_compare',
                       f'{NAME}_fisherdata_kkonly.txt')

if os.path.exists(kk_path):
    print(f'Loading cached kk Fisher: {kk_path}', flush=True)
    F_kk = np.genfromtxt(kk_path)
else:
    print(f'kk Fisher not cached — computing via FisherLsst ...', flush=True)
    from cmb import CMB
    from cmb_lensing_rec import CMBLensRec
    from fisher_lsst import FisherLsst
    nProc = 4
    cmb_exp = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9,
                  lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name='cmbs4')
    cmbLensRec = CMBLensRec(cmb_exp, save=False, nProc=nProc)
    fNk = cmbLensRec.fN_k_mv
    fish = FisherLsst(cosmoPar, galaxyBiasPar, shearMultBiasPar, photoZPar,
                      nBins=nBins, nL=nL, fsky=fsky, fNk=fNk,
                      magBias=True, nProc=nProc, save=False)
    # mask = 1 means exclude. kkOnly: unmask first nKK*nL elements only.
    kkOnlyMask = np.ones(fish.nData)
    kkOnlyMask[:fish.nKK * fish.nL] = 0
    F_kk = fish.generateFisher(mask=fish.lMaxMask + kkOnlyMask)
    np.savetxt(kk_path, F_kk)
    print(f'Saved {kk_path}', flush=True)

assert F_kk.shape == (140, 140)

# ---- Build all 4 combos ----
# "CMB only" cases: no data Fisher, only the CC prior.
# "CMB+S4 kk" cases: CC prior + F_kk (F_kk carries info in cosmo block,
# essentially zero in nuisance rows for the kk auto).
combos = {
    ('cmb_only', 'afix'):  F_prior_base.copy(),   # placeholder, replaced below
    ('cmb_only', 'amarg'): F_prior_base.copy(),
    ('cmb_s4',   'afix'):  F_prior_base.copy(),
    ('cmb_s4',   'amarg'): F_prior_base.copy(),
}

def swap_cosmo(p10, prior_base):
    F = prior_base.copy()
    F[:10, :10] = p10
    return F

F_prior_afix_base  = swap_cosmo(F_prior_cc_afix_10,  F_prior_base)
F_prior_amarg_base = swap_cosmo(F_prior_cc_amarg_10, F_prior_base)

combos[('cmb_only', 'afix')]  = F_prior_afix_base
combos[('cmb_only', 'amarg')] = F_prior_amarg_base
combos[('cmb_s4',   'afix')]  = F_prior_afix_base  + F_kk
combos[('cmb_s4',   'amarg')] = F_prior_amarg_base + F_kk

# ---- Marginalize nuisance, extract sigma(mnu) ----
# For "CMB only" cases: F_full has zero nuisance entries → 140x140 is singular.
# Work in cosmo space directly: take the 10x10 cosmo block of each full Fisher.
# For "CMB+S4" cases: F_kk carries no nuisance info either, so same story.
# Physically: "CMB only" forecasts don't involve LSST nuisances.
def cosmo_fisher(F_full, has_nuisance=False):
    if has_nuisance:
        cov = np.linalg.inv(F_full)
        return np.linalg.inv(cov[:10, :10])
    else:
        return F_full[:10, :10]

F_cosmo = {k: cosmo_fisher(v, has_nuisance=False) for k, v in combos.items()}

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
print(f'\nUsing m_nu fiducial = {MNU_BASE} eV.\n')
print(f'{"combo":22s} {"sigma_LCDM":>12s} {"sigma_w0wa":>12s} '
      f'{"2s_up_LCDM":>12s} {"2s_up_w0wa":>12s} {"R":>6s}')
for key, (s1, s2) in results.items():
    u1 = MNU_BASE + 2.0 * s1
    u2 = MNU_BASE + 2.0 * s2
    print(f'{str(key):22s} {s1:12.4e} {s2:12.4e} {u1:12.4f} {u2:12.4f} {s2/s1:6.2f}')

# ---- Plot: 2 panels, 2 bars each ----
PANEL_KEYS = ['cmb_only', 'cmb_s4']
PANEL_TITLE = {
    'cmb_only': 'CMB only (Planck)',
    'cmb_s4':   'CMB + CMB-S4 $\kappa\kappa$',
}
PRIOR_ORDER = ['afix', 'amarg']
PRIOR_SUBLABEL = {'afix': r'$A_L$ fixed', 'amarg': r'$A_L$ marg'}

fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), sharey=True)
bar_width = 0.55
inner_gap = 0.25

u_max = 0.0
for key, (s1, s2) in results.items():
    u_max = max(u_max, MNU_BASE + 2.0 * s2)

for ax, panel in zip(axes, PANEL_KEYS):
    xs = np.arange(len(PRIOR_ORDER)) * (bar_width + inner_gap)
    tops = []
    for x, p in zip(xs, PRIOR_ORDER):
        s_lcdm, s_w0wa = results[(panel, p)]
        u_lcdm = MNU_BASE + 2.0 * s_lcdm
        u_w0wa = MNU_BASE + 2.0 * s_w0wa
        tops.append(u_w0wa)
        ax.bar(x, u_lcdm, width=bar_width, color='#3e63d6',
               edgecolor='#7a1a1a', linewidth=0.8)
        ax.bar(x, u_w0wa - u_lcdm, width=bar_width, bottom=u_lcdm,
               color='#e05a47', hatch='///',
               edgecolor='#7a1a1a', linewidth=0.8)
        R = s_w0wa / s_lcdm
        ax.text(x, u_w0wa + 0.010, f'R = {R:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.text(x, u_lcdm / 2.0, r'$\Lambda$CDM:' + '\n' + f'{u_lcdm:.3f}',
                ha='center', va='center', fontsize=9,
                color='white', fontweight='bold')
        ax.text(x, u_w0wa - 0.005, r'$w_0 w_a$: ' + f'{u_w0wa:.3f}',
                ha='center', va='top', fontsize=8, color='#5a0d0d')
    # Arrow afix -> amarg above the bars
    y_anchor = max(tops) + 0.05
    arrow = FancyArrowPatch(
        (xs[0], y_anchor), (xs[1], y_anchor),
        arrowstyle='-|>', mutation_scale=18,
        color='#333', linewidth=1.5,
    )
    ax.add_patch(arrow)
    ax.text((xs[0] + xs[1]) / 2.0, y_anchor + 0.006,
            r'$+A_L$ marg', ha='center', va='bottom',
            fontsize=10, color='#333', fontweight='bold')

    ax.set_xticks(xs)
    ax.set_xticklabels([PRIOR_SUBLABEL[p] for p in PRIOR_ORDER], fontsize=11)
    ax.set_title(PANEL_TITLE[panel], fontsize=13)
    ax.grid(axis='y', alpha=0.3)
    ax.set_xlim(xs[0] - bar_width, xs[-1] + bar_width)

axes[0].set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]', fontsize=12)
for ax in axes:
    ax.set_ylim(0, max(u_max * 1.45, 0.40))

legend_elems = [
    Patch(facecolor='#3e63d6', edgecolor='#7a1a1a',
          label=r'$\Lambda$CDM + $\sum m_\nu$'),
    Patch(facecolor='#e05a47', hatch='///', edgecolor='#7a1a1a',
          label=r'$w_0 w_a$ degradation'),
]
axes[0].legend(handles=legend_elems, loc='upper left', fontsize=11, frameon=True)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, 'mnu_degradation_cc_cmbonly.pdf')
fig.savefig(out_path, bbox_inches='tight')
print(f'\nSaved {out_path}')
