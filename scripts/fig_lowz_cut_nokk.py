#!/usr/bin/env python3
"""Companion to fig_lowz_cut_gg_kg.py: same low-z galaxy-bin removal
scan but with the CMB lensing auto (kk) REMOVED from each combo, to
test whether kk's broad (low-z-reaching) kernel is what keeps the
w0wa degradation R from decreasing.

Combos:
  1. kg + gg          (the kk,kg,gg bar minus kk)
  2. 5x2pt no kk      (kg, ks, gg, gs, ss)
  3. kk alone         (reference, no cut dependence)

Same chain prior (A_L marginalised) and mnu060 cache as the main scan.
Outputs to $LOWZ_OUT_DIR (default /scratch/jiaqu/lassi_fisher/lowz_cut).
"""
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
RES_DIR = os.environ.get('LOWZ_OUT_DIR', '/scratch/jiaqu/lassi_fisher/lowz_cut')
os.makedirs(RES_DIR, exist_ok=True)
_mpl_cache = os.path.join(RES_DIR, 'mpl_cache')
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_cache)

import numpy as np
from scipy import integrate, optimize
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

SUFFIX = os.environ.get('LSST_FISHER_SUFFIX', 'mnu060').strip()
MNU_BASE = 0.06
# 'mnu060' = CMB-S4 lensing noise; 'mnu060so5yr' = SO 5-yr noise
cache_name = f'lsst_kgs_nBins10_nL50_magbias_outliers0.1_{SUFFIX}'
nBins, nL = 10, 50
NCUT_MAX = 6

cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.,
                       mnuFid=0.06, hierarchy='degenerate')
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

# Tomo bin bounds (equal-number SRD split)
f_dndz = lambda z: z**2. * np.exp(-(z/0.11)**0.68)
norm = integrate.quad(f_dndz, 0.005, 4., epsabs=0., epsrel=1.e-3)[0]
cumul = lambda zM: integrate.quad(f_dndz, 0.005, zM,
                                  epsabs=0., epsrel=1.e-3)[0] / norm
zBounds = np.zeros(nBins+1)
zBounds[0], zBounds[-1] = 0.005, 4.
for iBin in range(nBins-1):
    zBounds[iBin+1] = optimize.brentq(
        lambda zM: cumul(zM) - (iBin+1.)/nBins, 0.005, 4.)
print('Tomo bin bounds:', np.array2string(zBounds, precision=3))

derivs = np.genfromtxt(f'output/dDatadPar/dDatadPar_{cache_name}')
cov = np.load(f'output/cov/{cache_name}_cov.npy')
sizes = np.load(f'output/fisher/datavec_sizes_nBins{nBins}_nL{nL}.npy')
nKK, nKG, nKS, nGG, nGS, nSS, _nL = (int(x) for x in sizes)
assert _nL == nL
lMaxMask = np.load(f'output/fisher/lMaxMask_nBins{nBins}_nL{nL}_{SUFFIX}.npy')

off_kk = 0
off_kg = off_kk + nKK * nL
off_ks = off_kg + nKG * nL
off_gg = off_ks + nKS * nL
off_gs = off_gg + nGG * nL
off_ss = off_gs + nGS * nL
nData = off_ss + nSS * nL

def spec_slice(off, iSpec):
    return slice(off + iSpec * nL, off + (iSpec + 1) * nL)

gg_pairs = [(i, j) for i in range(nBins) for j in range(i, nBins)]
gs_pairs = [(i, j) for i in range(nBins) for j in range(nBins)]

def build_mask(nCut, use_kk, use_kg, use_ks, use_gg, use_gs, use_ss):
    keep = np.zeros(nData, dtype=bool)
    if use_kk:
        keep[off_kk:off_kg] = True
    if use_kg:
        for i in range(nBins):
            if i >= nCut:
                keep[spec_slice(off_kg, i)] = True
    if use_ks:
        keep[off_ks:off_gg] = True
    if use_gg:
        for iSpec, (i, j) in enumerate(gg_pairs):
            if min(i, j) >= nCut:
                keep[spec_slice(off_gg, iSpec)] = True
    if use_gs:
        for iSpec, (i, j) in enumerate(gs_pairs):
            if i >= nCut:
                keep[spec_slice(off_gs, iSpec)] = True
    if use_ss:
        keep[off_ss:nData] = True
    keep &= (lMaxMask == 0)
    return keep

def fisher_from_mask(keep_mask):
    idx = np.where(keep_mask)[0]
    C_sub = cov[np.ix_(idx, idx)]
    D = derivs[:, idx]
    return D @ np.linalg.solve(C_sub, D.T)

prior_path = os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt')
F11 = np.genfromtxt(prior_path)
F_prior_10 = np.linalg.inv(np.linalg.inv(F11)[:10, :10])
F_prior_full = F_prior_base.copy()
F_prior_full[:10, :10] = F_prior_10

def cosmo_fisher_marg_nuis(F_full):
    return np.linalg.inv(np.linalg.inv(F_full)[:10, :10])

I_LCDMMnu = list(cosmoPar.ILCDMMnu)
I_LCDMMnuW0Wa = list(cosmoPar.ILCDMMnuW0Wa)
iMnu_LCDM = I_LCDMMnu.index(6)
iMnu_W0Wa = I_LCDMMnuW0Wa.index(6)

def sigma_mnu(F10, IPar, iMnu):
    return np.sqrt(np.linalg.inv(F10[np.ix_(IPar, IPar)])[iMnu, iMnu])

def run_point(nCut, blocks):
    keep = build_mask(nCut, **blocks)
    F_data = fisher_from_mask(keep)
    Fc = cosmo_fisher_marg_nuis(F_prior_full + F_data)
    s1 = sigma_mnu(Fc, I_LCDMMnu, iMnu_LCDM)
    s2 = sigma_mnu(Fc, I_LCDMMnuW0Wa, iMnu_W0Wa)
    return s1, s2, keep.sum()

COMBOS = [
    ('kg_gg',      dict(use_kk=False, use_kg=True,  use_ks=False,
                        use_gg=True,  use_gs=False, use_ss=False),
     r'$\kappa g + gg$ (no $\kappa\kappa$)'),
    ('5x2pt_nokk', dict(use_kk=False, use_kg=True,  use_ks=True,
                        use_gg=True,  use_gs=True,  use_ss=True),
     r'5$\times$2pt (no $\kappa\kappa$)'),
]

# kk alone reference (no nCut dependence)
s1, s2, nk = run_point(0, dict(use_kk=True, use_kg=False, use_ks=False,
                               use_gg=False, use_gs=False, use_ss=False))
print(f'kk alone: UL_LCDM={MNU_BASE+2*s1:.3f} UL_w0wa={MNU_BASE+2*s2:.3f} '
      f'R={s2/s1:.3f}', flush=True)
kk_alone = (s1, s2)

results = {key: [] for key, _, _ in COMBOS}
for nCut in range(NCUT_MAX + 1):
    z_cut = zBounds[nCut]
    for key, blocks, _ in COMBOS:
        s1, s2, nkept = run_point(nCut, blocks)
        results[key].append((nCut, z_cut, s1, s2))
        print(f'nCut={nCut} z_cut={z_cut:5.3f} {key:11s} kept={nkept:6d}  '
              f'UL_LCDM={MNU_BASE+2*s1:.3f} UL_w0wa={MNU_BASE+2*s2:.3f} '
              f'R={s2/s1:.3f}', flush=True)

np.savez(os.path.join(RES_DIR, f'lowz_cut_nokk_results_{SUFFIX}.npz'),
         zBounds=zBounds, kk_alone=np.array(kk_alone),
         **{key: np.array(v) for key, v in results.items()})

plt.rcParams.update({
    'font.size': 13, 'axes.labelsize': 14, 'xtick.labelsize': 12,
    'ytick.labelsize': 12, 'legend.fontsize': 11,
    'font.family': 'serif', 'mathtext.fontset': 'dejavuserif',
})
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
colors = {'kg_gg': '#2a9d8f', '5x2pt_nokk': '#e05a47'}
for key, _, label in COMBOS:
    arr = np.array(results[key])
    zc = arr[:, 1]
    u1 = MNU_BASE + 2 * arr[:, 2]
    u2 = MNU_BASE + 2 * arr[:, 3]
    R = arr[:, 3] / arr[:, 2]
    axes[0].plot(zc, u1, 'o-', color=colors[key], label=label)
    axes[0].plot(zc, u2, 's--', color=colors[key])
    axes[1].plot(zc, R, 'o-', color=colors[key], label=label)
axes[0].set_xlabel(r'$z_{\rm cut}$ (galaxy bins with $z < z_{\rm cut}$ removed)')
axes[0].set_ylabel(r'2-$\sigma$ upper limit on $\sum m_\nu$ [eV]')
axes[0].set_title(r'solid: $\Lambda$CDM, dashed: $w_0 w_a$')
axes[0].legend()
axes[1].set_xlabel(r'$z_{\rm cut}$ (galaxy bins with $z < z_{\rm cut}$ removed)')
axes[1].set_ylabel(r'$R = \sigma_{w_0 w_a} / \sigma_{\Lambda \rm CDM}$')
axes[1].axhline(1.0, color='gray', lw=0.8)
axes[1].legend()
for ax in axes:
    ax.grid(alpha=0.3, linewidth=0.5)
plt.tight_layout()
out_pdf = os.path.join(RES_DIR, f'lowz_cut_nokk_{SUFFIX}.pdf')
fig.savefig(out_pdf, bbox_inches='tight')
print(f'\nSaved {out_pdf}')
