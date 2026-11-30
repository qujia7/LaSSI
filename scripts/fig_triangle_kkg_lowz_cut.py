#!/usr/bin/env python3
"""Fisher triangle plots for the 3x2pt (kk, kg, gg) combo, to expose
the mechanism behind the low-z cut result. Four figures:

  1. LCDM+mnu:      full vs z<1 galaxy bins removed (nCut=6)
  2. w0wa+mnu:      full vs z<1 galaxy bins removed
  3. full sample:   LCDM vs w0wa (w0wa panels show w0wa-only contours)
  4. z<1 removed:   LCDM vs w0wa

All include the cmb_mnude_Alens chain prior (A_L marginalised) and
nuisance marginalisation, exactly as the bar plot / scan. Gaussian
(Fisher) 68/95% ellipses around the fiducial. Run on the head node.
Output PDFs to $MNU_DE_PLOT_DIR (default /home/jiaqu/mnu_de/plots).
"""
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
PLOT_DIR = os.environ.get('MNU_DE_PLOT_DIR', '/home/jiaqu/mnu_de/plots')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

from parameters_fisher import (CosmoParams, GalaxyBiasParams,
                               ShearMultBiasParams, PhotoZParams)

cache_name = 'lsst_kgs_nBins10_nL50_magbias_outliers0.1_mnu060'
nBins, nL = 10, 50
NCUT = 6   # bins 0-5 removed -> z < 1.04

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
F_prior_base = fullPar.fisher.copy()

derivs = np.genfromtxt(f'output/dDatadPar/dDatadPar_{cache_name}')
cov = np.load(f'output/cov/{cache_name}_cov.npy')
sizes = np.load(f'output/fisher/datavec_sizes_nBins{nBins}_nL{nL}.npy')
nKK, nKG, nKS, nGG, nGS, nSS, _nL = (int(x) for x in sizes)
lMaxMask = np.load(f'output/fisher/lMaxMask_nBins{nBins}_nL{nL}_mnu060.npy')

off_kg = nKK * nL
off_ks = off_kg + nKG * nL
off_gg = off_ks + nKS * nL
off_gs = off_gg + nGG * nL
off_ss = off_gs + nGS * nL
nData = off_ss + nSS * nL
gg_pairs = [(i, j) for i in range(nBins) for j in range(i, nBins)]

def kkg_fisher(nCut):
    keep = np.zeros(nData, dtype=bool)
    keep[:off_kg] = True
    for i in range(nCut, nBins):
        keep[off_kg + i*nL:off_kg + (i+1)*nL] = True
    for iS, (i, j) in enumerate(gg_pairs):
        if i >= nCut:
            keep[off_gg + iS*nL:off_gg + (iS+1)*nL] = True
    keep &= (lMaxMask == 0)
    idx = np.where(keep)[0]
    D = derivs[:, idx]
    return D @ np.linalg.solve(cov[np.ix_(idx, idx)], D.T)

F11 = np.genfromtxt(os.path.join(
    OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt'))
F_prior_10 = np.linalg.inv(np.linalg.inv(F11)[:10, :10])
F_prior_full = F_prior_base.copy()
F_prior_full[:10, :10] = F_prior_10

def cosmo_cov(F_data, IPar):
    """Marginalise nuisance, fix params outside IPar, return cov."""
    F10 = np.linalg.inv(np.linalg.inv(F_prior_full + F_data)[:10, :10])
    return np.linalg.inv(F10[np.ix_(IPar, IPar)])

I_LCDM = list(cosmoPar.ILCDMMnu)        # 0..6
I_W0WA = list(cosmoPar.ILCDMMnuW0Wa)    # 0..8

LABELS = [r'$\Omega_{\rm cdm}$', r'$\Omega_b$', r'$A_s/A_s^{\rm fid}$',
          r'$n_s$', r'$h$', r'$\tau$', r'$\sum m_\nu$ [eV]',
          r'$w_0$', r'$w_a$']
FID = cosmoPar.fiducial[:9]

F_full = kkg_fisher(0)
F_cut = kkg_fisher(NCUT)
print('Fishers built.', flush=True)

def add_ellipses(ax, mean, cov2, color, ls='-'):
    """68% and 95% Gaussian ellipses for a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(cov2)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for chi2 in (2.30, 6.18):
        w, h = 2*np.sqrt(chi2*vals[1]), 2*np.sqrt(chi2*vals[0])
        ax.add_patch(Ellipse(mean, w, h, angle=ang, facecolor='none',
                             edgecolor=color, ls=ls, lw=1.4,
                             alpha=0.9 if chi2 < 3 else 0.55))

def triangle(cases, IPlot, out_name, title):
    """cases: list of (cov, Ipar_of_cov, color, ls, label).
    IPlot: global param indices to show."""
    n = len(IPlot)
    fig, axes = plt.subplots(n, n, figsize=(2.1*n, 2.1*n))
    # plot ranges from the loosest case that contains each param
    lim = {}
    for gi in IPlot:
        s = 0.
        for c, I, *_ in cases:
            if gi in I:
                s = max(s, np.sqrt(c[I.index(gi), I.index(gi)]))
        lim[gi] = (FID[gi] - 3.2*s, FID[gi] + 3.2*s)
    for r in range(n):
        for cidx in range(n):
            ax = axes[r, cidx]
            if cidx > r:
                ax.axis('off')
                continue
            gi, gj = IPlot[cidx], IPlot[r]   # x=gi, y=gj
            if cidx == r:
                xx = np.linspace(*lim[gi], 300)
                for c, I, color, ls, _ in cases:
                    if gi not in I:
                        continue
                    s = np.sqrt(c[I.index(gi), I.index(gi)])
                    ax.plot(xx, np.exp(-0.5*((xx-FID[gi])/s)**2),
                            color=color, ls=ls, lw=1.4)
                ax.set_xlim(*lim[gi])
                ax.set_ylim(0, 1.1)
                ax.set_yticks([])
            else:
                for c, I, color, ls, _ in cases:
                    if gi not in I or gj not in I:
                        continue
                    ii, jj = I.index(gi), I.index(gj)
                    c2 = np.array([[c[ii, ii], c[ii, jj]],
                                   [c[jj, ii], c[jj, jj]]])
                    add_ellipses(ax, (FID[gi], FID[gj]), c2, color, ls)
                ax.set_xlim(*lim[gi])
                ax.set_ylim(*lim[gj])
            if r == n-1:
                ax.set_xlabel(LABELS[gi], fontsize=12)
                ax.tick_params(axis='x', labelsize=7, rotation=45)
            else:
                ax.set_xticklabels([])
            if cidx == 0 and r > 0:
                ax.set_ylabel(LABELS[gj], fontsize=12)
                ax.tick_params(axis='y', labelsize=7)
            else:
                ax.set_yticklabels([])
    handles = [Line2D([], [], color=color, ls=ls, label=label)
               for _, _, color, ls, label in cases]
    fig.legend(handles=handles, loc='upper right', fontsize=13,
               bbox_to_anchor=(0.98, 0.98))
    fig.suptitle(title, fontsize=14, x=0.45, y=0.995)
    fig.subplots_adjust(hspace=0.06, wspace=0.06, top=0.95)
    path = os.path.join(PLOT_DIR, out_name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print('Saved', path, flush=True)

CUT_LABEL = r'$z<1$ g-bins removed'

# covariances
cL_full = cosmo_cov(F_full, I_LCDM)
cL_cut = cosmo_cov(F_cut, I_LCDM)
cW_full = cosmo_cov(F_full, I_W0WA)
cW_cut = cosmo_cov(F_cut, I_W0WA)

for name, c, I in [('LCDM full', cL_full, I_LCDM),
                   ('LCDM cut', cL_cut, I_LCDM),
                   ('w0wa full', cW_full, I_W0WA),
                   ('w0wa cut', cW_cut, I_W0WA)]:
    print(f'{name:10s} sigma(mnu) = {np.sqrt(c[I.index(6), I.index(6)]):.4f}')

triangle([(cL_full, I_LCDM, '#3e63d6', '-', 'full sample'),
          (cL_cut, I_LCDM, '#e05a47', '--', CUT_LABEL)],
         I_LCDM, 'triangle_kkg_lcdm_zcut.pdf',
         r'3$\times$2pt ($\kappa\kappa,\kappa g, gg$) + CMB + $A_L$: $\Lambda$CDM$+\sum m_\nu$')

triangle([(cW_full, I_W0WA, '#3e63d6', '-', 'full sample'),
          (cW_cut, I_W0WA, '#e05a47', '--', CUT_LABEL)],
         I_W0WA, 'triangle_kkg_w0wa_zcut.pdf',
         r'3$\times$2pt ($\kappa\kappa,\kappa g, gg$) + CMB + $A_L$: $w_0 w_a+\sum m_\nu$')

triangle([(cL_full, I_LCDM, '#3e63d6', '-', r'$\Lambda$CDM'),
          (cW_full, I_W0WA, '#9b2226', '-', r'$w_0 w_a$')],
         I_W0WA, 'triangle_kkg_full_lcdm_vs_w0wa.pdf',
         r'3$\times$2pt ($\kappa\kappa,\kappa g, gg$) + CMB + $A_L$: full sample')

triangle([(cL_cut, I_LCDM, '#3e63d6', '-', r'$\Lambda$CDM'),
          (cW_cut, I_W0WA, '#9b2226', '-', r'$w_0 w_a$')],
         I_W0WA, 'triangle_kkg_zcut_lcdm_vs_w0wa.pdf',
         r'3$\times$2pt ($\kappa\kappa,\kappa g, gg$) + CMB + $A_L$: ' + CUT_LABEL)

# correlation matrices for the mechanism summary
def corr(c):
    s = np.sqrt(np.diag(c))
    return c / np.outer(s, s)

np.set_printoptions(precision=2, suppress=True, linewidth=200)
print('\nr(mnu, X) rows [Ocdm Ob As ns h tau mnu w0 wa]:')
for name, c, I in [('LCDM full', cL_full, I_LCDM),
                   ('LCDM cut', cL_cut, I_LCDM),
                   ('w0wa full', cW_full, I_W0WA),
                   ('w0wa cut', cW_cut, I_W0WA)]:
    print(f'{name:10s}', corr(c)[I.index(6)])
print('\nw0wa full sigmas:', np.sqrt(np.diag(cW_full)))
print('w0wa cut  sigmas:', np.sqrt(np.diag(cW_cut)))
print('LCDM full sigmas:', np.sqrt(np.diag(cL_full)))
print('LCDM cut  sigmas:', np.sqrt(np.diag(cL_cut)))
