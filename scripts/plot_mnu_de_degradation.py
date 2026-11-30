#!/usr/bin/env python3
"""Compare Mnu constraints: LCDM+Mnu vs w0waCDM+Mnu
for LSST alone, CMB lensing alone, and LSST+CMB lensing.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from headers import *
from cmb import *
from cmb_lensing_rec import *
from fisher_lsst import *

# --- Load cached Fisher (save=False) ---
nBins = 10; nL = 50; fsky = 0.35; nProc = 4
cosmoPar = CosmoParams(massiveNu=True, wCDM=True, curvature=True,
                       PlanckPrior=True, derivStepSize=1.)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)

cmb = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9,
          lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name="cmbs4")
cmbLensRec = CMBLensRec(cmb, save=False, nProc=nProc)
fNk = cmbLensRec.fN_k_mv

fish = FisherLsst(cosmoPar, galaxyBiasPar, shearMultBiasPar, photoZPar,
                  nBins=nBins, nL=nL, fsky=fsky, fNk=fNk,
                  magBias=True, nProc=nProc, save=False)

# --- Compute kk-only Fisher from scratch ---
# Mask everything except kk (first nKK*nL elements)
kkOnlyMask = np.ones(fish.nData)
kkOnlyMask[:fish.nKK * fish.nL] = 0  # keep only kk
fisherDataKK = fish.generateFisher(mask=fish.lMaxMask + kkOnlyMask)
print("Computed kk-only Fisher matrix")

# --- Build combined Fishers: Planck prior + data ---
fisherLSST = fish.fullPar.fisher + fish.fisherDataGs          # Planck + LSST (gg,gs,ss)
fisherCMB = fish.fullPar.fisher + fisherDataKK                 # Planck + CMB lensing (kk)
fisherLSST_CMB = fish.fullPar.fisher + fish.fisherDataGks      # Planck + all (gks)

def get_marginalized_invFisher(fullPar, fisher, ICosmoPar):
    """Fix unwanted cosmo params, marginalize over nuisance, return inv Fisher."""
    par = fullPar.copy()
    par.fisher = fisher.copy()
    I = list(ICosmoPar) + list(range(cosmoPar.nPar, fullPar.nPar))
    par = par.extractParams(I, marg=False)
    par = par.extractParams(list(range(len(ICosmoPar))), marg=True)
    return np.linalg.inv(par.fisher)

# --- Print summary table ---
print("\n" + "="*65)
print(f"{'Dataset':<30} {'LCDM+Mnu':>12} {'w0waCDM+Mnu':>12} {'Ratio':>8}")
print("="*65)
for name, fisher in [("LSST", fisherLSST),
                     ("CMB lensing (kk)", fisherCMB),
                     ("LSST + CMB lensing", fisherLSST_CMB)]:
    invF_lcdm = get_marginalized_invFisher(fish.fullPar, fisher, cosmoPar.ILCDMMnu)
    invF_w0wa = get_marginalized_invFisher(fish.fullPar, fisher, cosmoPar.ILCDMMnuW0Wa)
    s_lcdm = np.sqrt(invF_lcdm[6, 6])
    s_w0wa = np.sqrt(invF_w0wa[6, 6])
    print(f"{name:<30} {s_lcdm:>10.4f} eV {s_w0wa:>10.4f} eV {s_w0wa/s_lcdm:>7.2f}x")
print("="*65)

# --- Helper: make corner plot with sigma(Mnu) in legend ---
par_9 = fish.fullPar.copy()
par_9 = par_9.extractParams(list(cosmoPar.ILCDMMnuW0Wa), marg=False)

def make_corner(fisher, label, color_w0wa, color_lcdm, filename):
    invF_lcdm = get_marginalized_invFisher(fish.fullPar, fisher, cosmoPar.ILCDMMnu)
    invF_w0wa = get_marginalized_invFisher(fish.fullPar, fisher, cosmoPar.ILCDMMnuW0Wa)
    s_lcdm = np.sqrt(invF_lcdm[6, 6])
    s_w0wa = np.sqrt(invF_w0wa[6, 6])
    ratio = s_w0wa / s_lcdm
    # Embed LCDM into 9-param grid
    invF_lcdm_9 = np.zeros((9, 9))
    invF_lcdm_9[:7, :7] = invF_lcdm
    invFishers = np.array([invF_w0wa, invF_lcdm_9])
    par_9.plotContours(par=par_9, invFishers=invFishers, lim=4.,
                       colors=[color_w0wa, color_lcdm],
                       fisherNames=[
                           label + r': $w_0 w_a$CDM + $M_\nu$, $\sigma(M_\nu)=$' + f'{s_w0wa*1e3:.1f} meV',
                           label + r': $\Lambda$CDM + $M_\nu$, $\sigma(M_\nu)=$' + f'{s_lcdm*1e3:.1f} meV (${ratio:.1f}\\times$ tighter)',
                       ],
                       path=fish.figurePath + "/" + filename)
    print(f"Saved {fish.figurePath}/{filename}")

make_corner(fisherLSST, "LSST", "darkorange", "green",
            "mnu_de_degradation_lsst.pdf")
make_corner(fisherCMB, "CMB lensing", "darkorange", "royalblue",
            "mnu_de_degradation_cmblens.pdf")
make_corner(fisherLSST_CMB, "LSST+CMBlens", "darkorange", "purple",
            "mnu_de_degradation_lsst_cmblens.pdf")
