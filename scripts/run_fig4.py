#!/usr/bin/env python3
"""Reproduce Fig. 4 of Schaan, Ferraro & Seljak (2021), arXiv:2007.12795.

Baseline w0waCDM constraints: LSST 3x2pt + Planck prior + CMB S4 lensing.
Generates contour plots for LCDM, LCDM+w0, LCDM+w0+wa, LCDM+mnu, LCDM+curv
parameter subspaces, each showing Planck / LSST / LSST+CMB-lensing.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from headers import *
from cmb import *
from cmb_lensing_rec import *
from fisher_lsst import *

# --- Configuration matching paper ---
nBins = 10
nL = 50
fsky = 0.35
massiveNu = True
wCDM = True
curvature = True
PlanckPrior = True
magBias = True
nProc = 4

# --- Parameter classes ---
cosmoPar = CosmoParams(massiveNu=massiveNu, wCDM=wCDM, curvature=curvature,
                       PlanckPrior=PlanckPrior, derivStepSize=1.)
galaxyBiasPar = GalaxyBiasParams(nBins=nBins, derivStepSize=1.)
shearMultBiasPar = ShearMultBiasParams(nBins=nBins, derivStepSize=1.)
photoZPar = PhotoZParams(nBins=nBins, outliers=0.1, derivStepSize=1.)

# --- CMB S4 lensing noise (save=False loads from cache if available) ---
cmb = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9,
          lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name="cmbs4")
cmbLensRec = CMBLensRec(cmb, save=False, nProc=nProc)
fNk = cmbLensRec.fN_k_mv

# --- Fisher calculation (save=False loads from cache if available) ---
fish = FisherLsst(cosmoPar, galaxyBiasPar, shearMultBiasPar, photoZPar,
                  nBins=nBins, nL=nL, fsky=fsky, fNk=fNk,
                  magBias=magBias, nProc=nProc, save=False)

# --- Plot Fig. 4: w0waCDM contours ---
# Three Fisher matrices: Planck-only, +LSST 3x2pt, +CMB lensing cross
fishers = np.array([fish.fullPar.fisher,
                    fish.fullPar.fisher + fish.fisherDataGs,
                    fish.fullPar.fisher + fish.fisherDataGks])
fisherNames = ['Planck', 'LSST', 'LSST + CMB lensing']
colors = ['r', 'g', 'b']

for label, IPar in [('lcdm',      cosmoPar.ILCDM),
                    ('lcdmw0',    cosmoPar.ILCDMW0),
                    ('lcdmw0wa',  cosmoPar.ILCDMW0Wa),
                    ('lcdmmnu',   cosmoPar.ILCDMMnu),
                    ('lcdmcurv',  cosmoPar.ILCDMCurv)]:
    path = fish.figurePath + "/contours_" + label + ".pdf"
    fish.plotCosmoContours(IPar, fishers, fisherNames=fisherNames,
                           colors=colors, path=path)
    print("Saved " + path)

print("Done. Check ./figures/ for output.")
