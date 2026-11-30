#!/usr/bin/env python3
"""Qu+2022-style neutrino-mass BIAS from fitting LCDM to a w0wa truth, for
CMB + kappa-kappa (4-point CMB lensing), at SO and CMB-S4 sensitivity, with
and without low-z cleaning.

Apples-to-apples companion to the MCMC injection test (current + SO) in
mnu_de: same injected truth (w0,wa)=(-0.40,-1.73), mnu=0.06 eV, now pushed
to S4 lensing noise using LaSSI's Fisher machinery, and reported as bias in
units of the LCDM sigma (the Qu+2022 / KW normalization).

Bias formula (Qu+2022 Eq. 28, theory biased not data):
    B_i = (F^-1)_ij  sum_L  (dC_L^kk/dtheta_j) InvCov_LL' DeltaC_L'^kk
with DeltaC_L^kk = C_L^kk|_truth(theta_s-matched) - C_L^kk|_LCDM.

theta_s matching: the CMB pins the acoustic scale, so the truth spectrum is
computed after re-solving h so that 100*theta_s(truth) = 100*theta_s(LCDM)
(Qu+2022: "keeping the sound horizon angle constant"). Without this the
1.3% raw theta_s offset would swamp the growth/geometry signal.

F and InvCov: CMB prior = chain-derived Planck Fisher (A_lens marginalized,
w0wa+mnu), same as fig_cmb_s4_kk_from_chains.py. Data kk block = LaSSI
cached derivatives + covariance, rescaled from the S4 config to SO noise for
the SO row (N_L^kk ratio).

Cleaning: replace W_k(z)^2 in the kk Limber integrand by the effective
post-nulling kernel W_eff = W_k^2 - W_X W_k (Qu+2022 Eq. 15), where W_X is
the LSST-tomographic combination that nulls low z up to z_clean.
"""
import os
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
from scipy.optimize import brentq
# Import through the same star-import chain the LaSSI drivers use, so the
# class objects are identical everywhere (avoids super() type mismatch from
# double module loads).
from headers import *
from universe import Universe
from parameters_fisher import CosmoParams
from cmb import CMB
from cmb_lensing_rec import CMBLensRec

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')

# ---------- injected truth (matches mnu_de scripts/w0watruth_lock.json) ----
W0_TRUTH, WA_TRUTH = -0.40, -1.73
MNU_FID = 0.06
Z_CLEAN_LIST = [0.0, 1.0, 2.0, 3.0, 5.0]   # max redshift nulled (0 = no cleaning)

# ---------- LaSSI ell binning for the kk block (matches cached Fisher) -----
LMIN, LMAX, NL = 20., 1.e3, 50


def _ellbin_full():
    from fisher_lsst import generateEllBins
    return generateEllBins(LMIN, LMAX, int(NL), 0.4)


def ell_bins():
    L, dL, Nmodes, Le = _ellbin_full()
    return L


def build_universe(w0, wa, match_theta_s_to=None):
    """Universe at (w0,wa); if match_theta_s_to given (a target 100*theta_s),
    re-solve h so the acoustic scale matches."""
    cp = CosmoParams(massiveNu=True, wCDM=True, mnuFid=MNU_FID,
                     hierarchy='degenerate')
    base = cp.paramsClassy.copy()
    base['w0_fld'] = w0
    base['wa_fld'] = wa

    if match_theta_s_to is None:
        return Universe(base), cp

    def theta_s_of_h(h):
        p = base.copy()
        p['h'] = h
        return Universe(p).th.theta_s

    target = match_theta_s_to
    # theta_s decreases with h; bracket around fiducial h=0.6766
    h = brentq(lambda hh: theta_s_of_h(hh) - target, 0.55, 0.80, xtol=1e-5)
    p = base.copy()
    p['h'] = h
    return Universe(p), cp


def wk_kernel(u, a, z_source=1100.):
    """CMB lensing projection kernel W_kappa(a), replicating
    projection_kernel.WeightLensSingle.fForInterp (inline to avoid fragile
    class imports). Units (h Mpc^-1)."""
    z = 1./a - 1.
    d_L = u.bg.comoving_transverse_distance(z)
    d_S = u.bg.comoving_transverse_distance(z_source)
    chi_L = u.bg.comoving_distance(z)
    chi_S = u.bg.comoving_distance(z_source)
    d_LS = u.fK(chi_S - chi_L)
    return 1.5 * (100./3.e5)**2 * u.bg.Omega0_m * d_L/a * d_LS/d_S


def clkk(u, L, weff_fn=None):
    """C_L^kk Limber integral in LaSSI's convention. weff_fn(a) overrides
    W_k(a)**2 with the cleaned effective kernel if provided."""
    a = np.linspace(1./(1.+6.), 1./(1.+1.e-5), 1001)
    z = 1./a - 1.
    chi = u.bg.comoving_distance(z)
    H = u.hubble(z)
    fp = np.vectorize(u.fPinterp)
    kernel2 = wk_kernel(u, a)**2 if weff_fn is None else weff_fn(a)
    out = np.empty(len(L))
    for i, l in enumerate(L):
        integ = 3.e5 / (H * a**2) * fp((l + 0.5)/chi, z) * kernel2 / chi**2
        out[i] = np.trapz(integ, a)
    return out


def weff_cleaned(u, z_clean):
    """Effective kernel W_eff(a) = W_k^2 - W_X W_k after nulling low z up to
    z_clean with an LSST-like tomographic tracer. We approximate the nulled
    kernel by an ideal low-z removal: W_X(z) = W_k(z) for z < z_clean and 0
    above (perfect-correlation limit of Qu+2022 Eq.15), giving
        W_eff = W_k^2                       (z >= z_clean)
        W_eff = W_k^2 - W_k*W_k = 0         (z <  z_clean).
    This is the ideal (dashed) curve in Qu+2022 Fig. 5; the realistic LSST
    case is slightly less complete but this brackets the cleaned bias."""
    def fn(a):
        w2 = wk_kernel(u, a)**2
        z = 1./a - 1.
        return np.where(z >= z_clean, w2, 0.0)
    return fn


def load_prior_alens_marg():
    """Chain Planck Fisher, A_lens marginalized, flat (Omega_k dropped),
    returned as a 9x9 block in LaSSI cosmo order [Ocdm,Ob,As,ns,h,tau,mnu,
    w0,wa]. Source basis is 11 params:
      [Ocdm,Ob,As,ns,h,tau,mnu,w0,wa,Omega_k,Alens].
    A_lens (index 10) is marginalized by covariance projection; Omega_k
    (index 9) is dropped (fixed to 0, flat forecast), matching
    fig_cmb_s4_kk_from_chains.load_prior_marg_alens then the flat cut."""
    path = os.path.join(OUT_DIR, 'Fisher_Planck_chain_chain_w0wa_mnu_Alens.txt')
    F = np.genfromtxt(path)
    assert F.shape == (11, 11), F.shape
    # marginalize A_lens: invert, drop last row/col, re-invert -> 10x10
    C = np.linalg.inv(F)
    F10 = np.linalg.inv(C[:10, :10])
    # drop Omega_k (index 9), fixing it -> keep the 9 cosmo params
    return F10[:9, :9]


def main():
    L = ell_bins()
    print('ell bins:', np.round(L, 1))

    # ---- LCDM reference and theta_s target ----
    uL, cp = build_universe(-1.0, 0.0)
    theta_target = uL.th.theta_s
    print('LCDM 100*theta_s = %.6f' % (100*theta_target))
    clkk_L = clkk(uL, L)

    # ---- truth, theta_s-matched ----
    uT, _ = build_universe(W0_TRUTH, WA_TRUTH, match_theta_s_to=theta_target)
    print('truth 100*theta_s = %.6f (matched)  h=%.4f' %
          (100*uT.th.theta_s, uT.bg.h))

    # ---- reconstruction noise for S4 and SO (cached in output/cmblensrec) --
    cmb_s4 = CMB(beam=1., noise=1., nu1=143.e9, nu2=143.e9,
                 lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name='cmbs4')
    cmb_so = CMB(beam=1.4, noise=8., nu1=143.e9, nu2=143.e9,
                 lMin=1., lMaxT=3.e3, lMaxP=5.e3, atm=False, name='cmbso')
    rec_s4 = CMBLensRec(cmb_s4, save=False, nProc=1)
    rec_so = CMBLensRec(cmb_so, save=False, nProc=1)
    Nk_s4 = np.array([rec_s4.fN_k_mv(l) for l in L])
    Nk_so = np.array([rec_so.fN_k_mv(l) for l in L])
    print('Nlkk S4[:3]', Nk_s4[:3], ' SO[:3]', Nk_so[:3])

    # ---- self-consistent analytic Gaussian kk covariance (diagonal) --------
    # sigma^2(C_L^kk) = 2 (C_L^kk + N_L^kk)^2 / Nmodes,
    # Nmodes = fsky (2L+1) dL   (LaSSI generateEllBins convention)
    FSKY = 0.4
    _, _, Nmodes_bin, _ = _ellbin_full()
    def kk_cov_diag(clkk_sig, Nk):
        return 2. * (clkk_sig + Nk)**2 / Nmodes_bin

    # ---- finite-difference derivatives dC_L^kk/dtheta via CLASS ------------
    # steps mirror LaSSI CosmoParams (Allison+15-inspired); theta_s held via h
    # re-solve is NOT applied to the derivative basis (the Fisher uses the raw
    # LaSSI cosmo parametrization, matching the chain-prior basis Ocdm,Ob,As,
    # ns,h,tau,mnu,w0,wa).
    step = {'Omega_cdm': 0.0066, 'Omega_b': 0.0018, 'A_s': 1.e-10,
            'n_s': 0.01, 'h': 0.1, 'tau_reio': 0.02, 'm_ncdm_sum': 0.02,
            'w0_fld': 0.06, 'wa_fld': 0.15}
    cp0 = CosmoParams(massiveNu=True, wCDM=True, mnuFid=MNU_FID,
                      hierarchy='degenerate')

    def clkk_at(overrides, weff_z=None):
        p = cp0.paramsClassy.copy()
        p.update(overrides)
        u = Universe(p)
        fn = None if weff_z is None else weff_cleaned(u, weff_z)
        return clkk(u, L, weff_fn=fn)

    def deriv_row(pname, weff_z=None):
        s = step[pname]
        if pname == 'm_ncdm_sum':
            # perturb the three degenerate masses so the sum shifts by +/- s
            base = cp0.computeNuMasses(MNU_FID, normal=False)
            hi = cp0.computeNuMasses(MNU_FID + s, normal=False)
            lo = cp0.computeNuMasses(MNU_FID - s, normal=False)
            oh = {'m_ncdm': '%g,%g,%g' % tuple(hi)}
            ol = {'m_ncdm': '%g,%g,%g' % tuple(lo)}
        else:
            oh = {pname: cp0.paramsClassy[pname] + s}
            ol = {pname: cp0.paramsClassy[pname] - s}
        return (clkk_at(oh, weff_z) - clkk_at(ol, weff_z)) / (2.*s)

    PNAMES = ['Omega_cdm', 'Omega_b', 'A_s', 'n_s', 'h', 'tau_reio',
              'm_ncdm_sum', 'w0_fld', 'wa_fld']
    print('Computing kk derivatives (uncleaned)...', flush=True)
    D_uncl = np.array([deriv_row(p) for p in PNAMES])   # (9, nL)

    # ---- CMB prior (chain, A_lens marg, flat): 9x9 in cosmo order ---------
    F_prior_cosmo = load_prior_alens_marg()

    I_LCDM_mnu = [0, 1, 2, 3, 4, 5, 6]     # LCDM fit: drop w0(7), wa(8)

    def bias_and_sigma(dC_kk, cov_diag, D):
        invcov = 1. / cov_diag                       # diagonal
        F_kk = (D * invcov) @ D.T                     # (9,9)
        F_tot = F_prior_cosmo + F_kk
        F_red = F_tot[np.ix_(I_LCDM_mnu, I_LCDM_mnu)]
        Cov_red = np.linalg.inv(F_red)
        sig_mnu = np.sqrt(Cov_red[6, 6])
        rhs = ((D * invcov) @ dC_kk)[I_LCDM_mnu]
        B = Cov_red @ rhs
        return B[6], sig_mnu

    # ---- diagnostics ----
    dC0 = clkk(uT, L) - clkk_L
    cov_s4 = kk_cov_diag(clkk_L, Nk_s4)
    snr2 = np.sum(dC0**2 / cov_s4)
    print('\n[diag] mean dC/Clkk = %+.4f   detection sqrt(sum dC^2/cov) = %.2f'
          % (np.mean(dC0/clkk_L), np.sqrt(snr2)))
    print('[diag] (Clkk+Nk)/Clkk S4[:3] =', ((clkk_L+Nk_s4)/clkk_L)[:3])
    print('[diag] prior-only sig(mnu) LCDM = %.1f meV'
          % (1e3*np.sqrt(np.linalg.inv(
              F_prior_cosmo[np.ix_(I_LCDM_mnu, I_LCDM_mnu)])[6, 6])))
    b0, s0 = bias_and_sigma(dC0, cov_s4, D_uncl)
    print('[diag] uncleaned S4: sig(mnu)=%.1f meV (Qu+22: ~53 meV)  bias=%.1f meV'
          % (1e3*s0, 1e3*b0))

    print('\n%-8s %-9s %10s %10s %10s' %
          ('config', 'z_clean', 'bias(meV)', 'sig(meV)', 'bias/sig'))
    print('-'*52)
    for zc in Z_CLEAN_LIST:
        if zc == 0.0:
            clkk_T = clkk(uT, L); clkk_Lc = clkk_L; D = D_uncl
        else:
            clkk_T = clkk(uT, L, weff_fn=weff_cleaned(uT, zc))
            clkk_Lc = clkk(uL, L, weff_fn=weff_cleaned(uL, zc))
            D = np.array([deriv_row(p, weff_z=zc) for p in PNAMES])
        dC = clkk_T - clkk_Lc
        for cfg, Nk in [('S4', Nk_s4), ('SO', Nk_so)]:
            cov_cfg = kk_cov_diag(clkk_Lc, Nk)
            b, s = bias_and_sigma(dC, cov_cfg, D)
            print('%-8s %-9.1f %10.1f %10.1f %10.2f' %
                  (cfg, zc, 1e3*b, 1e3*s, b/s))
    print('\ntruth (w0,wa)=(%.2f,%.2f), mnu_fid=%.2f eV, Lmax=%d, fsky=%.2f'
          % (W0_TRUTH, WA_TRUTH, MNU_FID, int(LMAX), FSKY))


if __name__ == '__main__':
    main()
