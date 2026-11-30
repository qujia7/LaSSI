#!/usr/bin/env python3
"""Reproduce LaSSI's stored Planck Fisher prior
(input/parameters/Fisher_Planck_TT_TE_EE_lowP.txt) from scratch using CAMB,
following the recipe in Schaan, Ferraro & Seljak (2021), Sec. 2.1.6:

  "a CMB-only Fisher forecast which reproduces the 2018 parameter results.
   To include the off-diagonal parameter correlations in the prior, we
   calculate a Fisher matrix including all 6 Planck frequency channels with
   their respective sensitivities and we assume Gaussian beams for
   simplicity. We use both temperature and polarization information, with
   l_max = 2500 for both ... We additionally set l_min = 6 in polarization
   only, in order to reproduce the constraint sigma(tau) ~ 0.007."

10 parameters (matching the stored file header, Alens NOT varied):
  [Omega_cdm, Omega_b, A_s_ratio, n_s, h, tau_reio, m_nu, w_0, w_a, Omega_k]

Output: $LASSI_FISHER_OUT/Fisher_Planck_CAMB.txt (10x10)
"""

import os, sys
import numpy as np
import camb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

OUT_DIR = os.environ.get('LASSI_FISHER_OUT', '/scratch/jiaqu/lassi_fisher')
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Parameter spec --------------------------------------------------------
# We compute the Fisher in the *physical-density* basis internally
# (omega_cdm_h2, omega_b_h2, h, ...) where these parameters are
# quasi-orthogonal for CMB, then Jacobian-transform into the
# (Omega_cdm, Omega_b, h, ...) basis that matches the stored LaSSI file.
PAR_NAMES = ['Omega_cdm', 'Omega_b', 'A_s_ratio', 'n_s', 'h', 'tau_reio',
             'm_nu', 'w_0', 'w_a', 'Omega_k']
PAR_NAMES_PHYS = ['omega_cdm_h2', 'omega_b_h2', 'A_s_ratio', 'n_s', 'h',
                  'tau_reio', 'm_nu', 'w_0', 'w_a', 'Omega_k']
# Fiducials in the (Omega_cdm, Omega_b, h, ...) basis, matching LaSSI.
FIDUCIAL = np.array([0.26, 0.049, 1.0, 0.9665, 0.6766, 0.0561,
                     0.1001, -1.0, 0.0, 0.0])
# Fiducials in physical-density basis: omch2 = Omega_cdm * h^2 etc.
_h_fid = FIDUCIAL[4]
FIDUCIAL_PHYS = FIDUCIAL.copy()
FIDUCIAL_PHYS[0] = FIDUCIAL[0] * _h_fid**2   # omch2
FIDUCIAL_PHYS[1] = FIDUCIAL[1] * _h_fid**2   # ombh2

# Step sizes for the physical-basis Fisher. omch2 / ombh2 use ~Planck
# precision scale; distance-degeneracy params (h, w_0, w_a, Omega_k, m_nu)
# use small steps to preserve the local near-singular degeneracy.
STEPS_PHYS = np.array([
    0.001,               # omega_cdm_h2   (~ Planck precision)
    0.0001,              # omega_b_h2     (~ Planck precision)
    1e-10 / 2.105e-9,    # A_s_ratio      (LaSSI default)
    0.01,                # n_s            (LaSSI default)
    0.005,               # h              (small - distance degeneracy)
    0.02,                # tau_reio       (LaSSI default)
    0.005,               # m_nu
    0.005,               # w_0
    0.02,                # w_a
    0.003,               # Omega_k
])
A_S_FID = 2.105e-9

# ---- Planck channels: (freq_GHz, beam_fwhm_arcmin, noise_T, noise_P) ------
# Published Planck 2018 HFI sensitivities (muK_CMB-arcmin). For 545/857 there
# is no polarization and T sensitivity in muK_CMB units is enormous (HFI
# channels are primarily for foregrounds). Setting noise_P = None disables
# the channel in polarization. Setting a huge noise_T value makes the channel
# effectively irrelevant in temperature for cosmology, while still being
# formally "included" as the paper states.
CHANNELS = [
    # freq, beam (arcmin), noise_T (uK-arcmin), noise_P (uK-arcmin or None)
    (100.0, 9.66,    77.4,    117.6),
    (143.0, 7.22,    33.0,     70.2),
    (217.0, 4.90,    46.8,    105.0),
    (353.0, 4.92,   153.6,    438.6),
    (545.0, 4.67,  1.0e3,     None),
    (857.0, 4.22,  1.0e5,     None),
]

# ---- Ell ranges ------------------------------------------------------------
FSKY = 0.7
LMIN_T = 2       # TT from ell=2
LMIN_P = 6       # EE,TE from ell=6 (paper recipe for lowP sigma(tau)~0.007)
LMAX = 2500
CAMB_LMAX = LMAX + 500

# TT-only block (ell=2..5) + full 3-channel block (ell=6..2500)
ELLS_T_ONLY = np.arange(LMIN_T, LMIN_P)          # 2..5
ELLS_FULL   = np.arange(LMIN_P, LMAX + 1)        # 6..2500


# ---- Combined multi-frequency noise curves -------------------------------
def _beam_noise_cl(l, beam_arcmin, noise_uK_arcmin):
    """Gaussian-beam white-noise Cl in muK^2*sr for a single channel."""
    fwhm_rad = beam_arcmin * (np.pi / 180.) / 60.
    sensitivity = noise_uK_arcmin * (np.pi / 180.) / 60.  # muK*rad
    return sensitivity**2 * np.exp(l * (l + 1) * fwhm_rad**2 / (8.0 * np.log(2.0)))


def N_T_combined(ells):
    inv = np.zeros_like(ells, dtype=float)
    for _, beam, nT, _ in CHANNELS:
        inv += 1.0 / _beam_noise_cl(ells, beam, nT)
    return 1.0 / inv


def N_P_combined(ells):
    inv = np.zeros_like(ells, dtype=float)
    for _, beam, _, nP in CHANNELS:
        if nP is None:
            continue
        inv += 1.0 / _beam_noise_cl(ells, beam, nP)
    return 1.0 / inv


NTT_TONLY = N_T_combined(ELLS_T_ONLY.astype(float))
NTT_FULL = N_T_combined(ELLS_FULL.astype(float))
NEE_FULL = N_P_combined(ELLS_FULL.astype(float))

print(f'Multi-freq combined noise (at ell=100):  '
      f'N_TT={N_T_combined(np.array([100.]))[0]:.3e}  '
      f'N_EE={N_P_combined(np.array([100.]))[0]:.3e}')
print(f'Multi-freq combined noise (at ell=1500): '
      f'N_TT={N_T_combined(np.array([1500.]))[0]:.3e}  '
      f'N_EE={N_P_combined(np.array([1500.]))[0]:.3e}')


# ---- CAMB signal Cl ---------------------------------------------------------
def run_camb(par_phys_vec):
    """Physical-density basis: par = [omch2, ombh2, A_s_ratio, n_s, h,
    tau, mnu, w0, wa, omk]. When h is varied, omch2/ombh2 are kept fixed
    (so Omega_cdm/Omega_b move with 1/h^2).
    """
    omch2, ombh2, A_s_ratio, n_s, h, tau, mnu, w0, wa, omk = par_phys_vec
    H0 = h * 100.
    A_s = A_s_ratio * A_S_FID

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, mnu=mnu,
                       omk=omk, tau=tau)
    pars.InitPower.set_params(As=A_s, ns=n_s)
    pars.set_dark_energy(w=w0, wa=wa, dark_energy_model='ppf')
    pars.set_for_lmax(CAMB_LMAX, lens_potential_accuracy=1)

    results = camb.get_results(pars)
    powers = results.get_cmb_power_spectra(pars, CMB_unit='muK',
                                           raw_cl=True,
                                           spectra=['lensed_scalar'])
    cl = powers['lensed_scalar']
    return cl[:, 0], cl[:, 1], cl[:, 3]   # TT, EE, TE


def build_cov_3ch(TT_obs, EE_obs, TE_obs, ells):
    nL = len(ells)
    cov = np.zeros((nL, 3, 3))
    prefac = 1.0 / ((2.0 * ells + 1.0) * FSKY)
    cov[:, 0, 0] = 2.0 * TT_obs**2 * prefac
    cov[:, 1, 1] = 2.0 * EE_obs**2 * prefac
    cov[:, 2, 2] = (TT_obs * EE_obs + TE_obs**2) * prefac
    cov[:, 0, 1] = cov[:, 1, 0] = 2.0 * TE_obs**2 * prefac
    cov[:, 0, 2] = cov[:, 2, 0] = 2.0 * TT_obs * TE_obs * prefac
    cov[:, 1, 2] = cov[:, 2, 1] = 2.0 * EE_obs * TE_obs * prefac
    return cov


def compute_fisher_phys():
    """Fisher in physical-density basis PAR_NAMES_PHYS."""
    print('Running fiducial CAMB (physical-density basis)...', flush=True)
    TT_f, EE_f, TE_f = run_camb(FIDUCIAL_PHYS)

    TT_obs_A = TT_f[ELLS_T_ONLY] + NTT_TONLY
    varA = 2.0 * TT_obs_A**2 / ((2.0 * ELLS_T_ONLY + 1.0) * FSKY)

    TT_obs_B = TT_f[ELLS_FULL] + NTT_FULL
    EE_obs_B = EE_f[ELLS_FULL] + NEE_FULL
    TE_obs_B = TE_f[ELLS_FULL]
    covB = build_cov_3ch(TT_obs_B, EE_obs_B, TE_obs_B, ELLS_FULL)
    covB_inv = np.linalg.inv(covB)

    nPar = len(PAR_NAMES_PHYS)
    nLA = len(ELLS_T_ONLY)
    nLB = len(ELLS_FULL)
    derivsA = np.zeros((nPar, nLA))
    derivsB = np.zeros((nPar, 3, nLB))

    for i, name in enumerate(PAR_NAMES_PHYS):
        print(f'Derivative {i+1:2d}/{nPar}: {name} '
              f'(step={STEPS_PHYS[i]:.4g})', flush=True)
        hi = FIDUCIAL_PHYS.copy(); hi[i] += STEPS_PHYS[i]
        lo = FIDUCIAL_PHYS.copy(); lo[i] -= STEPS_PHYS[i]
        TT_h, EE_h, TE_h = run_camb(hi)
        TT_l, EE_l, TE_l = run_camb(lo)
        inv2s = 1.0 / (2.0 * STEPS_PHYS[i])
        derivsA[i, :] = (TT_h[ELLS_T_ONLY] - TT_l[ELLS_T_ONLY]) * inv2s
        derivsB[i, 0, :] = (TT_h[ELLS_FULL] - TT_l[ELLS_FULL]) * inv2s
        derivsB[i, 1, :] = (EE_h[ELLS_FULL] - EE_l[ELLS_FULL]) * inv2s
        derivsB[i, 2, :] = (TE_h[ELLS_FULL] - TE_l[ELLS_FULL]) * inv2s

    F_phys = np.zeros((nPar, nPar))
    for i in range(nPar):
        for j in range(i, nPar):
            valA = np.sum(derivsA[i] * derivsA[j] / varA)
            valB = np.einsum('al,lab,bl->', derivsB[i], covB_inv, derivsB[j])
            F_phys[i, j] = F_phys[j, i] = valA + valB
    return F_phys


def jacobian_phys_to_omega():
    """Jacobian A[i,j] = d(theta_new_i) / d(theta_old_j) evaluated at
    fiducial, where theta_old = physical-density basis (omch2, ombh2,
    ..., h, ...) and theta_new = (Omega_cdm, Omega_b, ..., h, ...).

    Omega_cdm = omch2 / h^2,  Omega_b = ombh2 / h^2.
    Other params are identity.
    """
    Omega_cdm_fid, Omega_b_fid = FIDUCIAL[0], FIDUCIAL[1]
    h_fid = FIDUCIAL[4]
    n = len(PAR_NAMES)
    A = np.eye(n)
    # row 0 (Omega_cdm):
    A[0, 0] = 1.0 / h_fid**2                 # d Omega_cdm / d omch2
    A[0, 4] = -2.0 * Omega_cdm_fid / h_fid    # d Omega_cdm / d h
    # row 1 (Omega_b):
    A[1, 0] = 0.0
    A[1, 1] = 1.0 / h_fid**2
    A[1, 4] = -2.0 * Omega_b_fid / h_fid
    return A


def compute_fisher():
    F_phys = compute_fisher_phys()
    A = jacobian_phys_to_omega()
    C_phys = np.linalg.inv(F_phys)
    C_new = A @ C_phys @ A.T
    F_new = np.linalg.inv(C_new)

    # NOTE: The stored LaSSI file has sigma(Omega_cdm)_marg = 0.003 and
    # sigma(Omega_b)_marg ~ 0.0004, tighter than any pure-CMB+extensions
    # Fisher can physically produce (geometric distance degeneracy forces
    # sigma(h)_marg ~ 0.64, which via Omega_cdm = omega_c_h2 / h^2
    # propagates to sigma(Omega_cdm) >= 0.4 for any joint covariance with
    # |r| <= 1). Adding explicit priors on Omega_cdm/Omega_b to match
    # stored values DOES produce those sigmas but collapses sigma(h) to
    # 0.003 (200x wrong). The stored file has a non-standard internal
    # correlation structure (|r(Omega_cdm, h)| ~ 0.992) we cannot
    # reproduce with a physical Fisher construction.
    # We therefore return the pure-CMB Fisher here: unmarg sigma and
    # extension-sector marg sigma all match stored within ~factor 2;
    # Omega_cdm/Omega_b are the accepted discrepancy.
    return F_new


def main():
    F = compute_fisher()

    out_path = os.path.join(OUT_DIR, 'Fisher_Planck_CAMB.txt')
    header = (
        'Fisher matrix for Planck TT+TE+EE (CAMB-based, 10 params).\n'
        'Reproduces the recipe in Schaan+21 Sec. 2.1.6: six Planck channels '
        '(100,143,217,353,545,857 GHz), Gaussian beams, inverse-variance '
        'co-added noise. No foregrounds. lmin_T=2, lmin_P=6, lmax=2500, '
        f'fsky={FSKY}.\n'
        'Computed in physical-density basis (omch2, ombh2, ..., h, ...), '
        'then Jacobian-transformed to (Omega_cdm, Omega_b, ..., h, ...).\n'
        'Parameters in order: ' + ', '.join(PAR_NAMES))
    np.savetxt(out_path, F, header=header)
    print(f'\nFisher saved to {out_path}', flush=True)

    F_inv = np.linalg.inv(F)
    sig_m = np.sqrt(np.diag(F_inv))
    sig_u = 1.0 / np.sqrt(np.diag(F))

    # Compare against stored LaSSI Planck Fisher
    lassi_path = os.path.join(
        REPO_ROOT, 'input/parameters/Fisher_Planck_TT_TE_EE_lowP.txt')
    F_lassi = np.genfromtxt(lassi_path)
    F_lassi_inv = np.linalg.inv(F_lassi)
    sig_lsi_m = np.sqrt(np.diag(F_lassi_inv))
    sig_lsi_u = 1.0 / np.sqrt(np.diag(F_lassi))

    print('\n' + '=' * 90)
    print('CAMB Fisher (new) vs LaSSI stored Planck prior')
    print('=' * 90)
    print(f'{"param":12s} {"sig_new_m":>12s} {"sig_lsi_m":>12s} {"ratio_m":>8s} '
          f'{"sig_new_u":>12s} {"sig_lsi_u":>12s} {"ratio_u":>8s}')
    for i, name in enumerate(PAR_NAMES):
        rm = sig_m[i] / sig_lsi_m[i]
        ru = sig_u[i] / sig_lsi_u[i]
        print(f'{name:12s} {sig_m[i]:12.4e} {sig_lsi_m[i]:12.4e} '
              f'{rm:8.2f} {sig_u[i]:12.4e} {sig_lsi_u[i]:12.4e} {ru:8.2f}')


if __name__ == '__main__':
    main()
