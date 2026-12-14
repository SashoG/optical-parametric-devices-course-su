"""Lecture 14: THz generation with fs pulses (OPU course, Sofia University).
Own models, SI units unless stated; optical wavelengths in um inside Sellmeier.
Optical indices:
  ZnTe : H. H. Li, J. Phys. Chem. Ref. Data 13, 103 (1984), 0.55-30 um (refractiveindex.info formula 4):
         n^2 = 9.92 + 0.42530/(l^2-0.37766^2) + 8414.13/(l^2-56.5^2)
  GaP  : Parsons & Coleman, Appl. Opt. 10, 1683 (1971), as Eq. (1) of Wei et al., OME 8, 485 (2018):
         n^2 = 1 + sum C_j l^2/(l^2-l_j^2), (C,l_j) = (1.39,0.172),(4.131,0.234),(2.57,0.345),(2.056,27.5)
  GaAs : Skauli et al., J. Appl. Phys. 94, 6447 (2003) (as lecture 09)
  MgO:LN (e): Gayer et al., APB 91, 343 (2008) via mat07 (as 04-10)
THz indices (Lorentz oscillator, eps(nu) = eps_inf + S nu_TO^2/(nu_TO^2 - nu^2 - i g nu)):
  ZnTe : Gallot et al., APL 74, 3450 (1999): eps_inf 7.44, S 2.58, nu_TO 5.32 THz, g 0.025 THz
         (TO line only; the weak two-phonon lines at 1.6 and 3.7 THz are not modelled)
  GaP  : long-wave limit of the GaP Sellmeier (eps_inf 9.091, S 2.056, nu_TO = c/27.5 um = 10.90 THz),
         g 0.048 THz (1.61 cm-1, single-Lorentz fit, Samarasingha & Zollner, arXiv:2105.06662)
  GaAs : long-wave limit of Skauli (eps_inf 10.86, S 1.9575, nu_TO = c/36.92 um = 8.12 THz),
         g 0.075 THz assumed (~2.5 cm-1)
  LN(e): n_THz ~ 4.96 near 1 THz, measured for stoichiometric LN at room temperature (Unferdorben 2015);
         used together with the MgO:LN optical model (Gayer 2008) -- mixed materials, approximate
"""
import sys, os
import numpy as np
from scipy.integrate import cumulative_trapezoid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mat07 as m7

c = 299792458.0; eps0 = 8.8541878128e-12; h = 6.62607015e-34; e = 1.602176634e-19
me = 9.1093837e-31; kB = 1.380649e-23; hbar = h/(2*np.pi)

# ---------------- optical indices ----------------
def n_znte(l):
    L = np.asarray(l, float)**2
    return np.sqrt(9.92 + 0.42530/(L - 0.37766**2) + 8414.13/(L - 56.5**2))

_GAP = [(1.39, 0.172), (4.131, 0.234), (2.57, 0.345), (2.056, 27.5)]
def n_gap(l):
    L = np.asarray(l, float)**2
    return np.sqrt(1 + sum(C*L/(L - lj**2) for C, lj in _GAP))

_GAAS = [(5.466742, 0.4431307), (0.02429960, 0.8746453), (1.957522, 36.9166)]
def n_gaas(l):
    L = np.asarray(l, float)**2
    return np.sqrt(1 + 4.372514 + sum(C*L/(L - lj**2) for C, lj in _GAAS))

def n_ln(l): return m7._ln_e(l)

NOPT = {'ZnTe': n_znte, 'GaP': n_gap, 'GaAs': n_gaas, 'LN': n_ln}

def n_group(n, l, h=1e-4):
    l = np.asarray(l, float)
    return n(l) - l*(n(l + h) - n(l - h))/(2*h)

# ---------------- THz dielectric functions ----------------
THZ = {  # eps_inf, S, nu_TO (THz), gamma (THz)
    'ZnTe': (7.44, 2.58, 5.32, 0.025),
    'GaP':  (1 + 1.39 + 4.131 + 2.57, 2.056, c/27.5e-6/1e12, 0.048),
    'GaAs': (1 + 4.372514 + 5.466742 + 0.02429960, 1.957522, c/36.9166e-6/1e12, 0.075),
}
N_THZ_LN = 4.96

def eps_thz(name, nu_THz):
    ei, S, nt, g = THZ[name]
    nu = np.asarray(nu_THz, float)
    return ei + S*nt**2/(nt**2 - nu**2 - 1j*g*nu)

def nk_thz(name, nu_THz):
    """complex index n + i kappa"""
    return np.sqrt(eps_thz(name, nu_THz))

def n_thz(name, nu_THz): return nk_thz(name, nu_THz).real

def alpha_thz(name, nu_THz):
    """intensity absorption coefficient, 1/m"""
    nu = np.asarray(nu_THz, float)*1e12
    return 2*2*np.pi*nu/c*nk_thz(name, nu_THz).imag

# ---------------- optical rectification ----------------
def coh_length(name, lam_um, nu_THz):
    """l_c = c / (2 nu |n_THz - n_g|), m"""
    ng = n_group(NOPT[name], lam_um)
    return c/(2*np.asarray(nu_THz)*1e12*np.abs(n_thz(name, nu_THz) - ng))

def or_spectrum(name, lam_um, tau_fs, L_m, nu_THz):
    """|E_THz(nu)|^2 (arb.) for a Gaussian pulse, plane wave, with THz absorption:
       |E|^2 ~ Omega^2 |I(Omega)|^2 / n_T^2 * [1 + e^{-aL} - 2 e^{-aL/2} cos(dk L)] / (dk^2 + a^2/4)"""
    nu = np.asarray(nu_THz, float)
    W = 2*np.pi*nu*1e12
    ng = n_group(NOPT[name], lam_um)
    nT = n_thz(name, nu); a = alpha_thz(name, nu)
    dk = W/c*(ng - nT)
    tau = tau_fs*1e-15
    Iw = np.exp(-W**2*tau**2/(16*np.log(2)))
    F = (1 + np.exp(-a*L_m) - 2*np.exp(-a*L_m/2)*np.cos(dk*L_m))/(dk**2 + a**2/4)
    return W**2*Iw**2/nT**2*F

def nu_peak_matched(tau_fs):
    """peak of Omega*I(Omega) for Gaussian intensity FWHM tau: nu = sqrt(8 ln2)/(2 pi tau)"""
    return np.sqrt(8*np.log(2))/(2*np.pi*tau_fs*1e-15)/1e12

def manley_rowe(lam_um, nu_THz):
    """max photon-conversion efficiency for one DFG step: Omega/omega"""
    return nu_THz*1e12/(c/(lam_um*1e-6))

# ---------------- multiphoton absorption ----------------
EG = {'ZnTe': 2.26, 'GaP (direct)': 2.78, 'GaAs': 1.42, 'LN': 3.8}   # eV, 300 K
def mpa_order(Eg_eV, lam_um):
    hv = 1.23984193/np.asarray(lam_um, float)
    return np.ceil(Eg_eV/hv - 1e-12).astype(int)

# ---------------- tilted pulse front ----------------
def tilt_angle(name, lam_um, nT):
    return np.degrees(np.arccos(n_group(NOPT[name], lam_um)/nT))

# ---------------- EO sampling ----------------
def eo_phase(lam_um, n0, r41_pmV, E_Vm, L_m):
    """Delta phi = (2 pi / lambda) n0^3 r41 E L (ZnTe/GaP <110>, optimal angles)"""
    return 2*np.pi/(lam_um*1e-6)*n0**3*r41_pmV*1e-12*E_Vm*L_m

# ---------------- two-colour photocurrent model ----------------
IP_O2 = 12.07  # eV, O2 (air ionisation dominated by O2)
def tunnel_rate(E, Ip_eV=IP_O2):
    """static tunnelling rate, hydrogen-like scaled by Ip (Kim et al. OE 15, 4577 (2007) form), 1/s"""
    Ea = 5.14220674763e11; wa = 4.1341373e16
    rH = Ip_eV/13.6057
    E = np.abs(E) + 1e-30
    return 4*wa*rH**2.5*(Ea/E)*np.exp(-2*rH**1.5*Ea/(3*E))

def two_colour_current(lam_um, I_Wcm2, tau_fs, phi, r=0.1, Ip_eV=IP_O2, npts=100000):
    """residual (drift) current density per neutral density, J_inf/(e N0) in m/s
       E(t) = env(t) [E1 cos(w t) + E2 cos(2 w t + phi)], I2 = r I1, total I = I_Wcm2.
       All time integrals with the trapezoidal rule (cumulative_trapezoid); the earlier first-order
       cumsum version was not converged at npts = 4e4 (J(phi=0) about 20 % of the maximum instead of ~0).
       Converged: npts = 4e4, 1e5, 4e5, 1.6e6 give the same J to 5 digits."""
    w = 2*np.pi*c/(lam_um*1e-6)
    tau = tau_fs*1e-15
    I = I_Wcm2*1e4
    I1 = I/(1 + r); I2 = r*I1
    E1 = np.sqrt(2*I1/(eps0*c)); E2 = np.sqrt(2*I2/(eps0*c))
    t = np.linspace(-2.5*tau, 2.5*tau, npts)
    env = np.exp(-2*np.log(2)*t**2/tau**2)
    E = env*(E1*np.cos(w*t) + E2*np.cos(2*w*t + phi))
    W = tunnel_rate(E, Ip_eV)
    rho = 1 - np.exp(-cumulative_trapezoid(W, t, initial=0))   # ionised fraction
    Acum = cumulative_trapezoid(E, t, initial=0)
    vd = -e/me*(Acum[-1] - Acum)                 # final drift velocity of electron born at t: -(e/m) int_t^inf E dt'
    return np.trapezoid(W*(1 - rho)*vd, t), rho[-1]   # d(rho)/dt = W (1 - rho)

def two_colour_max(lam_um, I_Wcm2, tau_fs, nphi=181, **kw):
    """max over phi of |J_inf| and the phase of the maximum (grid nphi on [0, pi], then bounded refinement)"""
    from scipy.optimize import minimize_scalar
    ph = np.linspace(0, np.pi, nphi)
    Jv = np.array([abs(two_colour_current(lam_um, I_Wcm2, tau_fs, p, **kw)[0]) for p in ph])
    k = int(np.argmax(Jv)); a, b = ph[max(k-1, 0)], ph[min(k+1, nphi-1)]
    res = minimize_scalar(lambda p: -abs(two_colour_current(lam_um, I_Wcm2, tau_fs, p, **kw)[0]), bounds=(a, b), method='bounded',
                          options=dict(xatol=1e-6))
    return -res.fun, res.x
