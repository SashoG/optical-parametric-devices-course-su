"""Lecture 09: mid-IR crystal models (OPU course, Sofia University).
SI units; wavelengths in um inside Sellmeier functions.
Course notation: lp < ls <= li, dk = kp - ks - ki,
Gamma^2 = 2 ws wi deff^2 Ip / (ns ni np eps0 c^3).
Reuses lecture 07 (mat07.py: BBO, BIBO, LBO, KTP, LGS, MgO:LN) and adds:
  ZGP  : Zelmon, Hanning, Schunemann, JOSAB 18, 1307 (2001), 2-9 um, 22 C
         (coefficients as tabulated by refractiveindex.info, formula 2).
         42m, positive uniaxial; type I = o -> e + e (pump first),
         deff = d36 sin(2 theta) cos(2 phi), phi = 0.  d36 = 72 pm/V (Tian 2021, as in 07).
  GaAs : Skauli et al., J. Appl. Phys. 94, 6447 (2003), 0.97-17 um, 22 C (formula 1 of refractiveindex.info).
         43m, isotropic; OP-GaAs QPM with all fields || <111>: deff = (2/pi)(2/sqrt3) d14, d14 = 94 pm/V
         (Skauli et al., Opt. Lett. 27, 628 (2002); as in 07 table).
  MgO:PPLN: Gayer 2008 (as 04-06), deff = (2/pi) d33, d33 = 20.3 pm/V (Shoji 1997, long-wave value) -> 12.9 pm/V.
"""
import sys, os
import numpy as np
from scipy.optimize import brentq
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import mat07 as m7

c = 299792458.0; eps0 = 8.8541878128e-12; h = 6.62607015e-34; e = 1.602176634e-19; me = 9.1093837e-31

def idler(lp, ls): return 1/(1/lp - 1/ls)
def signal(lp, li): return 1/(1/lp - 1/li)

# ---------- ZGP ----------
def _f2(c1, c2, c3, c4, c5):
    def n(l):
        L = np.asarray(l, float)**2
        return np.sqrt(1 + c1 + c2*L/(L - c3) + c4*L/(L - c5))
    return n
zgp_o = _f2(7.0409, 1.68625, 0.40824, 1.2880, 611.05)
zgp_e = _f2(7.0929, 1.8649, 0.41468, 0.84052, 452.05)
D36_ZGP = 72.0

def zgp_ne_theta(l, th):
    return 1/np.sqrt(np.cos(th)**2/zgp_o(l)**2 + np.sin(th)**2/zgp_e(l)**2)

def zgp_dk_I(lp, li, th):
    """type I o -> e + e, 1/m"""
    ls = signal(lp, li)
    return 2*np.pi*(zgp_o(lp)/lp - zgp_ne_theta(ls, th)/ls - zgp_ne_theta(li, th)/li)*1e6

def zgp_theta_I(lp, li):
    f = lambda th: zgp_dk_I(lp, li, th)
    a = np.linspace(1e-3, np.pi/2, 4000); v = f(a)
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    return brentq(f, a[idx[0]], a[idx[0]+1]) if len(idx) else np.nan

def zgp_deff_I(th): return D36_ZGP*np.sin(2*th)

def zgp_walkoff_e(l, th, dth=1e-6):
    n = lambda t: zgp_ne_theta(l, t)
    return -(n(th+dth) - n(th-dth))/(2*dth)/n(th)

# ---------- GaAs ----------
def gaas_n(l):
    L = np.asarray(l, float)**2
    return np.sqrt(1 + 4.372514 + 5.466742*L/(L - 0.4431307**2) + 0.02429960*L/(L - 0.8746453**2)
                   + 1.957522*L/(L - 36.9166**2))
D14_GAAS = 94.0
DEFF_OPGAAS = 2/np.pi*2/np.sqrt(3)*D14_GAAS

def gaas_period(lp, li):
    """first-order QPM period (um)"""
    ls = signal(lp, li)
    return 1/(gaas_n(lp)/lp - gaas_n(ls)/ls - gaas_n(li)/li)

# ---------- MgO:PPLN ----------
ln_n = m7._ln_e
DEFF_PPLN = 2/np.pi*20.3

def ppln_period(lp, li, T=24.5):
    ls = signal(lp, li)
    return 1/(ln_n(lp, T)/lp - ln_n(ls, T)/ls - ln_n(li, T)/li)

# ---------- LGS (from 07) ----------
def lgs_pm(lp, li):
    """LGS, plane xy, e -> o + e (pump first) as found in 07 model; returns phi, deff, (np, ns, ni)."""
    ls = signal(lp, li); pols = ('e', 'o', 'e')
    a = m7.pm_angles('LGS', lp, ls, 'xy', pols)
    if not a: return np.nan, np.nan, None
    th, ph = m7.angles('xy', a[0])
    d = m7.deff('LGS', th, ph, pols, (lp, ls, li))
    n = [m7.n_and_pol('LGS', l, th, ph, p)[0] for l, p in zip((lp, ls, li), pols)]
    return ph, abs(d), n

# ---------- generic ----------
def Gamma(lp, li, n_p, n_s, n_i, d_pmV, Ip_Wm2):
    ls = signal(lp, li)
    ws = 2*np.pi*c/(ls*1e-6); wi = 2*np.pi*c/(li*1e-6)
    return np.sqrt(2*ws*wi*(d_pmV*1e-12)**2*Ip_Wm2/(n_s*n_i*n_p*eps0*c**3))

def eta_idler_max(lp, li):
    """Manley-Rowe limit for the idler power fraction (full pump depletion)."""
    return lp/li

def tpa_limit_um(Eg_eV):
    """pump wavelength below which 2 h nu_p > Eg (TPA possible)."""
    return 2*h*c/(Eg_eV*e)*1e6

def Up_eV(I_Wcm2, lam_um):
    w = 2*np.pi*c/(lam_um*1e-6); E0 = np.sqrt(2*I_Wcm2*1e4/(c*eps0))
    return e**2*E0**2/(4*me*w**2)/e
