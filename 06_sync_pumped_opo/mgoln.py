"""Лекция 6, Синхронно напомпвани ОПО. МОДУЛ (библиотека, не се пуска самостоятелно).
Копие на 04_cw_opo/mgoln.py (кодът е еднакъв), за да е папката самостоятелна.
Модел на 5 % MgO:LiNbO3 за непрекъснати ОПО (лекция 4; копия и в 06, 08).

Sellmeier: Gayer et al., Appl. Phys. B 91, 343 (2008), λ в µm, T в °C.
Топлинно разширение на периода: Kim & Smith, J. Appl. Phys. 40, 4637 (1969).
Функции: ne, ng (групов показател), period (период при T), idler, dk_um,
qpm_period, signal_for (сигнал при даден период и T), gain_bw_Hz,
Gamma2_per_W, Pth_SRO (праг на SRO с гаусови снопове).
"""
import numpy as np
from scipy.optimize import brentq

c = 299792458.0
eps0 = 8.8541878128e-12

A = dict(a1=5.756, a2=0.0983, a3=0.2020, a4=189.32, a5=12.52, a6=1.32e-2,
         b1=2.860e-6, b2=4.700e-8, b3=6.113e-8, b4=1.516e-4)

def ne(lam_um, T=24.5):
    f = (T - 24.5) * (T + 570.82)
    l2 = lam_um**2
    n2 = (A['a1'] + A['b1']*f + (A['a2'] + A['b2']*f)/(l2 - (A['a3'] + A['b3']*f)**2)
          + (A['a4'] + A['b4']*f)/(l2 - A['a5']**2) - A['a6']*l2)
    return np.sqrt(n2)

def ng(lam_um, T=24.5, h=1e-4):
    dn = (ne(lam_um+h, T) - ne(lam_um-h, T))/(2*h)
    return ne(lam_um, T) - lam_um*dn

ALPHA, BETA = 1.54e-5, 5.3e-9   # 1/K, 1/K^2, reference T = 25 C
def period(L0_um, T, expand=True):
    if not expand: return L0_um
    d = T - 25.0
    return L0_um*(1 + ALPHA*d + BETA*d**2)

def idler(lp, ls):
    return 1.0/(1.0/lp - 1.0/ls)

def dk_um(lp, ls, T):
    """kp - ks - ki in 1/um (grating not included)"""
    li = idler(lp, ls)
    return 2*np.pi*(ne(lp,T)/lp - ne(ls,T)/ls - ne(li,T)/li)

def qpm_period(lp, ls, T):
    return 2*np.pi/dk_um(lp, ls, T)

def signal_for(lp, Lam0, T, expand=True, lo=1.3, hi=None):
    """signal wavelength (< 2 lp) where dk - 2 pi/Lambda(T) = 0"""
    if hi is None: hi = 2*lp - 1e-3
    g = lambda ls: dk_um(lp, ls, T) - 2*np.pi/period(Lam0, T, expand)
    return brentq(g, max(lo, lp*1.02), hi)

def gain_bw_Hz(lp, ls, T, L_m):
    li = idler(lp, ls)
    return 0.886*c/(L_m*abs(ng(ls,T) - ng(li,T)))   # FWHM of sinc^2

def Gamma2_per_W(lp, ls, T, deff, Aeff):
    """Gamma^2 / P (1/(m^2 W)) for effective area Aeff (SI units)"""
    li = idler(lp, ls)
    n = ne(lp,T)*ne(ls,T)*ne(li,T)
    return 8*np.pi**2*deff**2/(c*eps0*n*ls*1e-6*li*1e-6*Aeff)

def Pth_SRO(lp, ls, T, deff, L, Aeff, loss_s):
    return loss_s/(Gamma2_per_W(lp, ls, T, deff, Aeff)*L**2)
