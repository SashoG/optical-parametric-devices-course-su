"""Лекция 8, Близка ИЧ област. МОДУЛ (библиотека, не се пуска самостоятелно).
Помощни функции за двустъпален OPA, засяван с бял континуум (лекция 8).

Едномерен split-step модел от spopo.py, приложен по пръстени на гаусовия сноп.
Кристали чрез mat07.py (BBO Tamošauskas 2018, MgO:LN Gayer 2008).
Функции: bbo_typeI (ъгъл, показатели, deff), gauss_field, stage (едно стъпало на OPA).
"""
import numpy as np, mat07 as m
from spopo import Crystal, c, eps0

def bbo_typeI(lp, ls):
    th = m.pm_angles('BBO', lp, ls, 'xz', ('e', 'o', 'o'))[0]
    ne = lambda l: m.n_and_pol('BBO', l, th, 0.0, 'e')[0]
    no = lambda l: m.n_and_pol('BBO', l, th, 0.0, 'o')[0]
    li = m.idler(lp, ls)
    d = abs(m.deff('BBO', th, np.pi/2, ('e', 'o', 'o'), (lp, ls, li)))   # phi = 90 deg as in 07/10 (d31 < 0, Bache 2013)
    return th, dict(p=ne, s=no, i=no), d

def gauss_field(cr, j, E, tfwhm, Aeff, t0=0.0):
    """Gaussian temporal pulse with energy E [J] over area Aeff (flat), transform limited"""
    It = np.exp(-4*np.log(2)*(cr.t - t0)**2/tfwhm**2)
    I0 = E/(Aeff*np.sum(It)*cr.T/cr.N)
    return np.sqrt(2*I0*It/(cr.n0[j]*eps0*c)) + 0j

def stage(cr, Ep, Es_in_rings, w, tp, ts, nr=8, As_in=None):
    """One OPA stage with Gaussian pump (1/e^2 radius w) and Gaussian seed of the same radius,
    split into nr equal-area-weighted rings (independent 1D problems).
    Es_in_rings: total seed energy (if As_in None). Returns signal/idler energies, ring fields."""
    r = (np.arange(nr) + 0.5)*1.5*w/nr; dA = 2*np.pi*r*1.5*w/nr; prof = np.exp(-2*r**2/w**2)
    A0 = np.pi*w**2/2
    out_s, out_i, out_p, fields = 0.0, 0.0, 0.0, []
    for k in range(nr):
        Ap = gauss_field(cr, 'p', Ep*prof[k], tp, A0)
        As = gauss_field(cr, 's', Es_in_rings*prof[k], ts, A0) if As_in is None else As_in[k]
        Ap, As, Ai = cr.propagate(Ap, As, 0*As)
        out_s += cr.energy(As, 's', dA[k]); out_i += cr.energy(Ai, 'i', dA[k]); out_p += cr.energy(Ap, 'p', dA[k])
        fields.append(As)
    return dict(Es=out_s, Ei=out_i, Ep=out_p, As=fields)
