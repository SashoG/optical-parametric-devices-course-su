"""Лекция 13, Усилване на чирповани импулси (OPCPA). МОДУЛ (библиотека, не се пуска самостоятелно).
Копие на 07_materials/mat07.py (кодът е еднакъв), за да е папката самостоятелна.
Модел на нелинейните кристали (лекция 7; копия в 08–11, 13, 14).

SI; λ в µm в уравненията на Sellmeier. Означения: λp < λs ≤ λi, Δk = kp − ks − ki,
Γ² = 2 ωs ωi deff² Ip / (ns ni np ε0 c³).
Кристали: BBO, BIBO, LBO, KTP, MgO:LN, LGS (източниците са при всеки кристал по-долу).
Двуосни кристали: само главните равнини; ъгли θ (от z) и φ (от x).
Поляризации: 'o' перпендикулярно на равнината, 'e' в равнината.
Основни функции: n_and_pol (показател и поляризация), deff (пълният тензор d_ijk),
pm_angles (ъгли на синхронизъм), Gamma, n_group, gvd, walkoff_e, optic_axis_angle, zero_gvd.
"""
import numpy as np
from scipy.optimize import brentq

c = 299792458.0; eps0 = 8.8541878128e-12

def _sm(A, terms):
    def f(l):
        L = np.asarray(l, float)**2
        return np.sqrt(A + sum(t(L) for t in terms))
    return f

# ---------------- Sellmeier ----------------
# BBO: Tamošauskas et al., OME 8, 1410 (2018), 0.188–5.2 µm (както 02–06)
def _bbo_o(l): L = np.asarray(l, float)**2; return np.sqrt(1+0.90291*L/(L-0.003926)+0.83155*L/(L-0.018786)+0.76536*L/(L-60.01))
def _bbo_e(l): L = np.asarray(l, float)**2; return np.sqrt(1+1.151075*L/(L-0.007142)+0.21803*L/(L-0.02259)+0.656*L/(L-263))
# BIBO: Miyata/Umemura/Kato, по Petrov et al., LPR 4, 53 (2010), табл. 2, 0.33–3.08 µm (както 03, 06)
def _bibo(A, B, C, D): return lambda l: np.sqrt(A + B/(np.asarray(l, float)**2-C) - D*np.asarray(l, float)**2)
# LBO: Kato, IEEE JQE 30, 2950 (1994)
def _lbo(A, B, C, D, E, F):
    return lambda l: np.sqrt(A + B/(np.asarray(l, float)**2-C) - D*np.asarray(l, float)**2 + E*np.asarray(l, float)**4 - F*np.asarray(l, float)**6)
# KTP: Kato & Takaoka, AO 41, 5040 (2002), 0.43–3.54 µm (както 02)
def _ktp(A, B, C, D, E): return lambda l: np.sqrt(A + B/(np.asarray(l, float)**2-C) + D/(np.asarray(l, float)**2-E))
# MgO:LN (e): Gayer et al., APB 91, 343 (2008) (както 03–06)
def _ln_e(l, T=24.5):
    a = [5.756, 0.0983, 0.2020, 189.32, 12.52, 1.32e-2]; b = [2.860e-6, 4.700e-8, 6.113e-8, 1.516e-4]
    f = (T-24.5)*(T+570.82); L = np.asarray(l, float)**2
    return np.sqrt(a[0]+b[0]*f+(a[1]+b[1]*f)/(L-(a[2]+b[2]*f)**2)+(a[3]+b[3]*f)/(L-a[4]**2)-a[5]*L)
# LiGaS2: Kato et al. 2017 (refractiveindex.info), 1.025–10.59 µm
def _lgs(A, B, C, D, E): return lambda l: np.sqrt(A + B/(np.asarray(l, float)**2-C) + D/(np.asarray(l, float)**2-E))

def _dt(entries):
    """Пълен тензор d_ijk (pm/V) от {(i,j,k): стойност}, с пермутации j<->k."""
    d = np.zeros((3, 3, 3))
    for (i, j, k), v in entries.items():
        d[i, j, k] = v; d[i, k, j] = v
    return d
X, Y, Z = 0, 1, 2
def _kleinman(contracted):
    """contracted: {'d11':v,...} в диелектричната система → пълен тензор с Kleinman."""
    pairs = {1: (X, X), 2: (Y, Y), 3: (Z, Z), 4: (Y, Z), 5: (X, Z), 6: (X, Y)}
    d = np.zeros((3, 3, 3))
    for key, v in contracted.items():
        i = int(key[1])-1; j, k = pairs[int(key[2])]
        for (a, b, cc) in {(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)}:
            d[a, b, cc] = v
    return d

CRYSTALS = {
    # BBO (3m): Shoji et al., JOSAB 16, 620 (1999): d22 = 2.2 pm/V @1064 SHG; |d31| ≈ 0.04, знакът е обратен на d22 (Bache et al. 2013). Ос z = оптична ос.
    'BBO': dict(kind='uni', no=_bbo_o, ne=_bbo_e,
                d=_kleinman({'d22': 2.2, 'd31': -0.04}),   # d21=-d22, d16=-d22 в 3m; d31 с обратен знак на d22 (Bache et al. 2013)
                ),
    'BIBO': dict(kind='biax', n=(_bibo(3.0759, 0.03169, 0.03323, 0.01402), _bibo(3.1698, 0.03666, 0.03599, 0.01819),
                                 _bibo(3.6546, 0.05116, 0.03713, 0.02299)),
                 d=_kleinman({'d11': 2.53, 'd12': 3.2, 'd13': -1.76, 'd14': 1.66})),  # Petrov 2010 (Hellwig 1999 + Kleinman)
    'LBO': dict(kind='biax', n=(_lbo(2.4542, 0.01125, 0.01135, 0.01388, 0, 0), _lbo(2.5390, 0.01277, 0.01189, 0.01849, 4.3025e-5, 2.9131e-5),
                                _lbo(2.5865, 0.01310, 0.01223, 0.01862, 4.5778e-5, 3.2526e-5)),
                # mm2, полярна ос = диелектрична y (x//a, y//c, z//b): d_yxx=d31, d_yzz=d32, d_yyy=d33 (кристалографски)
                d=_kleinman({'d21': -0.67, 'd23': 0.85, 'd22': 0.04})),
    'KTP': dict(kind='biax', n=(_ktp(3.29100, 0.04140, 0.03978, 9.35522, 31.45571), _ktp(3.45018, 0.04341, 0.04597, 16.98825, 39.43799),
                                _ktp(4.59423, 0.06206, 0.04763, 110.80672, 86.12171)),
                d=_kleinman({'d31': 2.2, 'd32': 3.7, 'd33': 14.6})),   # Shoji 1997, @1064 SHG
    'LGS': dict(kind='biax', n=(_lgs(5.40285, 0.11050, 0.03238, 460.11, 422.74), _lgs(5.62849, 0.12052, 0.03429, 485.31, 424.93),
                                _lgs(5.77851, 0.12325, 0.03465, 580.13, 451.62)),
                d=_kleinman({'d31': 5.8, 'd32': 5.1, 'd33': -10.7})),  # ориентировъчно (Isaenko/Petrov); mm2 с полярна ос z
}
# d в BBO (3m, огледало ⊥ x): d22 = d_yyy, d21 = d_yxx = -d22, d16 = d_xxy = -d22; d31=d15=d24
_dB = np.zeros((3, 3, 3))
for (i, j, k), v in {(Y, Y, Y): 2.2, (Y, X, X): -2.2, (X, X, Y): -2.2, (Z, X, X): -0.04, (Z, Y, Y): -0.04,
                     (X, X, Z): -0.04, (Y, Y, Z): -0.04}.items():
    _dB[i, j, k] = v; _dB[i, k, j] = v
CRYSTALS['BBO']['d'] = _dB

def principal_n(name, l):
    cr = CRYSTALS[name]
    if cr['kind'] == 'uni':
        return cr['no'](l), cr['no'](l), cr['ne'](l)
    return tuple(f(l) for f in cr['n'])

def kvec(theta, phi):
    return np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])

def n_and_pol(name, l, theta, phi, pol):
    """Показател и единичен вектор на поляризацията (E ≈ D) за 'o'/'e'.
    Главни равнини: xy (θ=90°), yz (φ=90°), xz (φ=0°); за едноосен кристал — произволно φ."""
    nx, ny, nz = principal_n(name, l)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    if CRYSTALS[name]['kind'] == 'uni':
        no, ne = nx, nz
        if pol == 'o': return no, np.array([sp, -cp, 0.0])
        return 1/np.sqrt(ct**2/no**2 + st**2/ne**2), np.array([ct*cp, ct*sp, -st])
    if abs(st-1) < 1e-12:                    # равнина xy
        if pol == 'o': return nz, np.array([0, 0, 1.0])
        return 1/np.sqrt(sp**2/nx**2 + cp**2/ny**2), np.array([-sp, cp, 0.0])
    if abs(cp) < 1e-12:                      # равнина yz
        if pol == 'o': return nx, np.array([1.0, 0, 0])
        return 1/np.sqrt(ct**2/ny**2 + st**2/nz**2), np.array([0, ct, -st])*np.sign(sp)
    # равнина xz
    if pol == 'o': return ny, np.array([0, 1.0, 0])
    return 1/np.sqrt(ct**2/nx**2 + st**2/nz**2), np.array([ct*cp, 0, -st])

def deff(name, theta, phi, pols, lams):
    d = CRYSTALS[name]['d']
    ep, es, ei = [n_and_pol(name, l, theta, phi, p)[1] for l, p in zip(lams, pols)]
    return np.einsum('i,ijk,j,k->', ep, d, es, ei)

def idler(lp, ls): return 1/(1/lp-1/ls)

def dk(name, lp, ls, theta, phi, pols):
    li = idler(lp, ls)
    n = [n_and_pol(name, l, theta, phi, p)[0] for l, p in zip((lp, ls, li), pols)]
    return 2*np.pi*(n[0]/lp - n[1]/ls - n[2]/li)*1e6   # 1/m

def pm_angles(name, lp, ls, plane, pols):
    """Всички ъгли на синхронизъм в главната равнина (рад): plane 'xy' → φ, 'yz'/'xz' → θ."""
    if plane == 'xy': f = lambda a: dk(name, lp, ls, np.pi/2, a, pols)
    elif plane == 'yz': f = lambda a: dk(name, lp, ls, a, np.pi/2, pols)
    else: f = lambda a: dk(name, lp, ls, a, 0.0, pols)
    amax = np.pi-1e-4 if (plane != 'xy' and CRYSTALS[name]['kind'] == 'biax') else np.pi/2-1e-4
    a = np.linspace(1e-4, amax, 6000); v = np.array([f(x) for x in a])
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    return [brentq(f, a[i], a[i+1]) for i in idx]

def angles(plane, a):
    return {'xy': (np.pi/2, a), 'yz': (a, np.pi/2), 'xz': (a, 0.0)}[plane]

def n_group(name, l, theta, phi, pol, h=1e-4):
    n = lambda x: n_and_pol(name, x, theta, phi, pol)[0]
    return n(l) - l*(n(l+h)-n(l-h))/(2*h)

def gvd(name, l, theta, phi, pol, h=2e-3):
    """β2 = d²k/dω² [fs²/mm]"""
    w0 = 2*np.pi*c/(l*1e-6)
    kk = lambda w: w*n_and_pol(name, 2*np.pi*c/w*1e6, theta, phi, pol)[0]/c
    dw = w0*h
    return (kk(w0+dw)-2*kk(w0)+kk(w0-dw))/dw**2*1e30/1e3

def walkoff_e(name, l, theta, phi, plane, h=1e-6):
    """Ъгъл на отклонение (rad) на e-вълна: ρ = −(1/n) dn/dα."""
    if plane == 'xy': f = lambda a: n_and_pol(name, l, np.pi/2, a, 'e')[0]; a0 = phi
    elif plane == 'yz': f = lambda a: n_and_pol(name, l, a, np.pi/2, 'e')[0]; a0 = theta
    else: f = lambda a: n_and_pol(name, l, a, 0.0, 'e')[0]; a0 = theta
    return -(f(a0+h)-f(a0-h))/(2*h)/f(a0)

def Gamma(lp, ls, n_p, n_s, n_i, d, Ip):
    """Γ [1/m]; d [pm/V]; Ip [W/m²]."""
    li = idler(lp, ls); ws = 2*np.pi*c/(ls*1e-6); wi = 2*np.pi*c/(li*1e-6)
    return np.sqrt(2*ws*wi*(d*1e-12)**2*Ip/(n_s*n_i*n_p*eps0*c**3))

def optic_axis_angle(name, l):
    """Ω: ъгъл между оптичната ос и оста z (nx<ny<nz)."""
    nx, ny, nz = principal_n(name, l)
    return np.arcsin(nz/ny*np.sqrt((ny**2-nx**2)/(nz**2-nx**2)))

def zero_gvd(nfun, lo=0.8, hi=3.0):
    """Дължина на вълната с нулева GVD (d²n/dλ² = 0) за функция n(λ)."""
    f = lambda l, h=1e-3: (nfun(l+h)-2*nfun(l)+nfun(l-h))/h**2
    return brentq(f, lo, hi)
