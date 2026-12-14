"""Лекция 3, Параметрично усилване. МОДУЛ (библиотека, не се пуска самостоятелно).
Обща библиотека за параметрично усилване (лекция 3; копие и в 12_cep с допълнения).

Конвенция: E = ½[A e^{i(kz−ωt)} + к.с.], I = ½ n ε0 c |A|², Δk = kp − ks − ki, SI.
Sellmeier: BBO (Tamošauskas 2018), MgO:LN (Gayer 2008), BIBO (Miyata, по Petrov 2010).
Основни функции:
  Gamma(...)      коефициент на усилване Γ, ур. за Γ² в четивото
  gain(Γ, Δk, L)  усилване на сигнала при неизчерпващо се напомпване
  coupled(...)    числено решение на уравненията на свързаните вълни (с изчерпване)
  bbo_typeI_theta, bbo_typeI_dk, bbo_deff_I  синхронизъм и deff за BBO тип I
  group_index, beta2  групов показател и GVD
"""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

c = 299792458.0
eps0 = 8.8541878128e-12

# ---------- Sellmeier ----------
def n_bbo_o(l):   # Tamošauskas et al., Opt. Mater. Express 8, 1410 (2018), 0.188-5.2 µm (както в лекция 02)
    L = l**2; return np.sqrt(1+0.90291*L/(L-0.003926)+0.83155*L/(L-0.018786)+0.76536*L/(L-60.01))
def n_bbo_e(l):
    L = l**2; return np.sqrt(1+1.151075*L/(L-0.007142)+0.21803*L/(L-0.02259)+0.656*L/(L-263))
def n_bbo_eth(l, th):
    return 1/np.sqrt(np.cos(th)**2/n_bbo_o(l)**2 + np.sin(th)**2/n_bbo_e(l)**2)

def n_ln_e(l, T=24.5):  # Gayer et al., Appl. Phys. B 91, 343 (2008), 5 mol% MgO:CLN, e
    a = [5.756, 0.0983, 0.2020, 189.32, 12.52, 1.32e-2]; b = [2.860e-6, 4.700e-8, 6.113e-8, 1.516e-4]
    f = (T-24.5)*(T+570.82); L = l**2
    return np.sqrt(a[0]+b[0]*f+(a[1]+b[1]*f)/(L-(a[2]+b[2]*f)**2)+(a[3]+b[3]*f)/(L-a[4]**2)-a[5]*L)

_BIBO = {'x': (3.0759, 0.03169, 0.03323, 0.01402),   # Miyata, Umemura, Kato (Opt. Lett. 34, 500 (2009) in the reading list; year to be checked against Petrov 2010, tab. 2),
         'y': (3.1698, 0.03666, 0.03599, 0.01819),   # по Petrov et al. 2010, табл. 2
         'z': (3.6546, 0.05116, 0.03713, 0.02299)}
def n_bibo(ax, l):
    A, B, C, D = _BIBO[ax]; return np.sqrt(A + B/(l**2-C) - D*l**2)
def n_bibo_xz(l, th):  # вълна, поляризирана в равнината x-z, θ от оста z
    return 1/np.sqrt(np.cos(th)**2/n_bibo('x', l)**2 + np.sin(th)**2/n_bibo('z', l)**2)

# ---------- помощни ----------
def idler(lp, ls): return 1/(1/lp - 1/ls)
def omega(l_um): return 2*np.pi*c/(l_um*1e-6)
def k(n, l_um): return 2*np.pi*n/(l_um*1e-6)

def Gamma(lp, ls, n_p, n_s, n_i, deff, Ip):
    """Γ [1/m]; deff [m/V], Ip [W/m²]. Γ² = 2 ωs ωi deff² Ip / (ns ni np ε0 c³)"""
    li = idler(lp, ls)
    return np.sqrt(2*omega(ls)*omega(li)*deff**2*Ip/(n_s*n_i*n_p*eps0*c**3))

def gain(Gam, dk, L):
    """Мощностно усилване на сигнала G = Is(L)/Is(0) без изчерпване, Ii(0)=0:
    G = 1 + (ΓL)² |sinh(gL)/(gL)|²,  g = sqrt(Γ² − (Δk/2)²)."""
    g = np.sqrt(np.asarray(Gam**2 - (np.asarray(dk)/2)**2, dtype=complex))
    x = g*L
    shc = np.where(np.abs(x) < 1e-9, 1.0+0j, np.sinh(x)/np.where(np.abs(x) < 1e-9, 1, x))
    return 1 + (Gam*L)**2*np.abs(shc)**2

# BBO тип I (o_s + o_i -> e_p)
def bbo_typeI_theta(lp, ls):
    li = idler(lp, ls)
    f = lambda th: n_bbo_eth(lp, th)/lp - n_bbo_o(ls)/ls - n_bbo_o(li)/li
    return brentq(f, 1e-3, np.pi/2-1e-3)
def bbo_typeI_dk(lp, ls, th):
    li = idler(lp, ls)
    return k(n_bbo_eth(lp, th), lp) - k(n_bbo_o(ls), ls) - k(n_bbo_o(li), li)
# d22 = 2.2 pm/V (Shoji 1999; Nikogosyan 2005); d31 small and of OPPOSITE sign to d22 (Bache et al. 2013),
# as in lecture 02, eq. (5.1): deff = d22 cos(th) - |d31| sin(th) for |sin 3phi| = 1
D22_BBO, D31_BBO = 2.2e-12, -0.04e-12
def bbo_deff_I(th): return D31_BBO*np.sin(th) + D22_BBO*np.cos(th)   # |sin3φ| = 1

def group_index(nfun, l, h=1e-4):
    dndl = (nfun(l+h)-nfun(l-h))/(2*h)
    return nfun(l) - l*dndl
def beta2(nfun, l, h=2e-3):
    """d²k/dω² [s²/m] числено."""
    w0 = omega(l)
    kk = lambda w: k(nfun(2*np.pi*c/w*1e6), 2*np.pi*c/w*1e6)
    dw = w0*h
    return (kk(w0+dw) - 2*kk(w0) + kk(w0-dw))/dw**2

# ---------- изчерпване ----------
def coupled(lp, ls, n_p, n_s, n_i, deff, Ip0, Is0, L, dk=0.0, npts=2000, Ii0=0.0):
    """Решава трите уравнения (½-конвенция). Връща z, Ip, Is, Ii [W/m²]."""
    li = idler(lp, ls)
    wp, ws, wi = omega(lp), omega(ls), omega(li)
    kp_, ks_, ki_ = [w*deff/(n*c) for w, n in ((wp, n_p), (ws, n_s), (wi, n_i))]
    A = lambda I, n: np.sqrt(2*I/(n*eps0*c))
    y0 = np.array([A(Ip0, n_p), A(Is0, n_s), A(Ii0, n_i) if Ii0 > 0 else 0], dtype=complex)
    def rhs(z, y):
        Ap, As, Ai = y[0]+1j*y[3], y[1]+1j*y[4], y[2]+1j*y[5]
        e = np.exp(1j*dk*z)
        dAp = 1j*kp_*As*Ai*np.conj(e)
        dAs = 1j*ks_*Ap*np.conj(Ai)*e
        dAi = 1j*ki_*Ap*np.conj(As)*e
        return [dAp.real, dAs.real, dAi.real, dAp.imag, dAs.imag, dAi.imag]
    z = np.linspace(0, L, npts)
    sol = solve_ivp(rhs, (0, L), np.r_[y0.real, y0.imag], t_eval=z, rtol=1e-9, atol=1e-6, method='DOP853')
    Y = sol.y[:3] + 1j*sol.y[3:]
    I = lambda a, n: 0.5*n*eps0*c*np.abs(a)**2
    return z, I(Y[0], n_p), I(Y[1], n_s), I(Y[2], n_i)

def first_peak(y):
    """Индекс на първия локален максимум (за изчерпване с периодично обратно преобразуване)."""
    d = np.diff(y)
    idx = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
    return idx[0]+1 if len(idx) else int(np.argmax(y))

def eta_beam(lp, ls, n_p, n_s, n_i, deff, Ipk, seed_frac, L, temporal=False, nr=60, nt=41):
    """Обща ефективност (сигнал+допълнителна, без входния сигнал) за гаусов сноп
    I(r) = Ipk exp(-2r²/w²) (и гаусов импулс exp(-2t²/τ²) при temporal=True)."""
    rs = np.linspace(0, 2.2, nr); ts = np.linspace(-2.2, 2.2, nt) if temporal else np.array([0.0])
    num = den = 0.0
    for t in ts:
        ft = np.exp(-2*t**2)
        for r in rs:
            Ip0 = Ipk*np.exp(-2*r**2)*ft
            z, Ip, Is, Ii = coupled(lp, ls, n_p, n_s, n_i, deff, Ip0, seed_frac*Ip0, L, npts=3)
            num += r*(Is[-1] - seed_frac*Ip0 + Ii[-1]); den += r*Ip0
    return num/den
