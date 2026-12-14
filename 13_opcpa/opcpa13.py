"""Лекция 13: OPCPA (ОПУ, СУ). SI; λ в µm във функциите на Sellmeier.
Конвенция на курса: E = ½[A e^{i(kz−ωt)} + c.c.], I = ½ n ε0 c |A|², Δk = kp − ks − ki,
Γ² = 2 ωs ωi deff² Ip /(ns ni np ε0 c³). Кристалите са от mat07.py (лекция 7).
Неколинеарна геометрия: сигналът е под ъгъл α спрямо напомпването (вътре в кристала),
допълнителната вълна се самонастройва (ъгъл Ω), Δk е проекцията по оста на напомпването.
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import solve_ivp
import mat07 as M

c = M.c; eps0 = M.eps0
fs = 1e-15; ps = 1e-12

# ---------------- чирп и стречер ----------------
def tau_stretched(tau0, phi2):
    """FWHM след GDD phi2 [s²] на гаусов импулс с FWHM tau0 [s]."""
    return tau0*np.sqrt(1 + (4*np.log(2)*phi2/tau0**2)**2)

def phi2_for(tau0, tau):
    return tau0**2/(4*np.log(2))*np.sqrt((tau/tau0)**2 - 1)

def treacy(lam_um, N_per_mm, G, gamma_deg, double=True):
    """Решетъчна двойка (Treacy), −1 ред: спектрална фаза φ(ω) = m (ω/c) G cos θd(ω), m = 2 при двоен проход
    (G — перпендикулярно разстояние [m]). Връща GDD [s²], TOD [s³] (числено) и θd [deg]."""
    d = 1e-3/N_per_mm; g = np.radians(gamma_deg); m = 2 if double else 1
    def phi(w):
        th = np.arcsin(2*np.pi*c/w/d - np.sin(g))
        return m*w/c*G*np.cos(th)
    w0 = 2*np.pi*c/(lam_um*1e-6); h = w0*2e-3
    p = [phi(w0+k*h) for k in (-2, -1, 0, 1, 2)]
    gdd = (p[3]-2*p[2]+p[1])/h**2
    tod = (p[4]-2*p[3]+2*p[1]-p[0])/(2*h**3)
    th0 = np.degrees(np.arcsin(lam_um*1e-6/d - np.sin(g)))
    return gdd, tod, th0

def treacy_formula(lam_um, N_per_mm, G, gamma_deg):
    """Аналитично (двоен проход): φ2 = −λ³G / (π c² d² cos³θd)."""
    d = 1e-3/N_per_mm; lam = lam_um*1e-6
    th = np.arcsin(lam/d - np.sin(np.radians(gamma_deg)))
    return -lam**3*G/(np.pi*c**2*d**2*np.cos(th)**3)

# ---------------- неколинеарен синхронизъм ----------------
def nidx(cr, lp, ls, ang):
    """Показатели (np, ns, ni) за тип I: напомпване 'e', сигнал и допълнителна 'o'.
    BBO: ang = θ (φ=90°, deff = d22 cosθ); LBO: ang = φ в равнината xy (θ=90°)."""
    li = M.idler(lp, ls)
    if cr == 'BBO':
        th, ph = ang, np.pi/2
    else:
        th, ph = np.pi/2, ang
    n_p = M.n_and_pol(cr, lp, th, ph, 'e')[0]
    n_s = M.n_and_pol(cr, ls, th, ph, 'o')[0]
    n_i = M.n_and_pol(cr, li, th, ph, 'o')[0]
    return n_p, n_s, n_i

def dk_nc(cr, lp, ls, ang, alpha):
    """Δk [1/m] по оста на напомпването при неколинеарен ъгъл alpha [rad] (вътрешен)."""
    li = M.idler(lp, ls)
    n_p, n_s, n_i = nidx(cr, lp, ls, ang)
    kp, ks, ki = [2*np.pi*n/(l*1e-6) for n, l in ((n_p, lp), (n_s, ls), (n_i, li))]
    return kp - ks*np.cos(alpha) - np.sqrt(ki**2 - (ks*np.sin(alpha))**2)

def pm_angle(cr, lp, ls, alpha, lo=0.05, hi=1.5):
    f = lambda a: dk_nc(cr, lp, ls, a, alpha)
    return brentq(f, lo, hi)

def idler_angle(cr, lp, ls, ang, alpha):
    """Ъгъл Ω на допълнителната вълна спрямо напомпването."""
    li = M.idler(lp, ls); n_p, n_s, n_i = nidx(cr, lp, ls, ang)
    ks = 2*np.pi*n_s/(ls*1e-6); ki = 2*np.pi*n_i/(li*1e-6)
    return np.arcsin(ks*np.sin(alpha)/ki)

def deff_I(cr, ang, lp, ls):
    li = M.idler(lp, ls)
    if cr == 'BBO':
        return abs(M.deff('BBO', ang, np.pi/2, ('e', 'o', 'o'), (lp, ls, li)))
    return abs(M.deff('LBO', np.pi/2, ang, ('e', 'o', 'o'), (lp, ls, li)))

def gain(Gam, dk, L):
    """Малосигнално мощностно усилване (лекция 3): G = 1 + (ΓL)²|sinh(gL)/(gL)|²."""
    g = np.sqrt(np.asarray(Gam**2 - (np.asarray(dk)/2)**2, dtype=complex)); x = g*L
    small = np.abs(x) < 1e-9
    shc = np.where(small, 1.0+0j, np.sinh(x)/np.where(small, 1, x))
    return 1 + (Gam*L)**2*np.abs(shc)**2

def gamma(cr, lp, ls, ang, Ip):
    n_p, n_s, n_i = nidx(cr, lp, ls, ang)
    return M.Gamma(lp, ls, n_p, n_s, n_i, deff_I(cr, ang, lp, ls), Ip)

def gain_spectrum(cr, lp, lam, ang, alpha, Ip, L):
    """Ip [W/m²], L [m]; Γ се пресмята за всяка λ."""
    return np.array([gain(gamma(cr, lp, l, ang, Ip), dk_nc(cr, lp, l, ang, alpha), L) for l in lam])

def bandwidth(cr, lp, ang, alpha, Ip, L, lam=None, frac=0.5):
    """Ширина (nm) на областта около максимума, където G > frac*Gmax."""
    if lam is None: lam = np.linspace(0.60, 1.25, 1301)
    G = gain_spectrum(cr, lp, lam, ang, alpha, Ip, L)
    i0 = np.argmax(G); ok = G > frac*G[i0]
    a = i0
    while a > 0 and ok[a-1]: a -= 1
    b = i0
    while b < len(lam)-1 and ok[b+1]: b += 1
    return (lam[b]-lam[a])*1e3, lam[a], lam[b], G

# ---------------- модел на OPCPA „време = честота“ ----------------
def cwe_slice(ws, wi, wp, ns, ni, n_p, d, dk, As0, Ap0, L, nz=None):
    """Уравнения на свързаните вълни (лекция 2–3) за един времеви отрез (квазимонохроматично).
    Връща комплексни амплитуди (Ap, As, Ai) в z = L."""
    ks_, ki_, kp_ = ws*d/(ns*c), wi*d/(ni*c), wp*d/(n_p*c)
    def rhs(z, y):
        Ap, As, Ai = y[0]+1j*y[1], y[2]+1j*y[3], y[4]+1j*y[5]
        e = np.exp(1j*dk*z)
        dAs = 1j*ks_*Ap*np.conj(Ai)*e
        dAi = 1j*ki_*Ap*np.conj(As)*e
        dAp = 1j*kp_*As*Ai*np.conj(e)
        return [dAp.real, dAp.imag, dAs.real, dAs.imag, dAi.real, dAi.imag]
    y0 = [Ap0.real, Ap0.imag, As0.real, As0.imag, 0.0, 0.0]
    t_eval = None if nz is None else np.linspace(0, L, nz)
    atol = 1e-6*min(abs(Ap0), abs(As0)) if abs(As0) > 0 else 1e-6*abs(Ap0)   # weak seed must stay above atol
    sol = solve_ivp(rhs, (0, L), y0, rtol=1e-8, atol=atol, method='DOP853', t_eval=t_eval)
    Y = sol.y
    return (Y[0]+1j*Y[1], Y[2]+1j*Y[3], Y[4]+1j*Y[5]), sol.t

def I2A(I, n): return np.sqrt(2*I/(n*eps0*c))
def A2I(A, n): return 0.5*n*eps0*c*np.abs(A)**2
