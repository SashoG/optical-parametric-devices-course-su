"""Лекция 12, Стабилизация на фазата (CEP). МОДУЛ (библиотека, не се пуска самостоятелно).
Модел за фазата на носещата спрямо обвивката (CEP), лекция 12.

Показатели: стопен кварц, сапфир, CaF2, въздух. Функции: L2pi (дължина за 2π
приплъзване на CEP), ng, opa_complex (комплексна амплитуда на изхода на OPA),
f2f_spectrum и ftsi_phase (интерферометър f–2f и извличане на фазата).
"""
import numpy as np
from scipy.integrate import solve_ivp
import opa  # copy of lecture 03 library (BBO Tamosauskas 2018, coupled equations)

c = 299792458.0
eps0 = 8.8541878128e-12

# ---------------- Sellmeier (lambda in um) ----------------
def n_fs(l):      # fused silica, Malitson, JOSA 55, 1205 (1965)
    L = l**2
    return np.sqrt(1 + 0.6961663*L/(L-0.0684043**2) + 0.4079426*L/(L-0.1162414**2) + 0.8974794*L/(L-9.896161**2))
def n_sapph_o(l): # sapphire, ordinary, Malitson & Dodge (1972)
    L = l**2
    return np.sqrt(1 + 1.4313493*L/(L-0.0726631**2) + 0.65054713*L/(L-0.1193242**2) + 5.3414021*L/(L-18.028251**2))
def n_caf2(l):    # CaF2, Malitson, Appl. Opt. 2, 1103 (1963)
    L = l**2
    return np.sqrt(1 + 0.5675888*L/(L-0.050263605**2) + 0.4710914*L/(L-0.1003909**2) + 3.8484723*L/(L-34.649040**2))
def n_air(l):     # standard air, Ciddor, Appl. Opt. 35, 1566 (1996): 15 C, 101325 Pa, 450 ppm CO2, dry
    s2 = 1/l**2
    return 1 + 0.05792105/(238.0185-s2) + 0.00167917/(57.362-s2)
n_bbo_o = opa.n_bbo_o

MEDIA = {'FS': n_fs, 'сапфир (o)': n_sapph_o, 'CaF$_2$': n_caf2, 'BBO (o)': n_bbo_o, 'въздух': n_air}

def dndl(nf, l, h=1e-4):
    return (nf(l+h) - nf(l-h))/(2*h)          # 1/um

def L2pi(nf, l):
    """Length [um] for a 2*pi CEP slip: dphi_CE = -2*pi*L*dn/dlambda (lambda in um)."""
    return 1/abs(dndl(nf, l))

def ng(nf, l):
    return nf(l) - l*dndl(nf, l)

# ---------------- OPA with complex amplitudes ----------------
def opa_complex(lp, ls, n_p, n_s, n_i, deff, Ip0, Is0, L, dk=0.0, phis=0.0, phip=0.0):
    """Returns complex output amplitudes (Ap, As, Ai) at z = L (V/m), same equations as lecture 03."""
    li = opa.idler(lp, ls)
    wp, ws, wi = opa.omega(lp), opa.omega(ls), opa.omega(li)
    kp_, ks_, ki_ = [w*deff/(n*c) for w, n in ((wp, n_p), (ws, n_s), (wi, n_i))]
    A = lambda I, n: np.sqrt(2*I/(n*eps0*c))
    y0 = np.array([A(Ip0, n_p)*np.exp(1j*phip), A(Is0, n_s)*np.exp(1j*phis), 0j])
    def rhs(z, y):
        Ap, As, Ai = y[0]+1j*y[3], y[1]+1j*y[4], y[2]+1j*y[5]
        e = np.exp(1j*dk*z)
        dAp = 1j*kp_*As*Ai*np.conj(e)
        dAs = 1j*ks_*Ap*np.conj(Ai)*e
        dAi = 1j*ki_*Ap*np.conj(As)*e
        return [dAp.real, dAs.real, dAi.real, dAp.imag, dAs.imag, dAi.imag]
    sol = solve_ivp(rhs, (0, L), np.r_[y0.real, y0.imag], rtol=1e-10, atol=1e-8, method='DOP853')
    Y = sol.y[:3, -1] + 1j*sol.y[3:, -1]
    return Y

def intensity(Aj, n):
    return 0.5*n*eps0*c*np.abs(Aj)**2

# ---------------- f-to-2f spectral interferometry ----------------
def f2f_spectrum(phi_ce, tau=600e-15, lam=np.linspace(0.48, 0.58, 1200), eta=0.6, noise=0.0, rng=None):
    """Model of an f-to-2f interferogram in the blue window: blue part of an octave spectrum
    (delayed by tau relative to the SH of the red part). In the course convention arg A = -phi_CE,
    SH: arg A_SH = 2 arg A + pi/2 => the beat term is cos(w*tau - phi_CE + const).
    Returns lam (um), spectrum (arb. u.)."""
    w = 2*np.pi*c/(lam*1e-6)
    S_b = np.exp(-((lam-0.53)/0.045)**6)          # blue wing of the continuum
    S_sh = eta*np.exp(-((lam-0.525)/0.035)**4)     # SH of the red wing (1.0-1.1 um)
    Eb = np.sqrt(S_b)*np.exp(-1j*phi_ce)
    Esh = np.sqrt(S_sh)*np.exp(1j*(-2*phi_ce + np.pi/2))*np.exp(1j*w*tau) \
        * np.exp(1j*2e-29*(w-w.mean())**2)          # small residual chirp of the SH arm
    S = np.abs(Eb + Esh)**2
    if noise > 0:
        rng = rng or np.random.default_rng(1)
        S = S + noise*rng.standard_normal(S.size)*S.max()
    return lam, S

def ftsi_phase(lam, S, tau_guess=600e-15):
    """Fourier-transform spectral interferometry (Takeda): resample on a uniform w grid,
    FFT, keep the AC side band around +tau, inverse FFT, return the phase at the window centre."""
    w = 2*np.pi*c/(lam*1e-6)
    wu = np.linspace(w.min(), w.max(), 4096)
    Su = np.interp(wu, w[::-1], S[::-1])
    Su = Su - Su.mean()
    F = np.fft.fft(Su)
    t = np.fft.fftfreq(wu.size, d=(wu[1]-wu[0])/(2*np.pi))
    mask = np.abs(t - tau_guess) < 0.5*tau_guess
    ac = np.fft.ifft(F*mask)
    i0 = wu.size//2
    return np.angle(ac[i0]*np.exp(-1j*wu[i0]*tau_guess))
