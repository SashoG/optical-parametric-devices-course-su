"""Lecture 11: broadband OPA model (collinear and noncollinear), plane waves, small signal.
Units: wavelengths in um, angles in rad, lengths in m, I in W/m^2.
Course notation: lp < ls <= li, dk = kp - ks - ki (along the signal), Gamma^2 = 2 ws wi deff^2 Ip/(ns ni np eps0 c^3).
Crystal model from lecture 07 (mat07.py): BBO Tamosauskas 2018, BIBO Miyata (Petrov 2010).
NOPA geometry: alpha = pump-signal angle, Omega = signal-idler angle (inside the crystal),
signal along z', idler direction free (transverse dk = 0).
"""
import numpy as np
from scipy.optimize import brentq
import mat07 as M
c = M.c

# ---- refractive indices for the interactions used here
# BBO type I (e -> o + o), plane phi = 90 deg (deff = d22 cos(theta))
SETUPS = {
    'BBO':  dict(name='BBO', phi=np.pi/2, pols=('e', 'o', 'o'), plane='yz'),
    # BIBO type I (e -> o + o) in the x-z plane, theta ~ 11 deg at 800 nm (as in lecture 07)
    'BIBO': dict(name='BIBO', phi=0.0, pols=('e', 'o', 'o'), plane='xz'),
}

def n_of(setup, l, theta, pol):
    S = SETUPS[setup]
    return M.n_and_pol(S['name'], l, theta, S['phi'], pol)[0]

def k_of(setup, l, theta, pol):
    return 2*np.pi*n_of(setup, l, theta, pol)/(l*1e-6)

def ng_of(setup, l, theta, pol):
    return M.n_group(SETUPS[setup]['name'], l, theta, SETUPS[setup]['phi'], pol)

def deff_of(setup, lp, ls, theta):
    S = SETUPS[setup]
    return abs(M.deff(S['name'], theta, S['phi'], S['pols'], (lp, ls, M.idler(lp, ls))))

def theta_pm(setup, lp, ls, alpha, lo=1e-3, hi=np.pi/2-1e-3):
    """Pump angle theta (rad) for perfect noncollinear PM at signal ls and pump-signal angle alpha."""
    # signal and idler are 'o' waves: their index does not depend on theta in these setups
    if SETUPS[setup]['name'] == 'BIBO': hi = np.radians(40)
    f = lambda th: dk_nc(setup, lp, ls, th, alpha)
    return brentq(f, lo, hi)

def dk_nc(setup, lp, ls, theta, alpha):
    """Phase mismatch along the signal (1/m); idler direction set by transverse matching."""
    S = SETUPS[setup]; li = M.idler(lp, ls)
    kp = k_of(setup, lp, theta, S['pols'][0]); ks = k_of(setup, ls, theta, S['pols'][1]); ki = k_of(setup, li, theta, S['pols'][2])
    return kp*np.cos(alpha) - ks - np.sqrt(ki**2 - (kp*np.sin(alpha))**2)

def idler_angle(setup, lp, ls, theta, alpha):
    """Omega: signal-idler angle (rad) from transverse matching."""
    S = SETUPS[setup]; li = M.idler(lp, ls)
    kp = k_of(setup, lp, theta, 'e'); ki = k_of(setup, li, theta, S['pols'][2])
    return np.arcsin(kp*np.sin(alpha)/ki)

def magic(setup, lp, ls):
    """Group-velocity-matched NOPA: cos(Omega) = vgs/vgi = ngi/ngs; returns (alpha, Omega, theta) in rad."""
    S = SETUPS[setup]; li = M.idler(lp, ls)
    ngs = ng_of(setup, ls, 0.3, 'o'); ngi = ng_of(setup, li, 0.3, 'o')
    if ngi > ngs:
        return np.nan, np.nan, np.nan
    Om = np.arccos(ngi/ngs)
    ks = k_of(setup, ls, 0.3, 'o'); ki = k_of(setup, li, 0.3, 'o')
    kp = np.sqrt(ks**2 + ki**2 + 2*ks*ki*np.cos(Om))
    al = np.arcsin(ki*np.sin(Om)/kp)
    th = theta_pm(setup, lp, ls, al)
    return al, Om, th

def gain(setup, lp, ls, theta, alpha, L, Ip):
    """Small-signal plane-wave signal gain G = 1 + (Gamma/g)^2 sinh^2(gL)."""
    ls = np.atleast_1d(ls).astype(float); out = np.empty_like(ls)
    S = SETUPS[setup]
    for j, l in enumerate(ls):
        li = M.idler(lp, l)
        npp = n_of(setup, lp, theta, 'e'); ns = n_of(setup, l, theta, 'o'); ni = n_of(setup, li, theta, 'o')
        G = M.Gamma(lp, l, npp, ns, ni, deff_of(setup, lp, l, theta), Ip)
        d = dk_nc(setup, lp, l, theta, alpha)
        g2 = G**2 - (d/2)**2
        if g2 > 0:
            g = np.sqrt(g2); out[j] = 1 + (G/g*np.sinh(g*L))**2
        else:
            g = np.sqrt(-g2); out[j] = 1 + (G/g*np.sin(g*L))**2 if g > 0 else 1 + (G*L)**2
    return out

def fwhm(x, y):
    """FWHM of the main peak of y(x) (linear interpolation)."""
    y = np.asarray(y); i0 = np.argmax(y); h = y[i0]/2
    i = i0
    while i > 0 and y[i] > h: i -= 1
    xl = np.interp(h, [y[i], y[i+1]], [x[i], x[i+1]]) if i < i0 else x[0]
    j = i0
    while j < len(y)-1 and y[j] > h: j += 1
    xr = np.interp(h, [y[j], y[j-1]], [x[j], x[j-1]]) if j > i0 else x[-1]
    return abs(xr - xl)

def tl_duration(nu, S, N=2**16):
    """Transform-limited intensity FWHM (s) of a power spectrum S(nu) (nu in Hz), flat phase."""
    nu = np.asarray(nu); order = np.argsort(nu); nu = nu[order]; S = np.asarray(S)[order]
    f = np.linspace(nu.min()-0.5*(nu.max()-nu.min()), nu.max()+0.5*(nu.max()-nu.min()), N)
    A = np.sqrt(np.clip(np.interp(f, nu, S, left=0, right=0), 0, None))
    E = np.fft.fftshift(np.fft.ifft(A)); I = np.abs(E)**2
    dt = 1/(f[1]-f[0])/N; t = (np.arange(N)-N/2)*dt
    return fwhm(t, I)
