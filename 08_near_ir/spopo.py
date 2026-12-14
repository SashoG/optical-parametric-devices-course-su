"""Лекция 8, Близка ИЧ област. МОДУЛ (библиотека, не се пуска самостоятелно).
Копие на 06_sync_pumped_opo/spopo.py (кодът е еднакъв), за да е папката самостоятелна.
Модел на фемтосекундна OPG и синхронно напомпван ОПО (лекция 6; копие и в 08).

Едномерен модел с плоски вълни в системата на напомпването, метод split-step:
линейна стъпка в честотното пространство с пълната дисперсия, нелинейна стъпка RK4 във времето.
Конвенция: E = ½[A e^{i(kz−ωt)} + к.с.], I = ½ n ε0 c |A|², SI; λ в µm в Sellmeier.
Шум (полукласически): по ½ фотон на мода в сигнала и допълнителната вълна.
Материали: MgO:LN (Gayer 2008, чрез mgoln.py), BIBO (Miyata 2006, по Petrov 2010).
Основни: class Crystal, spopo (обиколки в резонатора), threshold_avg (праг),
rt_gain (усилване за обиколка), centroid_um (център на спектъра).
"""
import numpy as np
from mgoln import ne as n_ln, idler

c = 299792458.0; eps0 = 8.8541878128e-12; hbar = 1.054571817e-34

# ---------- BIBO, y-z plane (Petrov et al. 2010, Table 1, 2) ----------
_BIBO = {'x': (3.0759, 0.03169, 0.03323, 0.01402),
         'y': (3.1698, 0.03666, 0.03599, 0.01819),
         'z': (3.6546, 0.05116, 0.03713, 0.02299)}
def n_bibo(ax, l):
    A, B, C, D = _BIBO[ax]; return np.sqrt(A + B/(l**2 - C) - D*l**2)
def n_bibo_yz_e(l, th):       # polarisation in y-z plane, theta from z
    return 1/np.sqrt(np.cos(th)**2/n_bibo('y', l)**2 + np.sin(th)**2/n_bibo('z', l)**2)
def deff_bibo_yz_eeo(th, d12=3.2, d13=-1.76, d14=1.66):   # pm/V, Petrov 2010
    return abs(-d12*np.cos(th)**2 - d13*np.sin(th)**2 + d14*np.sin(2*th))

# ---------- helpers ----------
def ng(nfun, l, h=1e-4):
    return nfun(l) - l*(nfun(l + h) - nfun(l - h))/(2*h)
def gvm_fs_per_mm(nfun_a, la, nfun_b, lb):
    """1/v_ga - 1/v_gb in fs/mm"""
    return (ng(nfun_a, la) - ng(nfun_b, lb))/c*1e12

def Gamma(lp, ls, n_p, n_s, n_i, deff, Ip):
    """Gamma [1/m]: Gamma^2 = 2 ws wi deff^2 Ip / (ns ni np eps0 c^3)"""
    li = idler(lp, ls); ws, wi = 2*np.pi*c/(ls*1e-6), 2*np.pi*c/(li*1e-6)
    return np.sqrt(2*ws*wi*deff**2*Ip/(n_s*n_i*n_p*eps0*c**3))

def sech2(t, tfwhm):
    t0 = tfwhm/1.7627; return 1/np.cosh(t/t0)**2

# ---------- model ----------
class Crystal:
    """nfun[j](lambda_um) for j = p, s, i; QPM/BPM assumed: dk = 0 at carriers."""
    def __init__(self, lp, ls, nfun, deff, L, N=1024, T=4e-12, nz=100, fcut=40e12, lmin=0.3, lmax=5.0):
        self.l = dict(p=lp, s=ls, i=idler(lp, ls)); self.nf = nfun
        self.deff, self.L, self.N, self.T, self.nz = deff, L, N, T, nz
        self.t = (np.arange(N) - N//2)*T/N
        wk = 2*np.pi*np.fft.fftfreq(N, T/N)      # numpy: A(t) ~ sum a_k exp(+i wk t)
        Om = -wk                                  # physical offset: w = w0 + Om
        self.w0 = {j: 2*np.pi*c/(self.l[j]*1e-6) for j in 'psi'}
        self.n0 = {j: nfun[j](self.l[j]) for j in 'psi'}
        vgp = c/ng(nfun['p'], lp)
        self.D = {}
        for j in 'psi':
            w = self.w0[j] + Om
            ok = (w > 2*np.pi*c/(lmax*1e-6)) & (w < 2*np.pi*c/(lmin*1e-6))   # Sellmeier range
            lam = np.where(ok, 2*np.pi*c/np.where(ok, w, 1)*1e6, self.l[j])
            kj = np.where(ok, np.nan_to_num(nfun[j](lam))*w/c, 0.0)
            k0 = self.n0[j]*self.w0[j]/c
            self.D[j] = np.where(ok, kj - k0 - Om/vgp, 0.0)
        self.Om = Om
        self.F = np.exp(-(Om/(2*np.pi*fcut))**16)   # band limit for noise / numerics
        self.dsp = (ng(nfun['s'], ls) - ng(nfun['p'], lp))/c   # GVM s-p [s/m]
        self.kap = {j: self.w0[j]*deff/(self.n0[j]*c) for j in 'psi'}

    def I(self, A, j): return 0.5*self.n0[j]*eps0*c*np.abs(A)**2

    def noise(self, j, Aeff, rng, photons=0.5):
        """time-domain field with <photons> per frequency bin (mode of window T)"""
        var = photons*2*hbar*self.w0[j]/(Aeff*self.n0[j]*eps0*c*self.T)
        a = np.sqrt(var/2)*(rng.standard_normal(self.N) + 1j*rng.standard_normal(self.N))*self.F
        return self.N*np.fft.ifft(a)

    def _nl(self, Ap, As, Ai):
        k = self.kap
        return (1j*k['p']*As*Ai, 1j*k['s']*Ap*np.conj(Ai), 1j*k['i']*Ap*np.conj(As))

    def propagate(self, Ap, As, Ai):
        dz = self.L/self.nz
        H = {j: np.exp(1j*self.D[j]*dz/2)*np.sqrt(self.F) for j in 'psi'}
        lin = lambda A, j: np.fft.ifft(np.fft.fft(A)*H[j])
        for _ in range(self.nz):
            Ap, As, Ai = lin(Ap, 'p'), lin(As, 's'), lin(Ai, 'i')
            y = (Ap, As, Ai)
            k1 = self._nl(*y)
            k2 = self._nl(*[y[m] + dz/2*k1[m] for m in range(3)])
            k3 = self._nl(*[y[m] + dz/2*k2[m] for m in range(3)])
            k4 = self._nl(*[y[m] + dz*k3[m] for m in range(3)])
            Ap, As, Ai = [y[m] + dz/6*(k1[m] + 2*k2[m] + 2*k3[m] + k4[m]) for m in range(3)]
            Ap, As, Ai = lin(Ap, 'p'), lin(As, 's'), lin(Ai, 'i')
        return Ap, As, Ai

    def energy(self, A, j, Aeff):          # J
        return Aeff*np.sum(self.I(A, j))*self.T/self.N

    def photons_per_mode(self, A, j, Aeff):
        """photon number per frequency bin (symmetric ordering, 1/2 removed)"""
        a = np.fft.fft(A)/self.N
        return Aeff*0.5*self.n0[j]*eps0*c*np.abs(a)**2*self.T/(hbar*self.w0[j]) - 0.5

    def pump(self, Ipk, tfwhm):
        return np.sqrt(2*Ipk/(self.n0['p']*eps0*c))*np.sqrt(sech2(self.t, tfwhm)) + 0j

def spopo(cr, Ipk, tfwhm, Aeff, R=0.9, dT=0.0, GDD=0.0, nrt=400, seed=1, As=None, quiet=False):
    """Round trips of a singly resonant SPOPO. R: signal power feedback per round trip,
    dT: round-trip time mismatch [s] relative to exact synchronism of the signal
    carrier (crystal group delay already compensated; cavity longer -> dT > 0), GDD: net cavity GDD [s^2]
    outside the crystal. Returns dict with intracavity signal energy per round trip,
    final fields and idler energy."""
    rng = np.random.default_rng(seed)
    Ap0 = cr.pump(Ipk, tfwhm)
    if As is None: As = cr.noise('s', Aeff, rng)
    Hc = np.sqrt(R)*np.exp(1j*(cr.Om*(dT - cr.dsp*cr.L) + 0.5*GDD*cr.Om**2))
    Es, Ei = [], []
    for _ in range(nrt):
        Ai = 0*Ap0 if quiet else cr.noise('i', Aeff, rng)
        Ap, As, Ai = cr.propagate(Ap0.copy(), As, Ai)
        Es.append(cr.energy(As, 's', Aeff)); Ei.append(cr.energy(Ai, 'i', Aeff))
        As_out = As
        As = np.fft.ifft(np.fft.fft(As)*Hc)
        if not quiet: As = As + np.sqrt(1 - R)*cr.noise('s', Aeff, rng)
    return dict(Es=np.array(Es), Ei=np.array(Ei), As=As_out, Ap=Ap, Ai=Ai,
                Eout=(1 - R)*Es[-1])

def centroid_um(cr, A, j):
    S = np.abs(np.fft.fft(A))**2; w = cr.w0[j] + cr.Om
    return 2*np.pi*c/(np.sum(S*w)/np.sum(S))*1e6

def rt_gain(cr, Ipk, tfwhm, Aeff, R, dT=0.0, GDD=0.0, nrt=80):
    """small-signal net round-trip power gain of the signal (>1 above threshold):
    power iteration of the linearised round trip (signal renormalised every pass)"""
    Ap0 = cr.pump(Ipk, tfwhm)
    Hc = np.sqrt(R)*np.exp(1j*(cr.Om*(dT - cr.dsp*cr.L) + 0.5*GDD*cr.Om**2))
    As = 1e-6*cr.pump(1.0, tfwhm); E0 = cr.energy(As, 's', 1.0)
    gs = []
    for _ in range(nrt):
        Ap, A1, Ai = cr.propagate(Ap0.copy(), As, 0*As)
        A1 = np.fft.ifft(np.fft.fft(A1)*Hc)
        g = cr.energy(A1, 's', 1.0)/E0
        As = A1/np.sqrt(g); gs.append(g)
    return np.exp(np.mean(np.log(gs[-10:])))

def threshold_avg(cr, tfwhm, Aeff, R, frep, dT=0.0, GDD=0.0, Pmax=5.0, nrt=80):
    """average pump power at threshold [W] (sech^2: Ppk = 0.88 E/tau)"""
    from scipy.optimize import brentq
    Ipk = lambda P: 0.8814*P/(frep*tfwhm)/Aeff
    f = lambda P: np.log(rt_gain(cr, Ipk(P), tfwhm, Aeff, R, dT, GDD, nrt))
    return brentq(f, 1e-4, Pmax, xtol=1e-4, rtol=1e-3)
