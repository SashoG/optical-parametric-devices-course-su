"""Лекция 10, Видима област. МОДУЛ (библиотека, не се пуска самостоятелно).
Копие на 08_near_ir/nsopo.py (кодът е еднакъв), за да е папката самостоятелна.
Модел на наносекунден SRO, обиколка по обиколка (лекция 8; копие и в 10).

SI. Конвенция: E = ½[A e^{i(kz−ωt)} + к.с.], I = ½ n ε0 c |A|², Δk = 0 (синхронизъм).
Допускания (обяснени в четивото):
  - импулсът на напомпването е много по-дълъг от времето за обиколка: резонаторът се реже
    на времеви стъпки t_rt и сигналът в момент t идва от момент t − t_rt;
  - плоски вълни или гаусово напомпване, разделено на независими пръстени
    (без дифракция и walk-off), затова ефективността е горна граница;
  - линеен резонатор, едно преминаване на напомпването, допълнителната вълна не резонира;
  - шум: един фотон на сигнала на обиколка.
Основни: class NsOPO (threshold, run), bb_threshold_intensity (формула на Brosnan–Byer).
"""
import numpy as np

c = 299792458.0; eps0 = 8.8541878128e-12; hbar = 1.054571817e-34

def gamma(lp, ls, n, deff, Ip):
    li = 1/(1/lp - 1/ls); ws, wi = 2*np.pi*c/ls, 2*np.pi*c/li
    return np.sqrt(2*ws*wi*deff**2*Ip/(n[0]*n[1]*n[2]*eps0*c**3))

def single_pass(Ip, Is, lp, ls, n, deff, L, alpha=0.0, nz=60):
    """Plane-wave CWE, dk = 0, intensities in W/m^2 (arrays). Returns (Ip, Is, Ii) at the exit.
    Real amplitudes a_j = sqrt(I_j / (hbar w_j)) (photon flux); da_p/dz = -g a_s a_i etc."""
    li = 1/(1/lp - 1/ls); w = 2*np.pi*c/np.array([lp, ls, li])
    # photon-flux amplitudes: I_j = hbar w_j |a_j|^2 ; coupling g = deff sqrt(2 hbar wp ws wi /(np ns ni eps0 c^3))
    g = deff*np.sqrt(2*hbar*w[0]*w[1]*w[2]/(n[0]*n[1]*n[2]*eps0*c**3))
    ap = np.sqrt(np.asarray(Ip, float)/(hbar*w[0])); as_ = np.sqrt(np.asarray(Is, float)/(hbar*w[1])); ai = 0*ap
    dz = L/nz
    f = lambda p, s, i: (-g*s*i - alpha*p, g*p*i - alpha*s, g*p*s - alpha*i)
    for _ in range(nz):
        k1 = f(ap, as_, ai); k2 = f(ap+dz/2*k1[0], as_+dz/2*k1[1], ai+dz/2*k1[2])
        k3 = f(ap+dz/2*k2[0], as_+dz/2*k2[1], ai+dz/2*k2[2]); k4 = f(ap+dz*k3[0], as_+dz*k3[1], ai+dz*k3[2])
        ap = ap + dz/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); as_ = as_ + dz/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
        ai = ai + dz/6*(k1[2]+2*k2[2]+2*k3[2]+k4[2])
    return hbar*w[0]*ap**2, hbar*w[1]*as_**2, hbar*w[2]*ai**2

class NsOPO:
    def __init__(self, lp, ls, n, deff, L, Lopt, R, wp, tau, alpha=0.0, nr=24, Rin=1.0):
        """lp, ls [m]; n = (np, ns, ni); L crystal [m]; Lopt optical cavity length [m];
        R output-coupler reflectivity (signal); Rin back mirror; wp pump 1/e^2 radius [m];
        tau pump FWHM [s] (Gaussian in time); alpha field loss [1/m]; nr radial rings."""
        self.__dict__.update(locals()); del self.__dict__['self']
        self.trt = 2*Lopt/c
        # rings: equal-width in r up to 2 wp
        self.r = (np.arange(nr) + 0.5)*2*wp/nr; self.dA = 2*np.pi*self.r*(2*wp/nr)
        self.prof = np.exp(-2*self.r**2/wp**2)

    def run(self, Ep, plane=False, tspan=3.0):
        """Ep pump energy [J]. plane=True: on-axis plane wave with the same peak fluence.
        Returns dict: t, pump in/out power, signal output power, idler power, energies, buildup time."""
        tau, trt = self.tau, self.trt
        I0 = Ep/(np.pi*self.wp**2/2)/(tau*1.0645)          # peak intensity on axis (Gaussian t, r)
        t = np.arange(-tspan*tau, tspan*tau, trt)
        pt = np.exp(-4*np.log(2)*t**2/tau**2)
        prof = np.ones(1) if plane else self.prof; dA = np.array([np.pi*self.wp**2/2]) if plane else self.dA
        Is = np.zeros_like(prof); ws = 2*np.pi*c/self.ls
        In = hbar*ws/trt/(np.pi*self.wp**2/2)               # one photon per round trip
        Pin, Pp, Ps, Pi = [], [], [], []
        for k in range(len(t)):
            Ip = I0*pt[k]*prof
            Ipo, Iso, Iio = single_pass(Ip, Is + In, self.lp, self.ls, self.n, self.deff, self.L, self.alpha)
            Pin.append(np.sum(Ip*dA)); Pp.append(np.sum(Ipo*dA)); Pi.append(np.sum(Iio*dA))
            Ps.append((1 - self.R)*np.sum(Iso*dA))
            Is = self.R*self.Rin*Iso                         # back to the crystal after a round trip
        Pin, Pp, Ps, Pi = map(np.array, (Pin, Pp, Ps, Pi))
        Es, Ei, Epo = Ps.sum()*trt, Pi.sum()*trt, Pp.sum()*trt
        i0 = np.argmax(Ps > 1e-3*Ps.max()) if Ps.max() > 0 else None
        return dict(t=t, Pin=Pin, Pp=Pp, Ps=Ps, Pi=Pi, Es=Es, Ei=Ei, Ep_out=Epo, Ep=Pin.sum()*trt,
                    t_on=t[i0] if i0 is not None else np.nan)

    def threshold(self, eta=1e-3, plane=False, lo=1e-6, hi=1.0):
        """pump energy at which signal output reaches eta * pump energy"""
        from scipy.optimize import brentq
        f = lambda lE: np.log(max(self.run(np.exp(lE), plane)['Es'], 1e-30)/(eta*np.exp(lE)))
        return np.exp(brentq(f, np.log(lo), np.log(hi), xtol=1e-3))

def bb_threshold_intensity(lp, ls, n, deff, L, Lopt, R, tb, loss=0.0, ln_ratio=33.0, gs=1.0):
    """Own derivation (reading, eq. buildup): signal must grow by exp(ln_ratio) in time tb.
    Per round trip (high gain, cosh^2 ~ e^{2 GL}/4): 2 Gamma L - 2 ln2 - ln(1/R) - loss = ln_ratio * trt / tb
    (loss = other round-trip power losses, -ln of transmission)
    -> Gamma L = Lopt ln_ratio /(c tb) + ln(1/R)/2 + loss/2 + ln 2 ; I = (Gamma L)^2 / (kappa gs L^2)."""
    GL = Lopt*ln_ratio/(c*tb) + 0.5*np.log(1/R) + 0.5*loss + np.log(2)
    kap = gamma(lp, ls, n, deff, 1.0)**2
    return GL**2/(kap*gs*L**2), GL
