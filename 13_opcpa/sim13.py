"""Лекция 13, Усилване на чирповани импулси (OPCPA). МОДУЛ (библиотека, не се пуска самостоятелно).
Модел на OPCPA „времеви отрез = честота“ (лекция 13 и задача 6).

Пример: BBO, тип I, неколинеарно (α = 2,5°), напомпване 515 nm, 1 ps FWHM, 50 GW/cm²;
засяване 700–1000 nm с линеен чирп φ2. Всеки времеви отрез се решава като
квазимонохроматична задача с Δk(ωs(t)). Пренебрегнати: GVM, дифракция, walk-off, TOD.
Функцията run() се използва от chetivo_chisla.py, chetivo_skan_opcpa.py и zadachi_chisla.py;
при самостоятелно пускане записва results13_sim.json.

Пускане (от папката на лекцията): python sim13.py
"""
import numpy as np, json, opcpa13 as O

lp = 0.515; lc = 0.85; alpha = np.radians(2.5)
th = O.pm_angle('BBO', lp, lc, alpha, 0.2, 0.8)
nu1, nu2 = O.c/1.000e-6, O.c/0.700e-6             # спектър на засяването, Hz
nu0 = 0.5*(nu1+nu2); dnu = nu2-nu1

def seed_spec(nu, m=4):                             # свръхгаусов спектър (по честота)
    return np.exp(-np.log(2)*np.abs(2*(nu-nu0)/dnu)**(2*m))

def pump_t(t, tau, shape):
    if shape == 'gauss': return np.exp(-4*np.log(2)*(t/tau)**2)
    return np.exp(-np.log(2)*np.abs(2*t/tau)**8)   # свръхгаус, ред 4 (2m = 8), същата FWHM

def run(Ip0=50e13, taup=1.0e-12, shape='gauss', Tseed=0.6e-12, Is0=1e10, L=2.5e-3, nz=51, N=161, sign=+1):
    """Tseed — пълна ширина, в която се разполага спектърът 700–1000 nm (крайните честоти в ±Tseed/2).
    Is0 — пикова интензивност на засяването [W/m²] (1e10 = 1 MW/cm²)."""
    phi2 = sign*(Tseed/2)/(np.pi*dnu)               # t = φ2 (ω − ω0)
    t = np.linspace(-1.6*taup, 1.6*taup, N)
    nu = nu0 + t/(2*np.pi*phi2)
    Ip = Ip0*pump_t(t, taup, shape)
    Is = Is0*seed_spec(nu)
    zs = np.linspace(0, L, nz)
    out_s = np.zeros((nz, N)); out_p = np.zeros((nz, N)); out_i = np.zeros((nz, N)); phs = np.zeros(N)
    for j in range(N):
        ls = O.c/nu[j]*1e6
        if Is[j] < 1e-12*Is0 or not (0.6 < ls < 1.3):
            out_p[:, j] = Ip[j]; out_s[:, j] = Is[j]; continue
        li = O.M.idler(lp, ls)
        n_p, n_s, n_i = O.nidx('BBO', lp, ls, th)
        dk = O.dk_nc('BBO', lp, ls, th, alpha)
        d = O.deff_I('BBO', th, lp, ls)*1e-12
        ws, wi, wp = [2*np.pi*O.c/(l*1e-6) for l in (ls, li, lp)]
        (Ap, As, Ai), _ = O.cwe_slice(ws, wi, wp, n_s, n_i, n_p, d, dk, O.I2A(Is[j], n_s)+0j, O.I2A(Ip[j], n_p)+0j, L, nz)
        out_p[:, j] = O.A2I(Ap, n_p); out_s[:, j] = O.A2I(As, n_s); out_i[:, j] = O.A2I(Ai, n_i)
        phs[j] = np.angle(As[-1])
    Ep0 = np.trapezoid(Ip, t); Es0 = np.trapezoid(Is, t)
    eff = (np.trapezoid(out_s, t, axis=1) - Es0)/Ep0
    return dict(t=t, nu=nu, Ip=Ip, Is=Is, zs=zs, s=out_s, p=out_p, i=out_i, eff=eff, phase=phs, theta=th, phi2=phi2,
                G=np.trapezoid(out_s, t, axis=1)/Es0)

if __name__ == '__main__':
    res = {}
    for shape in ('gauss', 'flat'):
        r = run(shape=shape, L=3.0e-3, nz=61)      # same z grid as F5 (dz = 0.05 mm)
        k = int(np.argmax(r['eff'])); z = r['zs']*1e3
        res[shape] = dict(eff_max=float(r['eff'][k]), L_opt_mm=float(z[k]), G_at_opt=float(r['G'][k]),
                          eff_2p5mm=float(r['eff'][np.argmin(abs(z-2.5))]), eff_3mm=float(r['eff'][-1]))
        print(shape, res[shape])
    r = run(Is0=1e10, L=2.5e-3)
    print('theta', np.degrees(r['theta']), 'phi2 fs2', r['phi2']/1e-30)
    json.dump(res, open('results13_sim.json', 'w'), indent=1)
