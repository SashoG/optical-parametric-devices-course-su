"""Лекция 6, Синхронно напомпвани ОПО. КЪМ ЧЕТИВОТО.
Дългите симулации за четивото (OPG и SPOPO), около 15 мин.

Части A–E (може да се пусне само една: python chetivo_simulacii.py A): OPG от шум,
SPOPO над прага, зависимост от дължината на кристала, сравнение с BIBO.
Записва sims06_*.json и sims06_*.npz; те вече са в репото, за да не се чака.

Пускане (от папката на лекцията): python chetivo_simulacii.py
"""
import sys, json, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from spopo import *
part = sys.argv[1] if len(sys.argv) > 1 else 'all'
out = {}
T = 100.0
nf = {j: (lambda l, T=T: n_ln(l, T)) for j in 'psi'}
lp, ls, de = 1.04, 1.55, 12.9e-12
frep, tau, w0, R = 80e6, 200e-15, 20e-6, 0.92
Aeff = np.pi*w0**2
Ipk = lambda P, tau=tau, Aeff=Aeff, frep=frep: 0.8814*P/(frep*tau)/Aeff
def fwhm(x, y):
    y = y/np.max(y); i = np.where(y >= 0.5)[0]; return x[i[-1]] - x[i[0]]
def spec(cr, A, j):
    S = np.fft.fftshift(np.abs(np.fft.fft(A))**2); w = cr.w0[j] + np.fft.fftshift(cr.Om)
    return 2*np.pi*c/w*1e6, S/S.max()

if part in ('A', 'all'):   # OPG statistics, single pass 5 mm, 300 fs, w0 100 um
    cr = Crystal(lp, ls, nf, de, 5e-3, nz=250); Aopg = np.pi*(100e-6)**2
    rng = np.random.default_rng(0)
    Is = np.array([6, 8, 10, 13, 16, 20, 25, 30, 40])*1e13
    mean, rel, tj = [], [], []
    specs = {}
    for I in Is:
        Ap0 = cr.pump(I, 300e-15); Ep = cr.energy(Ap0, 'p', Aopg); E = []; tc = []
        for k in range(200):
            Ap, As, Ai = cr.propagate(Ap0.copy(), cr.noise('s', Aopg, rng), cr.noise('i', Aopg, rng))
            E.append(cr.energy(As, 's', Aopg)/Ep); P = np.abs(As)**2; tc.append(np.sum(P*cr.t)/np.sum(P))
            if k < 3 and I in (10e13, 40e13):
                x, S = spec(cr, As, 's'); specs[f'{int(I/1e13)}_{k}'] = S; specs['lam'] = x
        E = np.array(E); mean.append(E.mean()); rel.append(E.std()/E.mean()); tj.append(np.std(tc))
        specs[f'E_{int(I/1e13)}'] = E          # energies of all 200 shots (in sims06_A.npz)
    out['opg'] = dict(I_GWcm2=(Is/1e13).tolist(), eta=mean, rel=rel, tjit_fs=(np.array(tj)*1e15).tolist(),
                      GL=[float(Gamma(lp, ls, *(cr.n0[j] for j in 'psi'), de, I)*5e-3) for I in Is])
    np.savez('sims06_A.npz', **specs)

if part in ('B', 'all'):   # build-up from noise, L = 1 mm
    cr = Crystal(lp, ls, nf, de, 1e-3)
    res = {}
    for P in (0.05, 0.1, 0.3):
        r = spopo(cr, Ipk(P), tau, Aeff, R, nrt=400, seed=3)
        res[f'Es_{P}'] = r['Es']
        if P == 0.3:
            res['t'] = cr.t; res['Ap_in'] = cr.pump(Ipk(P), tau); res['Ap_out'] = r['Ap']; res['As'] = r['As']; res['Ai'] = r['Ai']
            out['B'] = dict(P=0.3, Eout_nJ=float(r['Eout']*1e9), Pout_mW=float(r['Eout']*frep*1e3),
                            Pi_mW=float(r['Ei'][-1]*frep*1e3), Ep_nJ=float(cr.energy(cr.pump(Ipk(P), tau), 'p', Aeff)*1e9),
                            ts_fs=float(fwhm(cr.t, np.abs(r['As'])**2)*1e15), lam=float(centroid_um(cr, r['As'], 's')))
    np.savez('sims06_B.npz', **res)

if part in ('C', 'C2', 'all'):   # cavity-length detuning, L = 1 mm, P = 0.3 W; C2: net cavity GDD 1000 fs^2
    cr = Crystal(lp, ls, nf, de, 1e-3)
    GDD = 1000e-30 if part == 'C2' else 0.0
    dTs = np.arange(-40, 41, 4)*1e-15 if part != 'C2' else np.arange(-60, 61, 6)*1e-15
    Pout, lam, dur = [], [], []
    for dT in dTs:
        r = spopo(cr, Ipk(0.3), tau, Aeff, R, dT=dT, GDD=GDD, nrt=500, seed=5)
        on = r['Eout']*frep > 1e-3     # > 1 mW counts as oscillation
        Pout.append(r['Eout']*frep); lam.append(centroid_um(cr, r['As'], 's') if on else np.nan)
        dur.append(fwhm(cr.t, np.abs(r['As'])**2) if on else np.nan)
    out[part if part != 'all' else 'C'] = dict(GDD_fs2=GDD*1e30, dT_fs=(dTs*1e15).tolist(), Pout_mW=(np.array(Pout)*1e3).tolist(),
                    lam_um=lam, dur_fs=(np.array(dur)*1e15).tolist())

if part in ('D', 'all'):   # crystal length: threshold, steady-state duration and power at 0.5 W
    Ls = [0.25e-3, 0.5e-3, 1e-3, 2e-3, 3e-3, 5e-3]; D = dict(L_mm=[l*1e3 for l in Ls], Pth_mW=[], Ppw_mW=[], Pout_mW=[], ts_fs=[], dls_nm=[])
    for L in Ls:
        cr = Crystal(lp, ls, nf, de, L, nz=max(40, int(L/1e-5)))
        D['Pth_mW'].append(threshold_avg(cr, tau, Aeff, R, frep)*1e3)
        G1 = Gamma(lp, ls, *(cr.n0[j] for j in 'psi'), de, 1.0)
        D['Ppw_mW'].append((np.arccosh(1/np.sqrt(R))/L/G1)**2*Aeff*frep*tau/0.8814*1e3)
        r = spopo(cr, Ipk(0.5), tau, Aeff, R, nrt=300, seed=7)
        D['Pout_mW'].append(r['Eout']*frep*1e3); D['ts_fs'].append(fwhm(cr.t, np.abs(r['As'])**2)*1e15)
        x, S = spec(cr, r['As'], 's'); D['dls_nm'].append(abs(fwhm(x, S))*1e3)
    out['D'] = D


if part == 'D2':   # steady state at 4x threshold, averaged over last 100 round trips
    D = json.load(open('sims06_D.json'))['D']; D2 = dict(L_mm=D['L_mm'], Pout_mW=[], ts_fs=[], eta=[])
    for L, Pth in zip(D['L_mm'], D['Pth_mW']):
        cr = Crystal(lp, ls, nf, de, L*1e-3, nz=max(40, int(L*1e-3/1e-5)))
        P = 4*Pth*1e-3; As = None; Eo, tt = [], []
        r = spopo(cr, Ipk(P), tau, Aeff, R, nrt=500, seed=7)
        for k in range(10):
            r = spopo(cr, Ipk(P), tau, Aeff, R, nrt=10, seed=100 + k, As=np.fft.ifft(np.fft.fft(r['As'])*np.sqrt(R)*np.exp(-1j*cr.Om*cr.dsp*cr.L)))
            Eo.append(r['Eout']); tt.append(fwhm(cr.t, np.abs(r['As'])**2))
        D2['Pout_mW'].append(np.mean(Eo)*frep*1e3); D2['ts_fs'].append(np.mean(tt)*1e15); D2['eta'].append(np.mean(Eo)*frep/P)
    out['D2'] = D2

if part in ('E', 'all'):   # BIBO visible SPOPO check (Petrov et al. 2010)
    lpb, lsb = 0.415, 0.62; lib = idler(lpb, lsb)
    f = lambda th: n_bibo('x', lpb)/lpb - n_bibo_yz_e(lsb, th)/lsb - n_bibo_yz_e(lib, th)/lib
    th = brentq(f, 1e-4, np.radians(89.5)); deb = deff_bibo_yz_eeo(np.pi - th)*1e-12
    nfb = dict(p=lambda l: n_bibo('x', l), s=lambda l: n_bibo_yz_e(l, th), i=lambda l: n_bibo_yz_e(l, th))
    cr = Crystal(lpb, lsb, nfb, deb, 0.5e-3, N=1024, T=3e-12, nz=60, fcut=60e12, lmin=0.3, lmax=3.5)
    Ab = np.pi*(25e-6)**2
    E = dict(theta=180 - np.degrees(th), deff=deb*1e12,
             gvm_sp=gvm_fs_per_mm(nfb['s'], lsb, nfb['p'], lpb), gvm_ip=gvm_fs_per_mm(nfb['i'], lib, nfb['p'], lpb),
             Pth_HR_mW=threshold_avg(cr, 220e-15, Ab, 0.97, 76e6)*1e3,
             Pth_OC_mW=threshold_avg(cr, 220e-15, Ab, 0.89, 76e6)*1e3)
    r = spopo(cr, 0.8814*0.8/(76e6*220e-15)/Ab, 220e-15, Ab, 0.89, nrt=300, seed=2)
    E['Ps_08W_mW'] = r['Eout']*76e6*1e3*0.08/0.11     # only the 8 % coupler is useful output
    out['E'] = E

json.dump(out, open(f'sims06_{part}.json', 'w'), indent=1, default=float)
print(json.dumps(out, default=float)[:3000])
