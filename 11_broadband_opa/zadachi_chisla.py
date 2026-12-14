"""Лекция 11, Широколентово усилване. КЪМ ЗАДАЧИТЕ: числата в отговорите.
Числата в отговорите на задачи 1–5 (около 1 мин).

З1: магически ъгъл; З2: импулс без чирп и дисперсия; З3: несъвпадение на фронтовете;
З4: израждане, BBO или BIBO; З5: оптимален неколинеарен ъгъл (проверка към zadacha5.py). Записва results11_hw.json.

Пускане (от папката на лекцията): python zadachi_chisla.py
"""
import json, numpy as np, nopa as P, mat07 as M
c = M.c; r = np.radians; d = np.degrees; GW = 1e13; R = {}
# ===== Задача 1: магически ъгъл, 400 nm -> 550 nm =====
ls = 0.55; li = M.idler(0.4, ls)
ngs = P.ng_of('BBO', ls, 0.5, 'o'); ngi = P.ng_of('BBO', li, 0.5, 'o')
a, O, t = P.magic('BBO', 0.4, ls)
R['P1'] = dict(li=li, ngs=ngs, ngi=ngi, vgs=c/ngs/1e8, vgi=c/ngi/1e8, Omega=d(O), alpha=d(a), theta=d(t),
               ns=P.n_of('BBO', ls, t, 'o'), ni=P.n_of('BBO', li, t, 'o'), np_=P.n_of('BBO', 0.4, t, 'e'),
               dsi_col=(ngs-ngi)/c*1e12, alpha_ext=d(np.arcsin(P.n_of('BBO', 0.4, t, 'e')*np.sin(a))))
# ===== Задача 2: импулс без чирп за гаусов спектър 550–700 nm (FWHM), после 1 mm стопен кварц =====
l1, l2 = 0.55, 0.70; nu1, nu2 = c/(l1*1e-6), c/(l2*1e-6); dnu = nu1-nu2; nu0 = (nu1+nu2)/2
tau = 0.441/dnu; lam0 = c/nu0
fs = lambda l: np.sqrt(1+0.6961663*l**2/(l**2-0.0684043**2)+0.4079426*l**2/(l**2-0.1162414**2)+0.8974794*l**2/(l**2-9.896161**2))  # Malitson 1965
w0 = 2*np.pi*nu0; k = lambda w: w*fs(2*np.pi*c/w*1e6)/c; h = w0*1e-3
b2 = (k(w0+h)-2*k(w0)+k(w0-h))/h**2  # s^2/m
GDD = b2*1e-3
tau_out = tau*np.sqrt(1+(4*np.log(2)*GDD/tau**2)**2)
R['P2'] = dict(dnu_THz=dnu/1e12, nu0_THz=nu0/1e12, lam0_nm=lam0*1e9, tau_fs=tau*1e15, period_fs=1/nu0*1e15,
               cycles=tau*nu0, b2_fs2_mm=b2*1e30/1e3, GDD_fs2=GDD*1e30, tau_out_fs=tau_out*1e15)
# ===== Задача 3: несъвпадение на импулсните фронтове =====
t37 = P.theta_pm('BBO', 0.4, 0.6, r(3.7)); ngs6 = P.ng_of('BBO', 0.6, t37, 'o')
R['P3'] = dict(ngs=ngs6, dt_200um_fs=200e-6*np.sin(r(3.7))*ngs6/c*1e15, dt_1mm_fs=1e-3*np.sin(r(3.7))*ngs6/c*1e15)
# ===== Задача 4: израждане, колинеарно при 800 nm, BBO или BIBO =====
R4 = json.load(open('results11.json'))['deg800']
R['P4'] = {k: dict(beta2=v['beta2_fs2_mm'], GL=v['GL'], formula_THz=v['formula_THz'], numeric_THz=v['dnu_THz'],
                   theta=v['theta'], deff=v['deff']) for k, v in R4.items()}
# ===== Задача 5: оптимален α (най-широка лента в THz), θ се оптимизира за всяко α =====
lsg = np.linspace(0.46, 0.9, 900); nu = c/(lsg*1e-6); best = []
for a in np.arange(3.3, 4.11, 0.1):
    bw = []
    for th in np.arange(30.6, 32.2, 0.025):
        G = P.gain('BBO', 0.4, lsg, r(th), r(a), 1e-3, 100*GW); idx = np.where(G >= G.max()/2)[0]
        if len(idx) != idx[-1]-idx[0]+1: continue
        bw.append((abs(nu[idx[0]]-nu[idx[-1]])/1e12, th, lsg[idx[0]]*1e3, lsg[idx[-1]]*1e3))
    b = max(bw); best.append(dict(alpha=a, bw_THz=b[0], theta=b[1], edges=[b[2], b[3]]))
R['P5'] = best
json.dump(R, open('results11_hw.json', 'w'), indent=1, default=float)
import pprint; pprint.pprint(R, width=140)
