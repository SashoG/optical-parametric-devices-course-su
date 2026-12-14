"""Лекция 8, Близка ИЧ област. КЪМ ЗАДАЧИТЕ: числата в отговорите.
Числата в отговорите на задачи 1–5.

З1: KTP x-срез; З2: изграждане на ns ОПО; З3: бял континуум; З4: BBO OPA при 800 nm;
З5: обхват на сигнала (проверка към zadacha5.py).
Пуска се след chetivo_chisla.py (чете results08.json). Записва results08_hw.json.

Пускане (от папката на лекцията): python zadachi_chisla.py
"""
import json, numpy as np, mat07 as m, nsopo as ns
c = 299792458.0; R = json.load(open('results08.json')); H = {}
k = R['ktp']; lp = 1.064
# ===== Задача 1: KTP x-срез =====
H['p1'] = dict(ls=k['ls'], li=k['li'], qe=lp/k['ls'], Es_max_50=50*lp/k['ls'], Es_model_50=R['nsopo']['E50']['Es']*1e3,
               ratio=R['nsopo']['E50']['Es']*1e3/(50*lp/k['ls']))
# ===== Задача 2: изграждане на ns ОПО =====
G1 = R['nsopo']['G_per_MWcm2']; L = 0.02
p2 = {}
for Lopt in (0.04, 0.08):
    trt = 2*Lopt/c; N = 10e-9/trt; per = 33/N
    GL = per/2 + np.log(1/np.sqrt(0.8)) + np.log(2); Gam = GL/L; I = (Gam/G1)**2
    p2[Lopt] = dict(trt_ns=trt*1e9, N=N, per=per, GL=GL, Gamma=Gam, I=I, J=I*1e6*1.0645*10e-9)
H['p2'] = p2
# ===== Задача 3: бял континуум; CaF2 при 800 nm (50 fs), YAG при 1030 nm (200 fs, 1 ps); E = 1,5 Pcr τ / 0,94 =====
def pcr(n0, n2, lam): return 3.77*lam**2/(8*np.pi*n0*n2)
p3 = {}
for k, (n0, n2, lam, taus) in {'CaF2@800': (1.43, 1.71e-20, 0.8e-6, (50e-15, 100e-15)),
                               'YAG@1030': (1.82, 6.13e-20, 1.03e-6, (200e-15, 1e-12)),
                               'сапфир@1030': (1.76, 2.8e-20, 1.03e-6, (200e-15, 1e-12))}.items():
    P = pcr(n0, n2, lam); p3[k] = dict(Pcr_MW=P/1e6, E_nJ={str(t): 1.5*P*t/0.94*1e9 for t in taus})
H['p3'] = p3
# ===== Задача 4: BBO OPA при 800 nm =====
D = R['bbo800']; p4 = {}; LS = '1.2'; ls4 = float(LS)   # problem 4: signal 1.2 um (Table 2 is for 1.3 um)
for t in ('I', 'II_eoe'):
    d = D[t][LS]; li = d['li']; th = np.radians(d['theta'])
    pols = ('e', 'o', 'o') if t == 'I' else ('e', 'o', 'e')
    n = [m.n_and_pol('BBO', l, th, 0, p)[0] for l, p in zip((0.8, ls4, li), pols)]
    Gam = m.Gamma(0.8, ls4, n[0], n[1], n[2], d['deff'], 50e13)
    Lqs = 100/max(abs(d['dsp']), abs(d['dip']))
    GL = Gam*Lqs*1e-3; G = np.cosh(GL)**2
    dnu = 0.886/(Lqs*abs(d['dsi'])*1e-15); dl = (ls4*1e-6)**2*dnu/c*1e9
    dnuh = 2*np.sqrt(np.log(2))/np.pi*np.sqrt(Gam/(Lqs*1e-3))/(abs(d['dsi'])*1e-12); dlh = (ls4*1e-6)**2*dnuh/c*1e9
    p4[t] = dict(ls=ls4, li=li, theta=d['theta'], deff=d['deff'], dsp=d['dsp'], dip=d['dip'], dsi=d['dsi'], Lqs=Lqs, Gamma_cm=Gam/100, GL=GL, G=G,
                 dnu_THz=dnu/1e12, dl_nm=dl, dnuh_THz=dnuh/1e12, dlh_nm=dlh, n=n)
p4['stages_1e6'] = {t: float(np.log(1e6)/np.log(p4[t]['G'])) for t in ('I', 'II_eoe')}
H['p4'] = p4
# ===== Задача 5: обхват на сигнала при допълнителна вълна < 2,6 µm =====
H['p5'] = {str(lp_): 1/(1/lp_ - 1/2.6) for lp_ in (0.8, 1.03)}
json.dump(H, open('results08_hw.json', 'w'), indent=1, default=float, ensure_ascii=False)
print(json.dumps(H, indent=1, default=float, ensure_ascii=False))
