"""Лекция 6, Синхронно напомпвани ОПО. КЪМ ЧЕТИВОТО И ЗАДАЧИТЕ.
Числата в четивото и в отговорите на задачи 1–4.

GVM в MgO:PPLN, периоди на QPM, ъгли на синхронизъм на BIBO при 415 nm (пример от текста),
З1: дължина на резонатора; З2: SPDC срещу OPG; З3: използва числата за GVM;
З4: праг на SPOPO с плоски вълни.
Записва results06.json. Използва spopo.py и mgoln.py.

Пускане (от папката на лекцията): python chetivo_i_zadachi_chisla.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from spopo import *
from mgoln import qpm_period, signal_for, period
R = {}
h = 6.62607015e-34
T = 100.0
nf = {j: (lambda l, T=T: n_ln(l, T)) for j in 'psi'}
lp, ls = 1.04, 1.55; li = idler(lp, ls); R['li'] = li
# ===== Четиво, разд. „Разлика в груповите скорости“: GVM в MgO:PPLN =====
R['ng'] = {j: ng(nf[j], l) for j, l in (('p', lp), ('s', ls), ('i', li))}
R['gvm_sp'] = gvm_fs_per_mm(nf['s'], ls, nf['p'], lp)
R['gvm_ip'] = gvm_fs_per_mm(nf['i'], li, nf['p'], lp)
R['gvm_si'] = gvm_fs_per_mm(nf['s'], ls, nf['i'], li)
tau = 200e-15
R['l_sp_mm'] = tau*1e15/abs(R['gvm_sp']); R['l_ip_mm'] = tau*1e15/abs(R['gvm_ip'])
# ===== Задача 1: дължина на резонатора =====
f = 80e6
R['Llin_m'] = c/(2*f); R['Lring_m'] = c/f
R['shift_mm_1mmPPLN'] = (R['ng']['s'] - 1)*1.0     # linear cavity: crystal passed twice, mirror moves (ng-1)L
R['Trt_ns'] = 1e9/f
# ===== Задача 2: от спонтанно разсейване до OPG =====
R['GL_n1'] = np.arcsinh(1.0)
Eph = h*c/(ls*1e-6); R['Eph_J'] = Eph
Nph = 1e-6/Eph; R['Nph_1uJ'] = Nph
R['n_per_mode'] = Nph/1e4
R['GL_needed'] = np.arcsinh(np.sqrt(R['n_per_mode']))
R['G_needed'] = np.cosh(R['GL_needed'])**2
# ===== Задача 4: праг на SPOPO, плоски вълни, без GVM =====
w0 = 20e-6; Aeff = np.pi*w0**2; L = 1e-3; Rs = 0.92; de = 12.9e-12
GL = np.arccosh(1/np.sqrt(Rs)); R['GLth'] = GL
G1 = Gamma(lp, ls, nf['p'](lp), nf['s'](ls), nf['i'](li), de, 1.0)
Ipk_th = (GL/L/G1)**2; R['Ipk_th_MWcm2'] = Ipk_th/1e10
Ppk = Ipk_th*Aeff; R['Ppk_th_kW'] = Ppk/1e3
R['Pavg_th_mW'] = Ppk*f*tau/0.8814*1e3
R['duty'] = f*tau
R['Ep_th_nJ'] = Ppk*tau/0.8814*1e9
R['ratio_cw04'] = 1.67/(R['Pavg_th_mW']*1e-3)
# ===== Четиво, разд. „Пренастройка“: периоди на QPM при 100 °C, напомпване 1,04 µm =====
R['tuning'] = {f'{x:.2f}': qpm_period(lp, x, T) for x in (1.40, 1.45, 1.50, 1.55, 1.60, 1.70, 1.80)}
Lam = qpm_period(lp, ls, T); R['Lam_155'] = Lam
s1 = signal_for(lp, Lam, T + 1, expand=False); s0 = signal_for(lp, Lam, T - 1, expand=False)
R['dls_dT_nm'] = (s1 - s0)/2*1e3
s1 = signal_for(1.045, Lam, T, expand=False); s0 = signal_for(1.035, Lam, T, expand=False)
R['dls_dlp'] = (s1 - s0)/0.01
# ===== Четиво: пример с BIBO при 415 nm (Petrov 2010), ъгли на синхронизъм =====
lpb = 0.415
def thb(x):
    y = idler(lpb, x)
    return brentq(lambda th: n_bibo('x', lpb)/lpb - n_bibo_yz_e(x, th)/x - n_bibo_yz_e(y, th)/y, 1e-4, np.radians(89.5))
R['bibo'] = {f'{x:.2f}': 180 - np.degrees(thb(x)) for x in (0.49, 0.50, 0.55, 0.60, 0.62, 0.65, 0.71)}
th = thb(0.62); nb = dict(p=lambda l: n_bibo('x', l), s=lambda l: n_bibo_yz_e(l, th))
R['bibo_gvm_sp'] = gvm_fs_per_mm(nb['s'], 0.62, nb['p'], lpb); R['bibo_gvm_ip'] = gvm_fs_per_mm(nb['s'], idler(lpb, 0.62), nb['p'], lpb)
R['bibo_deff'] = deff_bibo_yz_eeo(np.pi - th)
# ===== Четиво: криви на GVM за фигурата =====
xs = np.linspace(1.35, 1.95, 61)
R['curve_ppln'] = dict(ls=xs.tolist(), sp=[gvm_fs_per_mm(nf['s'], x, nf['p'], lp) for x in xs],
                       ip=[gvm_fs_per_mm(nf['i'], idler(lp, x), nf['p'], lp) for x in xs])
xb = np.linspace(0.49, 0.71, 45); sp, ip = [], []
for x in xb:
    t = thb(x); n_e = lambda l, t=t: n_bibo_yz_e(l, t); n_p = lambda l: n_bibo('x', l)
    sp.append(gvm_fs_per_mm(n_e, x, n_p, lpb)); ip.append(gvm_fs_per_mm(n_e, idler(lpb, x), n_p, lpb))
R['curve_bibo'] = dict(ls=xb.tolist(), sp=sp, ip=ip)
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results06.json'), 'w'), indent=1, default=float)
for k, v in R.items():
    if not k.startswith('curve'): print(k, v)
