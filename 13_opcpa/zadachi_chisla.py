"""Лекция 13, Усилване на чирповани импулси (OPCPA). КЪМ ЗАДАЧИТЕ: числата в отговорите.
Числата в отговорите на задачи 1–6.

З1: стречер от стъкло; З2: решетъчна двойка; З3: прозорец на усилване; З4: NOPA при 515 nm;
З5: контраст; З6: модел по времеви отрези (sim13.py). Записва results13_hw.json.

Пускане (от папката на лекцията): python zadachi_chisla.py
"""
import numpy as np, json, opcpa13 as O, mat07 as M, sim13 as S
from scipy.optimize import brentq
R = json.load(open('results13.json')); H = {}; c = O.c
# ===== Задача 1: стречер от стъкло =====
H['z1_phi2_fs2'] = R['phi2_10fs_to_0.3ps_fs2']; H['z1_FS_mm'] = H['z1_phi2_fs2']/R['FS_beta2_800_fs2_per_mm']
H['z1_TOD_fs3'] = H['z1_FS_mm']*R['FS_beta3_800_fs3_per_mm']
# ===== Задача 2: решетъчна двойка =====
t = R['treacy_1480_45_1.0_0.8']; H['z2_GDD_per_m_fs2'] = t['GDD_fs2']; H['z2_TOD_per_m_fs3'] = t['TOD_fs3']; H['z2_theta_d'] = t['theta_d']
H['z2_phi2_needed_fs2'] = R['phi2_10fs_to_1000ps_fs2']*3  # 30 fs: φ2 ≈ τ τ0/(4 ln2)
H['z2_phi2_needed_fs2'] = O.phi2_for(30e-15, 1e-9)/1e-30
H['z2_G_m'] = H['z2_phi2_needed_fs2']/abs(t['GDD_fs2']); H['z2_TOD_total_fs3'] = H['z2_G_m']*t['TOD_fs3']
# ===== Задача 3: прозорец на усилване =====
GL = np.log(4e6)/2; H['z3_G0L'] = GL; H['z3_tauG_ps_approx'] = 1/np.sqrt(GL); H['z3_tauG_ps_exact'] = R['tauG_over_taup_G1e+06_exact']
half = H['z3_tauG_ps_exact']/2          # спектърът (700–1000 nm) е на ±0,5 ps → ν = ν0 + (t/1ps)·Δν
nu_a = S.nu0 - half*S.dnu; nu_b = S.nu0 + half*S.dnu
H['z3_band_nm'] = (c/nu_b*1e9, c/nu_a*1e9); H['z3_fraction'] = H['z3_tauG_ps_exact']
# ===== Задача 4: NOPA при 515 nm =====
lp, ls = 0.515, 0.85; al = np.radians(2.5)
th = O.pm_angle('BBO', lp, ls, al, 0.2, 0.8)
G = O.gamma('BBO', lp, ls, th, 50e13)
L4 = brentq(lambda L: O.gain(G, 0, L)-1e4, 1e-4, 5e-3)
H['z4'] = dict(theta=np.degrees(th), Omega=np.degrees(O.idler_angle('BBO', lp, ls, th, al)), li_um=M.idler(lp, ls),
              deff=O.deff_I('BBO', th, lp, ls), Gamma=G, L_G1e4_mm=L4*1e3, L_approx_mm=np.log(4e4)/(2*G)*1e3,
              ns=O.nidx('BBO', lp, ls, th)[1], np_=O.nidx('BBO', lp, ls, th)[0])
# ===== Задача 5: контраст =====
H['z5'] = {k: R[k] for k in R if k.startswith('SF_ratio')}
# ===== Задача 6: модел по времеви отрези (sim13.py) =====
H['z6'] = json.load(open('results13_sim.json')); H['z6_space'] = {k: v for k, v in json.load(open('results13_scan.json')).items() if k.startswith('space')}
json.dump(H, open('results13_hw.json', 'w'), indent=1, default=float)
for k, v in H.items(): print(k, v)
