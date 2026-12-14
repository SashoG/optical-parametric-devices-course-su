"""Лекция 12, Стабилизация на фазата (CEP). КЪМ ЗАДАЧИТЕ: числата в отговорите.
Числата в отговорите на задачи 1–5.

З1: гребен и клин; З2: кой изход е стабилен; З3: пътища; З4: фаза на сигнала при Δk ≠ 0;
З5: FTSI (проверка към zadacha5.py).
Записва results12_hw.json. Използва cep12.py и opa.py.

Пускане (от папката на лекцията): python zadachi_chisla.py
"""
import json, numpy as np
import opa, cep12 as C
H = {}
# ===== Задача 1: гребен и клин =====
frep, f0 = 80e6, 20e6
H['P1'] = {'dphi_pulse': 2*np.pi*f0/frep, 'N_pick': frep/1e3, 'dphi_picked_mod2pi': (2*np.pi*f0/frep*frep/1e3) % (2*np.pi),
           'FS_800_um': C.L2pi(C.n_fs, 0.8), 'FS_2000_um': C.L2pi(C.n_fs, 2.0),
           'travel_800_mm': C.L2pi(C.n_fs, 0.8)/np.tan(np.radians(2.8))*1e-3,
           'travel_2000_mm': C.L2pi(C.n_fs, 2.0)/np.tan(np.radians(2.8))*1e-3}
# ===== Задача 2: кой изход е стабилен; дължини на вълните за примерите с Yb =====
H['P2'] = {'idler_1030_from_1.6': opa.idler(1.03, 1.6), 'idler_1030_from_1.4': opa.idler(1.03, 1.4),
           'idler_515_from_0.75': opa.idler(0.515, 0.75), 'dfg_s_i_515_0.75_um': 1/(1/0.75-1/opa.idler(0.515, 0.75)),
           'ipdfg_0.95_1.15_um': 1/(1/0.95-1/1.15)}
# ===== Задача 3: пътища =====
H['P3'] = {lp: {'dL_100mrad_nm': 0.1*lp*1e3/(2*np.pi), 'dtau_100mrad_as': 0.1/(2*np.pi*C.c/(lp*1e-6))*1e18} for lp in (0.8, 1.03)}
H['P3']['thermal_nm'] = 23e-6*0.10*0.1*1e9
H['P3']['thermal_rad_800'] = 2*np.pi*23e-6*0.10*0.1/0.8e-6
H['P3']['thermal_rad_1030'] = 2*np.pi*23e-6*0.10*0.1/1.03e-6
# ===== Задача 4: фаза на сигнала при Δk ≠ 0; BBO 800 -> 1300 nm, L = 2 mm, 50 GW/cm², ΔkL = π =====
lp, ls = 0.8, 1.3; li = opa.idler(lp, ls); th = opa.bbo_typeI_theta(lp, ls)
npp, nss, nii = opa.n_bbo_eth(lp, th), opa.n_bbo_o(ls), opa.n_bbo_o(li); deff = opa.bbo_deff_I(th)
L = 2e-3; dk = np.pi/L
def phis(Ip):
    G = opa.Gamma(lp, ls, npp, nss, nii, deff, Ip); g = np.sqrt(G**2-(dk/2)**2)
    return np.angle((np.cosh(g*L) - 1j*dk/(2*g)*np.sinh(g*L))*np.exp(1j*dk*L/2)), G*L, g*L
p0, GL, gL = phis(50e13)
H['P4'] = {'GammaL': GL, 'gL': gL, 'phi_s_rad': p0,
           'dphi_s_mrad_per_pct': (phis(50.5e13)[0]-phis(49.5e13)[0])/2*1e3,
           'phi_i_rad': np.pi/2+np.pi/2}
# ===== Задача 5: FTSI =====
H['P5'] = {'fringe_nm': (0.53e-6)**2/(C.c*250e-15)*1e9}
json.dump(H, open('results12_hw.json', 'w'), indent=1, default=float)
import pprint; pprint.pprint(H)
