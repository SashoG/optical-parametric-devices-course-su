"""Лекция 5, Вътрешнорезонаторни ОПО. КЪМ ЧЕТИВОТО И ЗАДАЧИТЕ.
Числата в четивото и в отговорите на задачи 1–5.

Пример от текста: Nd:YVO4 + PPLN ICSRO (Stothard et al. 1998; Turnbull 1999, гл. 5).
З1: вътрешнорезонаторна мощност; З2: над прага; З3: оптимален праг;
З4: релаксационни трептения; З5: потискане с удвояване.
Записва results05.json. Използва icopo.py.

Пускане (от папката на лекцията): python chetivo_i_zadachi_chisla.py
"""
import json, numpy as np
from icopo import *
R = {}
# ===== Четиво, разд. „Пример: Nd:YVO4 и PPLN“ (Stothard et al. 1998; Turnbull 1999, гл. 5) =====
Pd_thL, Pc1, Pth, Lp = 0.060, 18.0, 3.3, 0.02
lp, ls = 1.064, 1.55
li = 1 / (1 / lp - 1 / ls)
Psat = Pc1 / (1 / Pd_thL - 1); x = Pth / Psat; eta_s = Lp * Psat / Pd_thL
R.update(li=li, Psat=Psat, x=x, eta_s=eta_s, Pd_thOPO=(1 + x) * Pd_thL, ratio_i=lp / li)
# ===== Задача 1: вътрешнорезонаторна мощност, сравнение с лазер с изходно огледало =====
R['Pc_1W_model'] = Psat * (1 / Pd_thL - 1)
R['Pout_T2_1W'] = laser_out(1.0, Pd_thL, Psat, Lp, 0.02)
R['Pc_T2_1W'] = R['Pout_T2_1W'] / 0.02
R['Topt_1W'], R['Popt_1W'] = laser_opt(1.0, Pd_thL, Psat, Lp)
R['Pc_ratio'] = R['Pc_1W_model'] / R['Popt_1W']
# ===== Задача 2: над прага =====
for Pd in (0.31, 0.5, 1.0):
    Pc, PDC, Pi, Ps = icsro(Pd, Pd_thL, Psat, Pth, Lp, lp, li)
    R[f'PDC_{Pd}'], R[f'Pi_{Pd}'], R[f'Ps_{Pd}'] = PDC, Pi, Ps
    R[f'Popt_{Pd}'] = laser_opt(Pd, Pd_thL, Psat, Lp)[1]
    R[f'S0_{Pd}'] = steady(Pd / Pd_thL, x)[2]
    R[f'depl_{Pd}'] = steady(Pd / Pd_thL, x)[2] * Lp   # pump fraction converted per pass
# проверка с точното изчерпване при плоски вълни: N = Ψ²/sin²Ψ, η = S·L_p
eta = R['depl_1.0']; Psi = np.arcsin(np.sqrt(eta)); R['N_exact_1W'] = Psi**2 / np.sin(Psi)**2
# ===== Задача 3: оптимален праг =====
for Pd in (0.5, 1.0):
    s = Pd / Pd_thL; xo = np.sqrt(s) - 1
    R[f'xopt_{Pd}'] = xo; R[f'Pthopt_{Pd}'] = xo * Psat
    R[f'Lopt_mm_{Pd}'] = 50 * np.sqrt(Pth / (xo * Psat))
R['eff_vs_opt_1W'] = R['PDC_1.0'] / R['Popt_1.0']
R['eff_vs_opt_0.5W'] = R['PDC_0.5'] / R['Popt_0.5']
# допълнителна вълна при оптимума, 0,5 W, Pth = 3,3 W: сравнение
# ===== Задача 4: релаксационни трептения при sigma = 12 =====
tu, tp, ts = 98e-6, 2 * 0.20 / 3e8 / Lp, 2 * 0.15 / 3e8 / 0.006
R.update(tu=tu, tp=tp, ts=ts)
sig = 12.0; R['Pd_sig12'] = sig * Pd_thL
def osc(r):
    c = [z for z in r if abs(z.imag) > 0]
    return (1 / abs(c[0].real), abs(c[0].imag) / 2 / np.pi) if c else (None, None)
R['laser_tau'], R['laser_f'] = osc(roots_laser(sig, tu, tp))
R['icsro_tau'], R['icsro_f'] = osc(roots(sig, x, tu, tp, ts))
R['icsro_shg05_tau'], R['icsro_shg05_f'] = osc(roots(sig, x, tu, tp, ts, 0.05))
P0, n0, S0 = steady(sig, x)
R['n0_12'], R['S0_12'] = n0, S0
R['gamma_approx'] = (1 + x) / (2 * tu) * n0 * x * ts / (n0 * x * ts + S0 * tu)
R['omega_approx_f'] = np.sqrt(S0 / (tp * ts) + n0 * x / (tu * tp)) / 2 / np.pi
R['laser_gamma_formula'] = sig / (2 * tu); R['laser_f_formula'] = np.sqrt((sig - 1) / (tu * tp) - (sig / (2 * tu))**2) / 2 / np.pi
for name, t_u in (('Ti', 3.2e-6), ('VECSEL', 5e-9)):
    r = roots(sig, x, t_u, tp, ts)
    R[name + '_roots'] = [[z.real, z.imag] for z in r]
    R[name + '_tau'], R[name + '_f'] = osc(r)
# ===== Задача 5: най-малко eps за затихване 1/γ < 10 µs и цената в мощност =====
for eps in np.linspace(0.001, 0.05, 2000):
    t_, f_ = osc(roots(sig, x, tu, tp, ts, eps))
    if t_ is not None and t_ < 10e-6:
        R['eps_min'] = eps; R['eps_min_formula'] = 2 * tp / 10e-6
        R['eps_cost'] = eps / S0
        break
json.dump(R, open('results05.json', 'w'), indent=1, default=float)
for k, v in R.items():
    print(k, v)
