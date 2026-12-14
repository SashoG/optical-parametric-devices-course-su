"""Лекция 14, Терахерцово лъчение. КЪМ ЧЕТИВОТО И ЗАДАЧИТЕ.
Числата в четивото и в отговорите на задачите на лекция 14.

Единици и предел по Manley–Rowe, таблица с показатели, съгласувани дължини на вълната
при 1 THz, наклон на фронта в LN, ред на многофотонното поглъщане, поле при оптично
изправяне, електрооптично отчитане, двуцветна плазма.
Записва results14.json. Използва thz14.py.

Пускане (от папката на лекцията): python chetivo_i_zadachi_chisla.py
"""
import json, numpy as np
import thz14 as T
R = {}
c = T.c
# ===== Задача 1 и четиво: единици (THz, cm⁻¹, meV, µm) =====
for nu in [1, 30]:
    R[f'units_{nu}THz'] = dict(lam_um=c/(nu*1e12)*1e6, wn_cm=nu*1e12/c/100, meV=T.h*nu*1e12/T.e*1e3,
                               K=T.h*nu*1e12/T.kB, period_ps=1/nu)
# предел по Manley–Rowe (квантова ефективност)
R['MR_1THz'] = {str(l): T.manley_rowe(l, 1.0) for l in [0.8, 1.03, 1.55, 1.95, 3.9]}
R['MR_3THz'] = {str(l): T.manley_rowe(l, 3.0) for l in [0.8, 1.03, 1.55, 1.95, 3.9]}
# максимум на спектъра
R['nu_peak'] = {str(t): T.nu_peak_matched(t) for t in [30, 50, 100, 150]}
# ===== Четиво, разд. „Избор на кристал“: таблица с показатели (групов в оптичната област, THz) =====
tab = {}
for nm, lams in [('ZnTe', [0.8, 1.03, 1.55, 1.95, 3.9]), ('GaP', [0.8, 1.03, 1.55, 1.95, 3.9]),
                 ('GaAs', [1.03, 1.55, 1.95, 3.9])]:
    tab[nm] = dict(nT1=float(T.n_thz(nm, 1.0)), nT2=float(T.n_thz(nm, 2.0)),
                   a1=float(T.alpha_thz(nm, 1.0)/100), a2=float(T.alpha_thz(nm, 2.0)/100),
                   ninf=float(np.sqrt(T.THZ[nm][0])),
                   rows={str(l): dict(n=float(T.NOPT[nm](l)), ng=float(T.n_group(T.NOPT[nm], l)),
                                      lc1_mm=float(T.coh_length(nm, l, 1.0)*1e3),
                                      lc2_mm=float(T.coh_length(nm, l, 2.0)*1e3),
                                      tilt1=float(np.degrees(np.arccos(min(1, T.n_group(T.NOPT[nm], l)/T.n_thz(nm, 1.0))))))
                         for l in lams})
R['tab'] = tab
# ===== Задачи 2–3 и четиво: съгласувана дължина на вълната при 1 THz =====
from scipy.optimize import brentq
R['lam_match_1THz'] = {nm: brentq(lambda l: T.n_group(T.NOPT[nm], l) - T.n_thz(nm, 1.0), lo, 3.0)
                       for nm, lo in [('ZnTe', 0.6), ('GaP', 0.6), ('GaAs', 1.0)]}
# ===== Задача 4: ъгъл на наклона на импулсния фронт в LiNbO3 =====
R['LN'] = {str(l): dict(ng=float(T.n_group(T.n_ln, l)), tilt=float(T.tilt_angle('LN', l, T.N_THZ_LN))) for l in [0.8, 1.03, 1.55]}
# ред на многофотонното поглъщане
R['mpa'] = {k: {str(l): int(T.mpa_order(v, l)) for l in [0.8, 1.03, 1.55, 1.95, 3.9]} for k, v in T.EG.items()}
R['mpa_edges'] = {k: {str(N): 1.23984193*N/v for N in range(2, 6)} for k, v in T.EG.items()}
# ===== Четиво: оценка на пиковото поле при оптично изправяне (плоска вълна, съгласуване, без поглъщане) =====
d_znte = T.n_znte(0.8)**4*4.0/4   # pm/V, |d| = n^4 r41/4
tau = 100e-15; I0 = 10e9*1e4; L = 1e-3
dIdt = I0*np.sqrt(8*np.log(2))*np.exp(-0.5)/tau
E_pk = L*d_znte*1e-12/(eps0 := T.eps0)/T.n_znte(0.8)/T.n_thz('ZnTe', 1.0)/c**2*dIdt
R['OR_est'] = dict(d_pmV=float(d_znte), dIdt=dIdt, E_kVcm=float(E_pk/1e5), I0_GWcm2=10, tau_fs=100, L_mm=1)
# ===== Задача 5 и четиво: електрооптично отчитане =====
n0 = float(T.n_znte(0.8))
R['EO'] = dict(n0=n0, r41=4.0, dphi_10kVcm_1mm=float(T.eo_phase(0.8, n0, 4.0, 1e6, 1e-3)),
               E_halfpi_kVcm=float(np.pi/2/T.eo_phase(0.8, n0, 4.0, 1e5, 1e-3)*1))
# ===== Четиво, разд. „Двуцветна плазма“ =====
ph = np.linspace(0, 2*np.pi, 73)
J = {}
for lam in [0.8, 1.8, 3.9]:
    J[str(lam)] = [T.two_colour_current(lam, 5e13, 60, p)[0] for p in ph]
Jmax = {str(lam): T.two_colour_max(lam, 5e13, 60) for lam in [0.8, 1.2, 1.8, 2.4, 3.0, 3.9]}   # (max |J|, phi of max)
R['twocolour'] = dict(phi=list(ph), J=J, ion=T.two_colour_current(0.8, 5e13, 60, np.pi/2)[1],
                      Jmax={k: v[0] for k, v in Jmax.items()}, phi_max_over_pi={k: v[1]/np.pi for k, v in Jmax.items()},
                      J_phi0_rel={str(lam): abs(J[str(lam)][0])/Jmax[str(lam)][0] for lam in [0.8, 1.8, 3.9]},
                      ratio_18=Jmax['1.8'][0]/Jmax['0.8'][0],
                      ratio_39=Jmax['3.9'][0]/Jmax['0.8'][0])
json.dump(R, open('results14.json', 'w'), indent=1, default=float)
if __name__ == '__main__':
    import pprint; S = dict(R); S.pop('twocolour'); pprint.pprint(S, width=150)
    print('ratios', R['twocolour']['ratio_18'], R['twocolour']['ratio_39'], 'ion', R['twocolour']['ion'], 'phi_max/pi', R['twocolour']['phi_max_over_pi'], 'J(0)/Jmax', R['twocolour']['J_phi0_rel'])
