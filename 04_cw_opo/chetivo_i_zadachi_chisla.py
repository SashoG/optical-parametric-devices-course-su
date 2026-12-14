"""Лекция 4, Непрекъснати ОПО. КЪМ ЧЕТИВОТО И ЗАДАЧИТЕ.
Числата в четивото и в отговорите на задачи 1–6.

З1: прагове на резонаторните конфигурации; З2: период и температурна пренастройка;
З3: температурна приемлива ширина; З4: ширина на усилването и модове; З6: изходна мощност.
Плюс числата от текста (пример по Breunig, правило на Miller) и тези за фиг. 2.
Записва results.json, който се чете от chetivo_figuri.py. Използва mgoln.py.

Пускане (от папката на лекцията): python chetivo_i_zadachi_chisla.py
"""
import sys, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # mgoln.py
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from mgoln import *

R = {}
lp, ls = 1.064, 1.550
li = idler(lp, ls); R['li'] = li
# ===== Задача 2: период и температурна пренастройка =====
T0 = 100.0
Lam = qpm_period(lp, ls, T0); R['Lam100'] = Lam
Lam25 = Lam/(1+ALPHA*(T0-25)+BETA*(T0-25)**2); R['Lam_room_design'] = Lam25
s110 = signal_for(lp, Lam25, 110.0); R['ls110'] = s110; R['li110'] = idler(lp, s110)
s110n = signal_for(lp, Lam, 110.0, expand=False); R['li110_noexp'] = idler(lp, s110n)
# скорост на пренастройка
s101 = signal_for(lp, Lam25, 101.0); s099 = signal_for(lp, Lam25, 99.0)
R['dli_dT_nm'] = (idler(lp,s101)-idler(lp,s099))/2*1e3
R['dls_dT_nm'] = (s101-s099)/2*1e3
nu = lambda l: c/(l*1e-6)
R['dnui_dT_GHz'] = (nu(idler(lp,s101))-nu(idler(lp,s099)))/2/1e9
# ефект на разширението 25 -> 150 °C
for e in (True, False):
    s = signal_for(lp, Lam25 if e else Lam, 150.0, expand=e)
    R['li150_'+('exp' if e else 'noexp')] = idler(lp, s)
# ===== Задача 3: температурна приемлива ширина (фиксирани λs, λi) =====
def acc(L_m, T0=100.0):
    Ts = np.linspace(T0-10, T0+10, 200001)
    d = dk_um(lp, ls, Ts) - 2*np.pi/period(Lam25, Ts)
    s = np.sinc(d*L_m*1e6/2/np.pi)**2
    w = Ts[s >= 0.5]; return w[-1]-w[0], Ts, s
for L in (0.01, 0.03, 0.05):
    R[f'dT_FWHM_{int(L*1e3)}mm'] = acc(L)[0]
d1 = (dk_um(lp, ls, 100.5) - 2*np.pi/period(Lam25,100.5) - dk_um(lp, ls, 99.5) + 2*np.pi/period(Lam25,99.5))
R['ddk_dT_per_m'] = d1*1e6
# ===== Задача 4: ширина на усилването, модове, пренастройка с напомпването =====
for L in (0.01, 0.05):
    R[f'BW_GHz_{int(L*1e3)}mm'] = gain_bw_Hz(lp, ls, T0, L)/1e9
R['ng_s'] = ng(ls, T0); R['ng_i'] = ng(li, T0); R['ng_p'] = ng(lp, T0)
R['n_p'], R['n_s'], R['n_i'] = ne(lp,T0), ne(ls,T0), ne(li,T0)
Lopt = 0.60  # оптична дължина на пръстеновиден резонатор, m
R['FSR_MHz'] = c/Lopt/1e6
R['modes_in_BW'] = R['BW_GHz_50mm']*1e3/R['FSR_MHz']
dnu = 1e9; nu_i = nu(li); R['dli_pm_for_1GHz'] = li*1e6*dnu/nu_i*1e-6*1e3  # nm -> pm below
R['dli_pm_for_1GHz'] = (li*1e-6)**2*dnu/c*1e12
# ===== Задача 1: прагове на SRO, PRSRO, DRO =====
d33 = 20.3e-12; deff = 2/np.pi*d33; R['deff'] = deff
L = 0.05; w = 80e-6
Aeff = np.pi*(w**2+w**2)/2; R['Aeff'] = Aeff
R['b_conf_mm'] = 2*np.pi*ne(lp,T0)*w**2/(lp*1e-6)*1e3
R['Pth_SRO'] = Pth_SRO(lp, ls, T0, deff, L, Aeff, 0.02)
R['Pth_DRO'] = R['Pth_SRO']*0.02/4
R['G_per_W'] = Gamma2_per_W(lp, ls, T0, deff, Aeff)*L**2
Tp, Vp = 0.04, 0.01
R['PE_factor'] = 4*Tp/(Tp+Vp)**2
R['Pth_PESRO'] = R['Pth_SRO']/R['PE_factor']
R['Pth_TRO'] = R['Pth_DRO']/R['PE_factor']
# ===== Задача 6: изходна мощност при N = 2 (плоски вълни), изчерпване sin²Ψ =====
Psi = brentq(lambda x: x**2/np.sin(x)**2-2.0, 1e-3, np.pi/2); R['dep_N2'] = np.sin(Psi)**2; R['Psi_N2'] = Psi
Pp6 = 2.0*R['Pth_SRO']; R['P6_pump'] = Pp6
R['P6_idler'] = lp/li*R['dep_N2']*Pp6                      # P_i = (omega_i/omega_p) eta P_p
R['P6_signal_gen'] = lp/ls*R['dep_N2']*Pp6
R['P6_signal_out'] = R['P6_signal_gen']*0.015/0.02          # T_s = 1,5 %, l_s = 2 %
R['P6_signal_intra'] = R['P6_signal_gen']/0.02
R['Pp_full_depletion'] = np.pi**2/4*R['Pth_SRO']
# ===== Четиво: числа от текста =====
# поглъщане на сигнала 5 % (0,01 1/cm в 5 cm) към l_s = 2 %: множител на прага
R['thr_factor_abs5'] = (0.02+0.05)/0.02
# Breunig: T_p = V_p = 4 % -> B = 25 (срещу 64 в табл. 1)
R['B_Breunig'] = 4*0.04/(0.04+0.04)**2
# температурна стабилност за 1 GHz (обща ширина)
R['dT_mK_for_1GHz'] = 1e3/R['dnui_dT_GHz']
# правило на Miller за d33 (5 % MgO:LN), chi = n_e^2 - 1
chi = lambda l: ne(l, T0)**2 - 1
shg = lambda l: chi(l/2)*chi(l)**2
proc = chi(lp)*chi(ls)*chi(li)
R['Miller_25_to_1313'] = 25.0*shg(1.313)/shg(lp)
R['Miller_25_to_proc'] = 25.0*proc/shg(lp)
R['Miller_203_to_proc'] = 20.3*proc/shg(1.313)
R['Pth_SRO_Miller203'] = R['Pth_SRO']*(20.3/R['Miller_203_to_proc'])**2
# ===== Четиво, фиг. 2: пример по Breunig, плоски вълни =====
def Pth_plane(d, Lc, A, n=2.0, l_s=1.5e-6, l_i=3e-6):
    return c*eps0*n**3*l_s*l_i*A/(8*np.pi**2*d**2*Lc**2)
R['Breunig_SRO_10pm'] = Pth_plane(10e-12, 0.02, 8000e-12)*0.02
json.dump(R, open(os.path.join(HERE, 'results.json'), 'w'), indent=1, ensure_ascii=False)
for k,v in R.items(): print(k, v)
