"""Лекция 12, Стабилизация на фазата (CEP). КЪМ ЧЕТИВОТО.
Числата в четивото на лекция 12.

A: дължини за 2π приплъзване; B: гребен; C: аритметика на отместванията (конфигурации A–C);
D: пътища и CEP на допълнителната вълна; E: фаза на OPA срещу интензивността;
F: тест на f–2f; G: шумов бюджет; H: клинове; I: малко цикли.
Записва results12.json. Използва cep12.py и opa.py.

Пускане (от папката на лекцията): python chetivo_chisla.py
"""
import json, numpy as np
import opa, cep12 as C

R = {}
c = C.c

# ===== A. Дължини за приплъзване на CEP с 2π =====
R['L2pi'] = {}
for name, nf in C.MEDIA.items():
    R['L2pi'][name] = {}
    for l in (0.8, 1.03, 2.0):
        R['L2pi'][name][str(l)] = {'n': float(nf(l)), 'ng': float(C.ng(nf, l)),
                                  'dndl_per_um': float(C.dndl(nf, l)), 'L2pi_um': float(C.L2pi(nf, l))}
# air in metres for clarity
R['L2pi_air_m'] = {str(l): C.L2pi(C.n_air, l)*1e-6 for l in (0.8, 1.03, 2.0)}

# ===== B. Гребен: приплъзване на фазата за един импулс =====
frep, f0 = 80e6, 20e6
R['comb'] = {'frep': frep, 'f0': f0, 'dphi_per_pulse_rad': 2*np.pi*f0/frep}
# pulse picking: after the regenerative amplifier at 1 kHz every N-th pulse; f0 = frep/4 -> every 4th pulse identical
R['comb']['f0_quarter_dphi'] = 2*np.pi*0.25

# ===== C. Аритметика на отместванията (в единици f0): конфигурация -> (напомпване, сигнал, доп. вълна, DFG s–i) =====
cfg = {
 'A: напомпване w0, бял континуум от w0': (1, 1),
 'B: напомпване 2w0, бял континуум от w0': (2, 1),
 'C: напомпване 2w0, бял континуум от 2w0': (2, 2),
}
R['offsets'] = {k: {'pump': p, 'signal': s, 'idler': p - s, 'dfg_s_minus_i': s - (p - s)} for k, (p, s) in cfg.items()}

# ===== D. Разлика в пътищата -> CEP на допълнителната вълна: Δφ = 2π ΔL / λp =====
R['path'] = {}
for lp in (0.4, 0.515, 0.8, 1.03):
    R['path'][str(lp)] = {'rad_per_nm': 2*np.pi/(lp*1e3), 'dL_for_100mrad_nm': 0.1*lp*1e3/(2*np.pi),
                          'rad_per_fs': 2*np.pi*c/(lp*1e-6)*1e-15}
# thermal example: arm difference 10 cm on aluminium (alpha 23e-6 /K), dT = 0.1 K
alpha, dLarm, dT = 23e-6, 0.10, 0.1
dL = alpha*dLarm*dT
R['thermal'] = {'alpha': alpha, 'dL_arm_m': dLarm, 'dT': dT, 'dL_nm': dL*1e9,
                'dphi_800_rad': 2*np.pi*dL/0.8e-6, 'dphi_1030_rad': 2*np.pi*dL/1.03e-6}

# ===== E. Фаза на OPA срещу интензивността на напомпването: BBO тип I, 800 -> 1300 + 2080 nm =====
lp, ls = 0.8, 1.3
li = opa.idler(lp, ls)
th = opa.bbo_typeI_theta(lp, ls)
npp, nss, nii = opa.n_bbo_eth(lp, th), opa.n_bbo_o(ls), opa.n_bbo_o(li)
deff = opa.bbo_deff_I(th)
L = 2e-3
Ip = 50e13   # 50 GW/cm^2
Gam = opa.Gamma(lp, ls, npp, nss, nii, deff, Ip)
R['opa'] = {'lp': lp, 'ls': ls, 'li': li, 'theta_deg': np.degrees(th), 'deff_pmV': deff*1e12,
            'L_mm': L*1e3, 'Ip_GWcm2': Ip/1e13, 'Gamma_per_mm': Gam*1e-3, 'GammaL': Gam*L}

def phases(scale, dkL, seedfrac):
    Y = C.opa_complex(lp, ls, npp, nss, nii, deff, Ip*scale, Ip*seedfrac, L, dk=dkL/L)
    Ap, As, Ai = Y
    G = C.intensity(As, nss)/(Ip*seedfrac)
    return np.angle(Ai), np.angle(As), G, (C.intensity(As, nss)+C.intensity(Ai, nii)-Ip*seedfrac)/(Ip*scale)

R['opa_phase'] = {}
for seed in (1e-7, 1e-3):
    for dkL in (-np.pi, 0.0, np.pi):
        p0 = phases(1.0, dkL, seed); pp = phases(1.01, dkL, seed); pm = phases(0.99, dkL, seed)
        dpi = np.angle(np.exp(1j*(pp[0]-pm[0])))/2   # rad per 1 %
        dps = np.angle(np.exp(1j*(pp[1]-pm[1])))/2
        R['opa_phase'][f'seed{seed:g}_dkL{dkL/np.pi:+.0f}pi'] = {
            'G': p0[2], 'eta': p0[3], 'phi_i_rad': float(p0[0]), 'phi_s_rad': float(p0[1]),
            'dphi_i_mrad_per_pct': dpi*1e3, 'dphi_s_mrad_per_pct': dps*1e3}
# analytic undepleted check: idler phase = pi/2 + dkL/2 (phis=phip=0)
R['opa_phase']['analytic_idler_phase_dkL_pi'] = np.pi/2 + np.pi/2

# ===== F. Тест на извличането на фазата с f–2f =====
true = np.linspace(0, 2*np.pi, 13)[:-1]
ret = []
for ph in true:
    lam, S = C.f2f_spectrum(ph, tau=250e-15)
    ret.append(C.ftsi_phase(lam, S, tau_guess=250e-15))
ret = np.unwrap(np.array(ret))
dret = -(ret - ret[0])     # beat term contains -phi_CE
R['f2f'] = {'max_err_mrad': float(np.max(np.abs(np.angle(np.exp(1j*(dret-(true-true[0])))))))*1e3}
# with 2 % noise
rng = np.random.default_rng(3)
errs = []
for ph in true:
    lam, S = C.f2f_spectrum(ph, tau=250e-15, noise=0.02, rng=rng)
    errs.append(C.ftsi_phase(lam, S, tau_guess=250e-15))
errs = -(np.unwrap(np.array(errs)) - np.unwrap(np.array(errs))[0]) - (true - true[0])
R['f2f']['rms_err_noise2pct_mrad'] = float(np.std(np.angle(np.exp(1j*errs))))*1e3
# fringe period in the window for tau = 250 fs at 530 nm: dlambda = lambda^2/(c tau)
R['f2f']['fringe_period_nm'] = (0.53e-6)**2/(c*250e-15)*1e9

# ===== G. Шумов бюджет на CEP (пример): енергия на напомпването 0,5 % rms, път 5 nm rms =====
coup_wlc = 0.128   # rad per 1 % energy (hollow-fibre f-2f, Wang et al. 2009) -- order of magnitude only
dLrms_nm = 5.0
n2 = 5.1e-20   # BBO at 800 nm, m^2/W (Bache et al. 2013, as in lecture 07)
Bp = 2*np.pi/(lp*1e-6)*n2*Ip*L
Bxi = 2*2*np.pi/(li*1e-6)*n2*Ip*L
R['kerr'] = {'n2': n2, 'B_pump_rad': Bp, 'XPM_idler_rad': Bxi, 'est_mrad_per_pct': 0.01*(Bp/2+Bxi)*1e3}
budget = {
  'WLC (0.128 rad/%) x 0.5 %': coup_wlc*0.5,
  'path 5 nm rms @800': 2*np.pi*dLrms_nm/800,
  'Kerr in OPA x 0.5 %': 0.005*(Bp/2+Bxi),
  'OPA chi2 (plane wave)': 0.0,
}
budget['total_rss'] = float(np.sqrt(sum(v**2 for v in budget.values())))
R['budget'] = budget

# ===== H. Вкарване на клин за 2π при 800 и 2000 nm, стопен кварц и BBO =====
R['wedge'] = {'FS_800_um': C.L2pi(C.n_fs, 0.8), 'FS_2000_um': C.L2pi(C.n_fs, 2.0)}
# wedge with apex angle 2.8 deg: transverse travel for 2 pi
a = np.radians(2.8)
R['wedge']['travel_FS_800_mm'] = C.L2pi(C.n_fs, 0.8)/np.tan(a)*1e-3

# ===== I. Импулси от малко цикли: период на трептене =====
R['cycle_fs'] = {str(l): l*1e-6/c*1e15 for l in (0.8, 1.03, 2.0, 3.2)}

json.dump(R, open('results12.json', 'w'), indent=1, ensure_ascii=False, default=float)
import pprint; pprint.pprint(R, width=140)
