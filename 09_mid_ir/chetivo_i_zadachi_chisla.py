"""Лекция 9, Средна ИЧ област. КЪМ ЧЕТИВОТО И ЗАДАЧИТЕ.
Числата в четивото и в отговорите на задачи 1–5.

Раздели 1–7: граници по Manley–Rowe и тандем, Γ при 10 MW/cm², периоди на QPM,
граница от TPA, силно поле, пример с CH4, проверки на текста.
Раздел 8 (ключ 'problems' в json): числата за задачи 2–5.
Записва results09.json. Използва mir09.py и mat07.py.

Пускане (от папката на лекцията): python chetivo_i_zadachi_chisla.py
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # mir09.py and mat07.py are in this folder
import mir09 as m
R = {}
MW = 1e10   # 1 MW/cm^2 in W/m^2

# ===== Четиво, 1: граници по Manley–Rowe =====
R['eta'] = {f'{lp}->{li}': m.eta_idler_max(lp, li) for lp, li in
            [(1.064, 3.3), (1.064, 4.0), (1.064, 6.45), (2.09, 4.0), (2.09, 6.45), (2.09, 8.0)]}
# тандем: първо стъпало при израждане (2 фотона на 2,128 µm от един фотон на напомпването), после 2,128 -> 6,45 µm
R['eta_tandem_1064_2128_645'] = 1.0*(2.128/6.45)
R['eta_direct_signal_share_1064_645'] = 1.064/m.signal(1.064, 6.45)

# ===== Четиво, 2: Γ при 10 MW/cm² за типични случаи =====
I = 10*MW
def case_ppln(lp, li):
    ls = m.signal(lp, li); n = [m.ln_n(x) for x in (lp, ls, li)]
    return dict(n=n, deff=m.DEFF_PPLN, Lam=m.ppln_period(lp, li), G=m.Gamma(lp, li, *n, m.DEFF_PPLN, I))
def case_zgp(lp, li):
    th = m.zgp_theta_I(lp, li); ls = m.signal(lp, li)
    n = [m.zgp_o(lp), m.zgp_ne_theta(ls, th), m.zgp_ne_theta(li, th)]
    d = m.zgp_deff_I(th)
    return dict(n=n, deff=d, theta=np.degrees(th), rho_mrad=1e3*abs(m.zgp_walkoff_e(li, th)),
                rho_s_mrad=1e3*abs(m.zgp_walkoff_e(ls, th)), G=m.Gamma(lp, li, *n, d, I))
def case_gaas(lp, li):
    ls = m.signal(lp, li); n = [m.gaas_n(x) for x in (lp, ls, li)]
    return dict(n=n, deff=m.DEFF_OPGAAS, Lam=m.gaas_period(lp, li), G=m.Gamma(lp, li, *n, m.DEFF_OPGAAS, I))
def case_lgs(lp, li):
    ph, d, n = m.lgs_pm(lp, li)
    return dict(n=n, deff=d, phi=np.degrees(ph), G=m.Gamma(lp, li, *n, d, I))
cases = {'PPLN_1064_3.5': case_ppln(1.064, 3.5), 'PPLN_1064_4.0': case_ppln(1.064, 4.0),
         'ZGP_2090_4.0': case_zgp(2.09, 4.0), 'ZGP_2090_4.5': case_zgp(2.09, 4.5), 'ZGP_2090_8.0': case_zgp(2.09, 8.0),
         'GaAs_2090_8.0': case_gaas(2.09, 8.0), 'GaAs_2090_4.18': case_gaas(2.09, 4.18),
         'LGS_1064_6.45': case_lgs(1.064, 6.45), 'LGS_1064_4.0': case_lgs(1.064, 4.0)}
for k, v in cases.items():
    v['G_cm'] = v.pop('G')/100
    lp = 1.064 if '1064' in k else 2.09; li = float(k.split('_')[-1])
    ls = m.signal(lp, li)
    v['ls'] = ls
    # относителен праг на SRO (плоски вълни, еднаква площ, дължина, загуби): ~ n_p n_s n_i λs λi / deff²
    v['thr_rel'] = np.prod(v['n'])*ls*li/v['deff']**2
ref = cases['PPLN_1064_3.5']['thr_rel']
for v in cases.values(): v['thr_rel'] /= ref
R['cases'] = cases

# ===== Четиво, 3: периоди на QPM =====
R['ppln_period'] = {li: m.ppln_period(1.064, li) for li in [3.0, 3.3, 3.5, 4.0, 4.5]}
R['gaas_period'] = {li: m.gaas_period(2.09, li) for li in [4.18, 5.0, 6.0, 8.0, 10.0, 12.0]}
R['zgp_theta'] = {li: np.degrees(m.zgp_theta_I(2.09, li)) for li in [3.5, 4.0, 4.18, 4.5, 5.0, 6.0, 8.0]}

# ===== Четиво, 4: граница от двуфотонно поглъщане (Eg от лекция 7 / Tian 2021: ZGP 2,2, GaAs 1,42, LGS 3,76 eV) =====
R['tpa'] = {k: m.tpa_limit_um(E) for k, E in [('ZGP', 2.2), ('GaAs', 1.42), ('LGS', 3.76), ('GaP', 2.26)]}

# ===== Четиво, 5: силно поле (пондеромоторна енергия) =====
R['Up'] = {lam: m.Up_eV(1e14, lam) for lam in [0.8, 1.03, 2.0, 3.2, 4.0]}
R['HHG_cutoff_Ar'] = {lam: 3.17*m.Up_eV(1e14, lam) + 15.76 for lam in [0.8, 3.2]}

# ===== Четиво, 6: пример за газов анализ: CH4 при 3403,4 nm, σ = 38,5 m²/mol (Koroglu 2018), 296 K, 1 atm =====
sigma = 38.5/6.02214076e23*1e4   # cm^2/molecule
N_air = 101325/(1.380649e-23*296)/1e6   # cm^-3
R['ch4'] = dict(sigma=sigma, N_air=N_air, alphaL_1ppm_10m=sigma*1e-6*N_air*1000,
                absorb_1ppm_10m=1-np.exp(-sigma*1e-6*N_air*1000))
z = R['cases']['ZGP_2090_4.5']
R['zgp45_La_mm'] = {w: np.sqrt(np.pi)*w/(z['rho_mrad']*1e-3) for w in [0.05, 0.3]}
R['Up_coeff'] = m.Up_eV(1, 1.0)
R['csp_review'] = dict(eta_idler=0.47/21.4, limit=1.064/6.2, quantum=(0.47/21.4)/(1.064/6.2))

# ===== Четиво, 7: проверки на твърдения в текста =====
# Γ² при фиксирано λi/λp: напомпване 1,064 срещу 2,128 µm (същите n, deff) -> отношение 4
g1 = m.Gamma(1.064, 3.5, 2.1, 2.1, 2.1, 10.0, I)**2; g2 = m.Gamma(2.128, 7.0, 2.1, 2.1, 2.1, 10.0, I)**2
R['Gamma2_ratio_1um_vs_2um_same_ratio'] = g1/g2
R['zgp_theta_range'] = {li: np.degrees(m.zgp_theta_I(2.09, li)) for li in (4.2, 9.0)}
R['thr_ratio_vs_ppln'] = {k: 1/cases[k]['thr_rel'] for k in ('ZGP_2090_4.0', 'ZGP_2090_8.0', 'GaAs_2090_8.0')}
# ===== Задачи 2–5 (параметрите са различни от тези в текста); ключ "problems" в json =====
P = {}
P['p2'] = dict(ppln=case_ppln(1.064, 4.0), zgp=case_zgp(2.09, 5.0))
for k in ('ppln', 'zgp'):
    v = P['p2'][k]; lp = 1.064 if k == 'ppln' else 2.09; li = 4.0 if k == 'ppln' else 5.0
    v['ls'] = m.signal(lp, li); v['G_cm'] = v.pop('G')/100; v['nnn'] = float(np.prod(v['n']))
    v['lsli_m2'] = v['ls']*li*1e-12; v['FOM'] = v['deff']**2/np.prod(v['n'])
P['p2']['G_ratio'] = P['p2']['zgp']['G_cm']/P['p2']['ppln']['G_cm']
P['p2']['thr_ratio'] = (P['p2']['ppln']['G_cm']/P['p2']['zgp']['G_cm'])**2
z6 = case_zgp(2.09, 6.0); z6['ls'] = m.signal(2.09, 6.0); z6['G_cm'] = z6.pop('G')/100
z6['no'] = [m.zgp_o(x) for x in (2.09, z6['ls'], 6.0)]; z6['ne'] = [m.zgp_e(x) for x in (z6['ls'], 6.0)]
z6['La_mm'] = {w: np.sqrt(np.pi)*w/(z6['rho_mrad']*1e-3) for w in (0.05, 0.3)}
P['p3'] = z6
ls10 = m.signal(2.09, 10.0); n10 = [m.gaas_n(x) for x in (2.09, ls10, 10.0)]
P['p4'] = dict(ls=ls10, n=n10, Lam=m.gaas_period(2.09, 10.0), deff=m.DEFF_OPGAAS,
               FOM=m.DEFF_OPGAAS**2/np.prod(n10), FOM_zgp5=P['p2']['zgp']['FOM'])
Ixe = 12.13
P['p5'] = dict(Up={lam: m.Up_eV(1e14, lam) for lam in (0.8, 2.0)}, cutoff_Xe={lam: 3.17*m.Up_eV(1e14, lam) + Ixe for lam in (0.8, 2.0)},
               Up_ratio=(2.0/0.8)**2, eff_ratio=(2.0/0.8)**5.5, I_ion_Xe=Ixe)
R['problems'] = P
json.dump(R, open('results09.json', 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: float(x)))
