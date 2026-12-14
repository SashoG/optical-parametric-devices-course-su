"""Лекция 10, Видима област. КЪМ ЧЕТИВОТО.
Числата в четивото на лекция 10 (използва се и като модул).

Ъгли на синхронизъм на BBO при 355 и 400 nm, периоди на PPKTP, GVM и ширина на лентата,
ns ОПО при 355 nm (праг, ефективност), непрекъснат ОПО при 532 nm.
Записва results10.json. Използва mat07.py и nsopo.py.

Пускане (от папката на лекцията): python chetivo_chisla.py
"""
import json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mat07 as m
from nsopo import NsOPO

c = m.c; eps0 = m.eps0
R = {}
deg = np.degrees
PLANE = {'I': 'yz', 'II': 'xz'}   # BBO: type I phi=90 deg -> |deff|=d22 cos(theta)+..; type II phi=0 -> d22 cos^2(theta)
PL = 'yz'
TYPES = {'I': ('e', 'o', 'o'), 'II': ('e', 'o', 'e')}   # pump first: e -> o + o ; e -> o + e

def bbo_pm(lp, ls, t):
    a = m.pm_angles('BBO', lp, ls, PL, TYPES[t]); return a[0] if a else None

def bbo_par(lp, ls, t, tau_fs=100.0, I_GW=50.0):
    th = bbo_pm(lp, ls, t); li = m.idler(lp, ls); pols = TYPES[t]
    th_, ph = m.angles(PLANE[t], th)
    n = [m.n_and_pol('BBO', l, th_, ph, p)[0] for l, p in zip((lp, ls, li), pols)]
    ng = [m.n_group('BBO', l, th_, ph, p) for l, p in zip((lp, ls, li), pols)]
    d = abs(m.deff('BBO', th_, ph, pols, (lp, ls, li)))
    dsp = (ng[1]-ng[0])/c*1e12; dip = (ng[2]-ng[0])/c*1e12; dsi = (ng[1]-ng[2])/c*1e12   # fs/mm
    rho = m.walkoff_e('BBO', lp, th_, ph, PLANE[t])
    G = m.Gamma(lp, ls, *n, d, I_GW*1e13)                                               # 1/m
    Lqs = tau_fs/max(abs(dsp), abs(dip))                                                 # mm
    # high-gain FWHM bandwidth (lecture 3): dnu = (2 sqrt(ln2)/pi) sqrt(Gamma/L)/|dsi|
    dnu = 2*np.sqrt(np.log(2))/np.pi*np.sqrt(G/(Lqs*1e-3))/(abs(dsi)*1e-15/1e-3)
    dlam = (ls*1e-6)**2*dnu/c*1e9                                                          # nm
    # same gain for all cases: Gamma L = 5 (G = cosh^2 5 = 5.5e3); high-gain bandwidth at that L
    L5 = 5/G; dnu5 = 2*np.sqrt(np.log(2))/np.pi*np.sqrt(G/L5)/(abs(dsi)*1e-12)
    return dict(theta=deg(th), li=li, n=n, deff=d, dsp=dsp, dip=dip, dsi=dsi, rho_mrad=rho*1e3,
                Gamma_cm=G/100, Lqs_mm=Lqs, GL=G*Lqs*1e-3, dnu_THz=dnu/1e12, dlam_nm=dlam,
                L5_mm=L5*1e3, L5_over_Lqs=L5*1e3/Lqs, dnu5_THz=dnu5/1e12, dlam5_nm=(ls*1e-6)**2*dnu5/c*1e9)

def dk_bbo(lp, ls, th, t):
    th_, ph = m.angles(PL, th); return m.dk('BBO', lp, ls, th_, ph, TYPES[t])

# ===== 1. Четиво: ns ОПО с BBO, напомпване 355 nm =====
lp = 0.355
R['355_tuning'] = {}
for t in ('I', 'II'):
    R['355_tuning'][t] = {f'{ls:.2f}': round(deg(bbo_pm(lp, ls, t)), 2)
                          for ls in (0.42, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70) if bbo_pm(lp, ls, t)}
R['355_degeneracy_um'] = 2*lp
for t in ('I', 'II'):
    R[f'355_{t}_500'] = bbo_par(lp, 0.50, t)

def lw_single_pass(lp, ls, t, L_mm):
    """low-gain single-pass FWHM gain bandwidth: dnu = 0.886/(L |dsi|) [Hz]"""
    p = bbo_par(lp, ls, t); return 0.886/(L_mm*abs(p['dsi'])*1e-15)

def lw_angle(lp, ls, t, dtheta):
    """bandwidth from pump divergence dtheta (full angle, rad): dnu = |d dk/d theta| dtheta / (2 pi |dsi|)"""
    th = bbo_pm(lp, ls, t); h = 1e-5
    ddk = (dk_bbo(lp, ls, th+h, t)-dk_bbo(lp, ls, th-h, t))/(2*h)          # 1/m per rad
    p = bbo_par(lp, ls, t); return abs(ddk)*dtheta/(2*np.pi*abs(p['dsi'])*1e-15*1e3)

cm1 = lambda nu: nu/c/100                                                 # Hz -> cm^-1
L_ex = 15.0
for t in ('I', 'II'):
    nu1 = lw_single_pass(lp, 0.5, t, L_ex); nuth = lw_angle(lp, 0.5, t, 0.5e-3)
    R[f'355_{t}_500_lw'] = dict(dnu1_cm=cm1(nu1), dnu1_nm=(0.5e-6)**2*nu1/c*1e9,
                                dnu_div0p5mrad_cm=cm1(nuth))
# N passes during build-up for the ns example (below) -> narrowing 1/sqrt(N)

# ns OPO model (lecture 08), BBO type I 355 -> 500 + 1224 nm
p = R['355_I_500']
opo = NsOPO(0.355e-6, 0.5e-6, tuple(p['n']), p['deff']*1e-12, L_ex*1e-3, 0.05, 0.7, 2.5e-3, 6e-9, nr=24)
R['ns_trt_ns'] = opo.trt*1e9
R['ns_N_in_tau'] = 6e-9/opo.trt
Eth = opo.threshold(); R['ns_Eth_mJ'] = Eth*1e3
Eth_pw = opo.threshold(plane=True); R['ns_Eth_plane_mJ'] = Eth_pw*1e3
R['ns_Fth_peak_Jcm2'] = Eth/(np.pi*(2.5e-3)**2/2)/1e4
R['ns_Ith_peak_MWcm2'] = R['ns_Fth_peak_Jcm2']/(6e-9*1.0645)/1e6
out = {}
for E in (20e-3, 40e-3, 60e-3, 100e-3):
    r = opo.run(E); out[f'{E*1e3:.0f}'] = dict(Es_mJ=r['Es']*1e3, Ei_mJ=r['Ei']*1e3, eta_s=r['Es']/E,
                                                 t_on_ns=r['t_on']*1e9)
R['ns_runs'] = out
R['ns_quantum_limit_s'] = 0.355/0.5
from nsopo import bb_threshold_intensity
Ith, GL = bb_threshold_intensity(0.355e-6, 0.5e-6, tuple(p['n']), p['deff']*1e-12, L_ex*1e-3, 0.05, 0.7, 6e-9)
R['ns_analytic_GL'] = GL; R['ns_analytic_Ith_MWcm2'] = Ith/1e10
R['ns_Gamma_1MW_m'] = p['Gamma_cm']*100*np.sqrt(1e10/5e14)
rho = R['355_I_500']['rho_mrad']*1e-3
R['ns_walkoff_mm'] = rho*L_ex
R['ns_La_mm'] = np.sqrt(np.pi)/2*2.5/rho                           # aperture length sqrt(pi)/2 * w/rho
# build-up passes for 2x threshold and narrowed linewidth
Nb = R['ns_N_in_tau']            # number of passes ~ tau / t_rt (order of magnitude)
for t in ('I', 'II'):
    R[f'355_{t}_500_lw']['dnu_N_cm'] = R[f'355_{t}_500_lw']['dnu1_cm']/np.sqrt(Nb)
R['FSR_cm'] = 1/(2*5.0)                                            # Lopt = 5 cm -> c/(2L) in cm^-1

# SHG of the signal: BBO type I (o + o -> e) cut-off (theta = 90 deg)
def shg_dk(l, th):
    th_, ph = m.angles(PL, th)
    return 2*np.pi*(m.n_and_pol('BBO', l/2, th_, ph, 'e')[0]/(l/2) - 2*m.n_and_pol('BBO', l, th_, ph, 'o')[0]/l)
lcut = brentq(lambda l: shg_dk(l, np.pi/2-1e-6), 0.38, 0.6)
R['BBO_SHG_cutoff_fund_nm'] = lcut*1e3
R['BBO_SHG_theta'] = {f'{l:.2f}': round(deg(brentq(lambda t: shg_dk(l, t), 0.2, np.pi/2-1e-6)), 1) for l in (0.45, 0.5, 0.6, 0.7)}

# ===== 2. Четиво: fs OPA с напомпване 400 nm срещу 800 nm =====
R['400_I_550'] = bbo_par(0.400, 0.55, 'I'); R['400_II_550'] = bbo_par(0.400, 0.55, 'II')
R['800_I_1300'] = bbo_par(0.800, 1.30, 'I')
R['400_tuning_I'] = {f'{ls:.2f}': round(deg(bbo_pm(0.4, ls, 'I')), 2) for ls in (0.46, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75)}

# NOPA magic angle (for the bridge to lecture 11): v_gs = v_gi cos(Omega), alpha = pump-signal angle (internal)
def nopa_alpha(lp, ls):
    li = m.idler(lp, ls); no = lambda l: m.principal_n('BBO', l)[0]
    ngo = lambda l, h=1e-4: no(l)-l*(no(l+h)-no(l-h))/(2*h)
    cO = ngo(li)/ngo(ls); ks, ki = no(ls)/ls, no(li)/li
    kp = np.sqrt(ks**2+ki**2+2*ks*ki*cO); return deg(np.arcsin(ki*np.sqrt(1-cO**2)/kp))
R['NOPA_alpha_400'] = {f'{ls:.2f}': round(nopa_alpha(0.4, ls), 2) for ls in (0.5, 0.55, 0.6, 0.65)}

# coverage of an 800-nm OPA (signal 1.16-1.6 um, idler 1.6-2.6 um) by SHG/SFG
s = np.array([1.156, 1.6]); i = np.array([1.6, 2.6]); p8 = 0.8
cov = {'signal': s, 'idler': i, 'SH signal': s/2, 'SH idler': i/2,
       'SFG s+p': 1/(1/s+1/p8), 'SFG i+p': 1/(1/i+1/p8), 'FH signal': s/4, 'FH idler': i/4}
R['coverage_800'] = {k: [round(float(min(v)), 4), round(float(max(v)), 4)] for k, v in cov.items()}
R['coverage_800_lower_signal'] = 1/(1/0.8-1/2.6)

# ===== 3. Четиво: периоди на QPM (първи ред) за сигнал 650 nm =====
def ktp_period(lp, ls):
    nz = lambda l: m.principal_n('KTP', l)[2]; li = m.idler(lp, ls)
    return 2*np.pi/(2*np.pi*(nz(lp)/lp - nz(ls)/ls - nz(li)/li))
R['PPKTP_period'] = {f'{lp}->{ls}': round(ktp_period(lp, ls), 2) for lp, ls in
                     ((0.532, 0.65), (0.532, 0.92), (0.4, 0.65), (0.355, 0.65), (1.064, 1.55))}
R['PPKTP_period_532_scan'] = {f'{ls:.2f}': round(ktp_period(0.532, ls), 2) for ls in (0.6, 0.65, 0.7, 0.8, 0.9, 1.0)}

# ===== 4. Четиво: непрекъснат SRO с напомпване 532 nm (PPKTP), сигнал 920 nm (-> 460 nm чрез SHG) =====
lp, ls = 0.532, 0.92; li = m.idler(lp, ls)
nz = lambda l: m.principal_n('KTP', l)[2]
d33 = 14.6; deff = 2/np.pi*d33                      # Shoji 1997 @1064 SHG (KTP)
kap = m.Gamma(lp, ls, nz(lp), nz(ls), nz(li), deff, 1.0)**2      # 1/m^2 per W/m^2
L = 0.03; w = 40e-6; Aeff = np.pi*(w**2+w**2)/2
b = 2*np.pi*nz(lp)*w**2/(lp*1e-6)
R['cw'] = dict(li=li, deff=deff, b_mm=b*1e3, Aeff_um2=Aeff*1e12, period=ktp_period(lp, ls))
# quantum limit for blue via SHG of the signal: one blue photon per two pump photons
R['cw']['blue_quantum_limit'] = 0.532/(ls/2)/2

json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results10.json'), 'w'),
          indent=1, ensure_ascii=False, default=float)
for k, v in R.items(): print(k, v)
