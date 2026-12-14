"""Лекция 13, Усилване на чирповани импулси (OPCPA). КЪМ ЧЕТИВОТО.
Числата в четивото на лекция 13.

1: чирп; 2: решетъчни двойки; 3: спектър на засяването; 4: неколинеарен синхронизъм;
5: времеви прозорец на усилване; 6: суперфлуоресценция и контраст; 7: енергиен бюджет.
Записва results13.json. Използва opcpa13.py, sim13.py и mat07.py.

Пускане (от папката на лекцията): python chetivo_chisla.py
"""
import numpy as np, json, opcpa13 as O, mat07 as M
c = O.c; hbar = 1.054571817e-34; R = {}
fs = 1e-15; ps = 1e-12

# --- 1. Чирп: разтягане на гаусов импулс ---
tau0 = 10*fs
for tau in (0.3*ps, 1*ps, 1e3*ps):
    R[f'phi2_10fs_to_{tau/ps:g}ps_fs2'] = O.phi2_for(tau0, tau)/fs**2
R['tau_30fs_phi2_1e7'] = O.tau_stretched(30*fs, 1e7*fs**2)/ps

# Fused silica (Malitson 1965) GVD при 800 nm
def n_fs(l):
    L = l**2
    return np.sqrt(1+0.6961663*L/(L-0.0684043**2)+0.4079426*L/(L-0.1162414**2)+0.8974794*L/(L-9.896161**2))
def beta2(nf, l, h=2e-3):
    w0 = 2*np.pi*c/(l*1e-6); dw = w0*h
    k = lambda w: w*nf(2*np.pi*c/w*1e6)/c
    return (k(w0+dw)-2*k(w0)+k(w0-dw))/dw**2
def beta3(nf, l, h=4e-3):
    w0 = 2*np.pi*c/(l*1e-6); dw = w0*h
    k = lambda w: w*nf(2*np.pi*c/w*1e6)/c
    return (k(w0+2*dw)-2*k(w0+dw)+2*k(w0-dw)-k(w0-2*dw))/(2*dw**3)
R['FS_beta2_800_fs2_per_mm'] = beta2(n_fs, 0.8)/fs**2*1e-3
R['FS_beta3_800_fs3_per_mm'] = beta3(n_fs, 0.8)/fs**3*1e-3
R['FS_beta2_1030_fs2_per_mm'] = beta2(n_fs, 1.03)/fs**2*1e-3

# --- 2. Решетъчни двойки ---
for N, g, G, lam in ((1200, 30, 0.5, 0.8), (1480, 45, 1.0, 0.8), (1740, 63, 0.5, 1.03)):
    gdd, tod, th = O.treacy(lam, N, G, g)
    R[f'treacy_{N}_{g}_{G}_{lam}'] = dict(GDD_fs2=gdd/fs**2, TOD_fs3=tod/fs**3, TOD_over_GDD_fs=tod/gdd/fs, theta_d=th)
# Необходимо G за 30 fs → 1 ns при 1480 l/mm, 45°
gdd1, _, _ = O.treacy(0.8, 1480, 1.0, 45)
R['G_for_1ns_1480_m'] = O.phi2_for(30*fs, 1e3*ps)/abs(gdd1)

# --- 3. Спектър на засяването 700–1000 nm: TL продължителност ---
import sim13 as S
nu = np.linspace(S.nu0-3*S.dnu, S.nu0+3*S.dnu, 2**14)
E = np.sqrt(S.seed_spec(nu))
t = np.fft.fftshift(np.fft.fftfreq(nu.size, nu[1]-nu[0]))
It = np.abs(np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(E))))**2; It /= It.max()
ok = np.where(It > 0.5)[0]; R['TL_fwhm_fs'] = (t[ok[-1]]-t[ok[0]])/fs
R['seed_dnu_THz'] = S.dnu/1e12
R['phi2_sim_fs2'] = (0.6e-12/2)/(np.pi*S.dnu)/fs**2
R['FS_mm_for_sim_phi2'] = R['phi2_sim_fs2']/R['FS_beta2_800_fs2_per_mm']

# --- 4. Неколинеарен синхронизъм ---
nc = {}
for cr, lp, a, lo, hi in (('BBO', 0.515, 2.5, 0.2, 0.8), ('BBO', 0.532, 2.3, 0.2, 0.8), ('LBO', 0.515, 1.4, 0.05, 1.0)):
    al = np.radians(a); ang = O.pm_angle(cr, lp, 0.85, al, lo, hi)
    G50 = O.gamma(cr, lp, 0.85, ang, 50e13)
    L = 2e-3 if cr == 'BBO' else 4e-3
    bw, la, lb, Gs = O.bandwidth(cr, lp, ang, al, 50e13 if cr == 'BBO' else 50e13, L)
    th_c = O.pm_angle(cr, lp, 0.85, 0.0, lo, hi)
    bwc, lac, lbc, _ = O.bandwidth(cr, lp, th_c, 0.0, 50e13, L)
    li = M.idler(lp, 0.85)
    nc[f'{cr}_{lp}'] = dict(alpha=a, angle=np.degrees(ang), Omega=np.degrees(O.idler_angle(cr, lp, 0.85, ang, al)),
                            deff=O.deff_I(cr, ang, lp, 0.85), Gamma_50=G50, L_mm=L*1e3, G0=float(O.gain(G50, 0, L)),
                            bw_nm=bw, band=(la, lb), angle_coll=np.degrees(th_c), bw_coll_nm=bwc, idler_um=li)
R['nc'] = nc
# GVM напомпване–сигнал и walk-off на напомпването в BBO (515 → 850)
th = np.radians(nc['BBO_0.515']['angle'])
ngp = M.n_group('BBO', 0.515, th, np.pi/2, 'e'); ngs = M.n_group('BBO', 0.85, th, np.pi/2, 'o')
ngi = M.n_group('BBO', M.idler(0.515, 0.85), th, np.pi/2, 'o')
R['BBO_GVM_ps_fs_per_mm'] = (ngp-ngs)/c*1e-3/fs
R['BBO_GVM_is_coll_fs_per_mm'] = (ngi-ngs)/c*1e-3/fs
R['BBO_rho_pump_mrad'] = M.walkoff_e('BBO', 0.515, th, np.pi/2, 'yz')*1e3

# --- 5. Времеви прозорец на усилване при гаусово напомпване ---
# G(t) ≈ ¼ exp(2Γ0L e^{−2ln2 t²/τp²}) → G(t)/G0 ≈ exp(−4ln2 Γ0L t²/τp²) → τG = τp/sqrt(Γ0L)
for G0 in (1e3, 1e6):
    GL = np.log(4*G0)/2
    R[f'tauG_over_taup_G{G0:g}'] = 1/np.sqrt(GL); R[f'G0L_G{G0:g}'] = GL
    # точно, числено
    tt = np.linspace(-1, 1, 200001); Gt = O.gain(GL*np.exp(-2*np.log(2)*tt**2), 0, 1.0)
    ok = np.where(Gt > 0.5*Gt.max())[0]; R[f'tauG_over_taup_G{G0:g}_exact'] = tt[ok[-1]]-tt[ok[0]]

# --- 6. Суперфлуоресценция: грубa оценка на контраста в прозореца на напомпването ---
Es = 1e-9; ws = 2*np.pi*c/0.85e-6
Nph = Es/(hbar*ws)
for taup in (1*ps, 1e3*ps):
    Nmod = S.dnu*taup
    R[f'SF_ratio_taup_{taup/ps:g}ps'] = dict(Nph_seed=Nph, temporal_modes=Nmod, ratio=Nph/(0.5*Nmod))

# --- 7. Енергиен бюджет ---
R['quantum_defect_515_850'] = 0.515/0.85
R['pump_for_1TW_mJ'] = dict(E_signal_mJ=1e12*8e-15/0.94*1e3)   # 8 fs гаус., Ppk ≈ 0.94 E/τ
json.dump(R, open('results13.json', 'w'), indent=1, default=float)
for k, v in R.items(): print(k, v)
