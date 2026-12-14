"""Лекция 11, Широколентово усилване. КЪМ ЧЕТИВОТО.
Числата в четивото на лекция 11.

Колинеарна и неколинеарна лента на BBO и BIBO, магически ъгъл при 400 и 515 nm,
израждане при 800 nm. Записва results11.json. Използва nopa.py и mat07.py.

Пускане (от папката на лекцията): python chetivo_chisla.py
"""
import json, numpy as np, nopa as P, mat07 as M
c = M.c; R = {}; deg = np.degrees; rad = np.radians
GW = 1e13  # 1 GW/cm^2 in W/m^2

def band(setup, lp, l0, theta, alpha, L, Ip, lo, hi, n=3000):
    ls = np.linspace(lo, hi, n); G = P.gain(setup, lp, ls, theta, alpha, L, Ip)
    nu = c/(ls*1e-6)
    i0 = np.argmax(G)
    dnu = P.fwhm(nu[::-1], G[::-1]); dl = P.fwhm(ls, G)
    tl = P.tl_duration(nu, G - 1)
    # edges of the half-max band
    h = G.max()/2; idx = np.where(G >= h)[0]
    return dict(Gmax=float(G.max()), lpeak=float(ls[i0]), dnu_THz=dnu/1e12, dl_nm=dl*1e3,
                edges_nm=[float(ls[idx[0]]*1e3), float(ls[idx[-1]]*1e3)], tl_fs=tl*1e15)

# ===== 1. NOPA с BBO при 400 nm: магически ъгли =====
R['magic400'] = {}
for ls in (0.5, 0.55, 0.6, 0.65, 0.7):
    a, O, t = P.magic('BBO', 0.4, ls)
    R['magic400'][ls] = dict(alpha=deg(a), Omega=deg(O), theta=deg(t), li=M.idler(0.4, ls))
R['magic515'] = {}
for ls in (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
    a, O, t = P.magic('BBO', 0.515, ls)
    R['magic515'][ls] = dict(alpha=deg(a), Omega=deg(O), theta=deg(t), li=M.idler(0.515, ls))

# group indices / GVM at 400 nm pump, signal 0.6
th = P.theta_pm('BBO', 0.4, 0.6, rad(3.7))
ngp = P.ng_of('BBO', 0.4, th, 'e'); ngs = P.ng_of('BBO', 0.6, th, 'o'); ngi = P.ng_of('BBO', 1.2, th, 'o')
R['gv400'] = dict(theta=deg(th), ngp=ngp, ngs=ngs, ngi=ngi,
                  dsp_fs_mm=(ngs-ngp)/c*1e15*1e-3, dip_fs_mm=(ngi-ngp)/c*1e15*1e-3, dsi_fs_mm=(ngs-ngi)/c*1e15*1e-3,
                  Om=deg(P.idler_angle('BBO', 0.4, 0.6, th, rad(3.7))))
Om = rad(R['gv400']['Om'])
R['gv400']['dsi_proj_fs_mm'] = (ngi - ngs*np.cos(Om))/c*1e12  # 1/vgi - cos(Om)/vgs, fs/mm (= 0 at the magic angle)
R['gv400']['rho_pump_deg'] = deg(M.walkoff_e('BBO', 0.4, th, np.pi/2, 'yz'))
R['gv400']['deff'] = P.deff_of('BBO', 0.4, 0.6, th)

# ===== 2. Спектри на усилване, NOPA BBO при 400 nm: L = 1 mm, Ip = 100 GW/cm² (θ за 0,6 µm при всяко α) =====
L, Ip = 1e-3, 100*GW
npp = P.n_of('BBO', 0.4, th, 'e'); ns = P.n_of('BBO', 0.6, th, 'o'); ni = P.n_of('BBO', 1.2, th, 'o')
R['Gamma400'] = dict(Gamma_1_mm=M.Gamma(0.4, 0.6, npp, ns, ni, R['gv400']['deff'], Ip)*1e-3)
R['Gamma400']['GL'] = R['Gamma400']['Gamma_1_mm']*L*1e3
R['nopa400'] = {}
for a in (0.0, 2.5, 3.7, 4.5):
    t = P.theta_pm('BBO', 0.4, 0.6, rad(a))
    R['nopa400'][a] = dict(theta=deg(t), **band('BBO', 0.4, 0.6, t, rad(a), L, Ip, 0.45, 0.9))
# idler angle across the band at alpha = 3.7
t = P.theta_pm('BBO', 0.4, 0.6, rad(3.7))
R['idler_spread'] = {ls: deg(P.idler_angle('BBO', 0.4, ls, t, rad(3.7))) for ls in (0.5, 0.55, 0.6, 0.65, 0.7)}

# ===== 3. Колинеарно, напомпване 800 nm: BBO и BIBO при израждане, BBO при 1,3 µm =====
L2, Ip2 = 2e-3, 50*GW
R['deg800'] = {}
for setup in ('BBO', 'BIBO'):
    t = P.theta_pm(setup, 0.8, 1.6, 0.0)
    b2 = M.gvd(P.SETUPS[setup]['name'], 1.6, t, P.SETUPS[setup]['phi'], 'o')  # fs^2/mm
    npp = P.n_of(setup, 0.8, t, 'e'); ns = P.n_of(setup, 1.6, t, 'o')
    d = P.deff_of(setup, 0.8, 1.6, t)
    Gm = M.Gamma(0.8, 1.6, npp, ns, ns, d, Ip2)
    form = 2*np.log(2)**0.25/np.pi*(Gm/L2)**0.25/np.sqrt(2*abs(b2)*1e-30*1e3)  # Hz
    R['deg800'][setup] = dict(theta=deg(t), beta2_fs2_mm=b2, deff=d, GL=Gm*L2, formula_THz=form/1e12,
                              **band(setup, 0.8, 1.6, t, 0.0, L2, Ip2, 1.1, 3.0, 6000))
t = P.theta_pm('BBO', 0.8, 1.3, 0.0)
R['col800_13'] = dict(theta=deg(t), **band('BBO', 0.8, 1.3, t, 0.0, L2, Ip2, 1.1, 1.6))
ngs = P.ng_of('BBO', 1.3, t, 'o'); ngi = P.ng_of('BBO', M.idler(0.8, 1.3), t, 'o')
R['col800_13']['dsi_fs_mm'] = (ngs-ngi)/c*1e12

# ===== 4. NOPA с BBO при 515 nm (втора хармоника на Yb): L = 2 mm, 50 GW/cm² =====
t = P.theta_pm('BBO', 0.515, 0.8, rad(2.4))
R['nopa515'] = dict(theta=deg(t), **band('BBO', 0.515, 0.8, t, rad(2.4), 2e-3, 50*GW, 0.6, 1.2))
R['col515'] = dict(**band('BBO', 0.515, 0.8, P.theta_pm('BBO', 0.515, 0.8, 0.0), 0.0, 2e-3, 50*GW, 0.6, 1.2))

# ===== 5. Несъвпадение на импулсните фронтове в NOPA: Δt = w·sin(α)·ng/c =====
R['pfm'] = {w: (w*1e-6*np.sin(rad(3.7))*R['gv400']['ngs']/c)*1e15 for w in (100, 300, 1000)}
# external angle for alpha = 3.7 deg inside (pump e, n_p ~ 1.66 at 400 nm): approx sin(ext) = n sin(int)
R['alpha_ext'] = deg(np.arcsin(P.n_of('BBO', 0.4, th, 'e')*np.sin(rad(3.7))))

json.dump(R, open('results11.json', 'w'), indent=1, default=float)
import pprint; pprint.pprint(R, width=150)
