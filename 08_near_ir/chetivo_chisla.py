"""Лекция 8, Близка ИЧ област. КЪМ ЧЕТИВОТО.
Всички числа в четивото на лекция 8.

A: KTP x-срез, некритичен синхронизъм при 1064 nm; ns ОПО (праг, енергия, ширина на линията);
бял континуум; двустъпален BBO OPA при 800 nm; OPA с напомпване 1030 nm.
Записва results08.json. Използва mat07.py, nsopo.py, opa08.py, spopo.py. Около 2,5 мин.

Пускане (от папката на лекцията): python chetivo_chisla.py
"""
import json, numpy as np, mat07 as m, nsopo as ns, opa08 as o
from spopo import Crystal
c = 299792458.0; R = {}
# ===== A. Четиво: KTP x-срез, некритичен синхронизъм при 1064 nm (Kato & Takaoka 2002) =====
from scipy.optimize import brentq
nx, ny, nz = m.CRYSTALS['KTP']['n']; lp = 1.064
f = lambda ls: ny(lp)/lp - ny(ls)/ls - nz(m.idler(lp, ls))/m.idler(lp, ls)
ls = brentq(f, 1.4, 2.0); li = m.idler(lp, ls)
n = (float(ny(lp)), float(ny(ls)), float(nz(li)))
# d24 (conventional axes, n_x<n_y<n_z) of KTP, Shoji et al. JOSAB 14, 2268 (1997), Table 10
# (their d15: X and Y interchanged, see their Sec. 4.A): 3.7 pm/V at 1.064 um SHG, 2.6 pm/V at 1.313 um SHG.
# The OPO 1.064 -> 1.571 + 3.30 um is closer to the long-wave value -> deff = d24(1.313 um) = 2.6 pm/V
# (scaling 3.7 with d33(1.313)/d33(1.064) = 11.1/14.6 would give 2.81 pm/V).
deff_ktp = 2.6
R['ktp'] = dict(ls=ls, li=li, n=n, d24_1064=3.7, d24_1313=2.6, deff_d33scaled=3.7*11.1/14.6, deff=deff_ktp, qe=lp/ls)
# other polarisations: no solution
# ===== B. Четиво, разд. „Наносекундни ОПО“: ns ОПО с KTP =====
L, Lopt, wp, tau = 0.02, 0.04, 1.5e-3, 10e-9
def mk(Rout, Lopt=Lopt): return ns.NsOPO(lp*1e-6, ls*1e-6, n, deff_ktp*1e-12, L, Lopt, Rout, wp, tau)
o5, o8 = mk(0.5), mk(0.8)
B = dict(L=L, Lopt=Lopt, wp=wp, tau=tau, trt=o5.trt, nrt_fwhm=tau/o5.trt)
B['Eth_R05'] = o5.threshold(); B['Eth_R08'] = o8.threshold()
B['Eth_R08_plane'] = o8.threshold(plane=True)
A0 = np.pi*wp**2/2
for k in ('Eth_R05', 'Eth_R08'):
    B[k+'_J'] = B[k]/A0*1e-4            # J/cm^2 peak fluence
    B[k+'_I'] = B[k]/A0/(1.0645*tau)*1e-4/1e6   # MW/cm^2 peak
# analytic (own derivation) for the plane-wave case, buildup time tb
th_I = {}
for tb in (5e-9, 10e-9):
    I, GL = ns.bb_threshold_intensity(lp*1e-6, ls*1e-6, n, deff_ktp*1e-12, L, Lopt, 0.8, tb)
    th_I[str(tb)] = dict(I_MWcm2=I*1e-10, GL=GL)
B['analytic_R08'] = th_I
B['G_per_MWcm2'] = ns.gamma(lp*1e-6, ls*1e-6, n, deff_ktp*1e-12, 1e10)   # Gamma at 1 MW/cm^2, 1/m
# output curves
Es = {}
for nm, oo in (('R05', o5), ('R08', o8)):
    Es[nm] = [(E, oo.run(E)['Es'], oo.run(E)['Ei']) for E in np.linspace(5e-3, 100e-3, 20)]
B['curves'] = Es
r = o8.run(2*B['Eth_R08']); B['x2'] = dict(Es=r['Es'], Ei=r['Ei'], Ep=r['Ep'], Ep_out=r['Ep_out'], t_on=r['t_on'])
r = o8.run(2*B['Eth_R08']); Ps = r['Ps'][r['Ps'] > 0]
B['x2']['Ps_start'] = float(r['Ps'][0]); B['x2']['Ps_peak'] = float(r['Ps'].max())
B['x2']['decades'] = float(np.log10(r['Ps'].max()/r['Ps'][0])); B['x2']['ln_ratio'] = float(np.log(r['Ps'].max()/r['Ps'][0]))
# linewidth (reading eq. 2.5): low-gain single-pass bandwidth, narrowing over N passes, mode spacing
ngy = lambda l: m.CRYSTALS['KTP']['n'][1](l) - l*(m.CRYSTALS['KTP']['n'][1](l+1e-4) - m.CRYSTALS['KTP']['n'][1](l-1e-4))/2e-4
ngz = lambda l: m.CRYSTALS['KTP']['n'][2](l) - l*(m.CRYSTALS['KTP']['n'][2](l+1e-4) - m.CRYSTALS['KTP']['n'][2](l-1e-4))/2e-4
dsi = (ngy(ls) - ngz(li))/c*1e12          # fs/mm
dnu1 = 0.886/(L*1e3*abs(dsi)*1e-15)        # Hz
B['linewidth'] = dict(dsi_fs_mm=dsi, dnu1_GHz=dnu1/1e9, dl1_nm=(ls*1e-6)**2*dnu1/c*1e9, N=20,
                      dnuN_GHz=dnu1/np.sqrt(20)/1e9, dlN_nm=(ls*1e-6)**2*dnu1/np.sqrt(20)/c*1e9,
                      fsr_GHz=c/(2*Lopt)/1e9, ratio=dnu1/np.sqrt(20)/(c/(2*Lopt)))
r = o8.run(50e-3); B['E50'] = dict(Es=r['Es'], Ei=r['Ei'], eta_s=r['Es']/r['Ep'], t_on=r['t_on'])
B['thr_vs_Lopt'] = [(Lo, mk(0.8, Lo).threshold()) for Lo in (0.03, 0.04, 0.06, 0.08, 0.12)]
R['nsopo'] = B
# ===== C. Четиво: бял континуум, P_cr = 3,77 λ² / (8π n0 n2) =====
mats = {'сапфир': (1.76, 2.8e-20), 'YAG': (1.82, 6.13e-20), 'CaF2': (1.43, 1.71e-20)}
C = {}
for k, (n0, n2) in mats.items():
    for lam in (0.8e-6, 1.03e-6):
        P = 3.77*lam**2/(8*np.pi*n0*n2)
        C[f'{k}@{lam*1e9:.0f}'] = dict(Pcr_MW=P/1e6, E100fs_nJ=1.5*P*100e-15*1e9/0.94, E300fs_nJ=1.5*P*300e-15*1e9/0.94)
R['wlc'] = C      # energy for P = 1.5 Pcr, Gaussian: E = P tau / 0.94
# ===== D. Четиво, разд. „Двустъпален OPA при 800 nm“ =====
D = {}
for lsx in (1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
    row = {}
    for typ, pols in (('I', ('e', 'o', 'o')), ('II_eoe', ('e', 'o', 'e')), ('II_eeo', ('e', 'e', 'o'))):
        th = m.pm_angles('BBO', 0.8, lsx, 'xz', pols)[0]; li = m.idler(0.8, lsx)
        ph = np.pi/2 if typ == 'I' else 0.0   # type I: phi = 90 deg (d22 cos(th) + d31 sin(th), d31 < 0); type II: phi = 0 (d22 cos^2(th)), as in 10
        d = abs(m.deff('BBO', th, ph, pols, (0.8, lsx, li)))
        ngs = [m.n_group('BBO', l, th, 0, p) for l, p in zip((0.8, lsx, li), pols)]
        D.setdefault(typ, {})[lsx] = dict(theta=np.degrees(th), deff=d, li=li,
            dsp=(ngs[1]-ngs[0])/c*1e15*1e-3, dip=(ngs[2]-ngs[0])/c*1e15*1e-3, dsi=(ngs[1]-ngs[2])/c*1e15*1e-3)
R['bbo800'] = D
# two-stage OPA, type I, 1.3 um
th, nf, _ = o.bbo_typeI(0.8, 1.3); dI = D['I'][1.3]['deff']
def fwhm(cr, A):
    I = abs(A)**2; k = np.where(I > I.max()/2)[0]; return (k[-1]-k[0])*cr.T/cr.N
S = dict(Ep1=20e-6, w1=0.4e-3, L1=3e-3, Eseed=30e-12, tseed=150e-15, Ep2=0.9e-3, w2=2.5e-3, L2=2e-3, tp=100e-15)
S['I1_GW'] = S['Ep1']/(np.pi*S['w1']**2/2)/(1.0645*S['tp'])*1e-13
S['I2_GW'] = S['Ep2']/(np.pi*S['w2']**2/2)/(1.0645*S['tp'])*1e-13
S['Gamma1'] = float(m.Gamma(0.8, 1.3, nf['p'](0.8), nf['s'](1.3), nf['i'](m.idler(0.8, 1.3)), dI, S['I1_GW']*1e13))
cr1 = Crystal(0.8, 1.3, nf, dI*1e-12, S['L1'], N=1024, T=2e-12, nz=80)
r1 = o.stage(cr1, S['Ep1'], S['Eseed'], S['w1'], S['tp'], S['tseed'])
S['Es1'] = r1['Es']; S['G1'] = r1['Es']/S['Eseed']; S['tau_s1'] = fwhm(cr1, r1['As'][0])
cr2 = Crystal(0.8, 1.3, nf, dI*1e-12, S['L2'], N=1024, T=2e-12, nz=80)
r2 = o.stage(cr2, S['Ep2'], S['Es1'], S['w2'], S['tp'], S['tau_s1'])
S.update(Es2=r2['Es'], Ei2=r2['Ei'], eta_si=(r2['Es']+r2['Ei'])/S['Ep2'], eta_s=r2['Es']/S['Ep2'],
         tau_s2=fwhm(cr2, r2['As'][0]), G2=r2['Es']/S['Es1'])
# stage-2 energy vs length
S['E2_vs_L'] = []
for L2 in np.round(np.arange(0.5, 5.001, 0.1), 2)*1e-3:
    crx = Crystal(0.8, 1.3, nf, dI*1e-12, L2, N=1024, T=2e-12, nz=120)
    rx = o.stage(crx, S['Ep2'], S['Es1'], S['w2'], S['tp'], S['tau_s1'])
    S['E2_vs_L'].append((L2, rx['Es'], rx['Ei']))
E2 = np.array(S['E2_vs_L']); k1 = int(np.argmax(E2[:20, 1]))      # first maximum (L <= 2.4 mm)
S['E2_first_max'] = tuple(E2[k1]); k2 = k1 + int(np.argmin(E2[k1:k1+10, 1])); S['E2_first_min'] = tuple(E2[k2])
S['E2_at_3p7'] = tuple(E2[np.argmin(abs(E2[:, 0]-3.7e-3))]); S['E2_at_5'] = tuple(E2[-1])
S['E1_vs_L'] = []
for L1 in (0.5e-3, 1e-3, 1.5e-3, 2e-3, 2.5e-3, 3e-3, 3.5e-3):
    crx = Crystal(0.8, 1.3, nf, dI*1e-12, L1, N=1024, T=2e-12, nz=80)
    S['E1_vs_L'].append((L1, o.stage(crx, S['Ep1'], S['Eseed'], S['w1'], S['tp'], S['tseed'])['Es']))
S['qlim_s'] = 0.8/1.3
R['opa2'] = S
# ===== E. Четиво, разд. „OPA с Yb напомпване“ (1030 nm) =====
E = {}
for lsx in (1.4, 1.5, 1.55, 1.6, 1.8, 2.0):
    th = m.pm_angles('BBO', 1.03, lsx, 'xz', ('e', 'o', 'o'))[0]; li = m.idler(1.03, lsx)
    ngs = [m.n_group('BBO', l, th, 0, p) for l, p in zip((1.03, lsx, li), ('e', 'o', 'o'))]
    nln = [float(m._ln_e(l, 100.0)) for l in (1.03, lsx, li)]
    Lam = 1/(nln[0]/1.03 - nln[1]/lsx - nln[2]/li)
    E[lsx] = dict(theta=np.degrees(th), li=li, dip=(ngs[2]-ngs[0])/c*1e12, dsp=(ngs[1]-ngs[0])/c*1e12, Lambda_PPLN_100C=Lam)
R['yb1030'] = E
json.dump(R, open('results08.json', 'w'), indent=1, default=float, ensure_ascii=False)
print(json.dumps({k: R[k] for k in ('ktp', 'wlc', 'yb1030')}, indent=1, default=float, ensure_ascii=False))
print({k: v for k, v in R['nsopo'].items() if k not in ('curves',)})
print({k: v for k, v in R['opa2'].items() if k not in ('E2_vs_L',)})
for t in D: print(t, {k: (round(v['theta'], 2), round(v['deff'], 2), round(v['dsp'], 1), round(v['dip'], 1), round(v['dsi'], 1)) for k, v in D[t].items()})
