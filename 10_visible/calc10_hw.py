"""Lecture 10: answers to the problems (results10_hw.json)."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calc10 as C, mat07 as m
H = {}
# P1
p = C.bbo_par(0.355, 0.5, 'I'); H['P1'] = dict(li=m.idler(0.355, 0.5), theta=p['theta'], deff=p['deff'], n=p['n'], rho_mrad=p['rho_mrad'])
# P2
H['P2'] = {}
for lp in (0.532, 0.355):
    L = C.ktp_period(lp, 0.65); H['P2'][str(lp)] = dict(Lam=L, dom1=L/2, dom3=3*L/2, li=m.idler(lp, 0.65))
# P3: L = 12 mm, 500 nm, N = 20 passes, 0.5 mrad
H['P3'] = {}
for t in ('I', 'II'):
    nu1 = C.lw_single_pass(0.355, 0.5, t, 12.0); q = C.bbo_par(0.355, 0.5, t)
    H['P3'][t] = dict(dsi=q['dsi'], dnu1_GHz=nu1/1e9, dnu1_cm=C.cm1(nu1), dnu1_pm=(0.5e-6)**2*nu1/C.c*1e12,
                      dnuN_cm=C.cm1(nu1)/np.sqrt(20), dnu_div_cm=C.cm1(C.lw_angle(0.355, 0.5, t, 0.5e-3)))
# P4
a = C.bbo_par(0.4, 0.55, 'I'); b = C.bbo_par(0.8, 1.3, 'I')
H['P4'] = dict(dsp4=a['dsp'], dip4=a['dip'], Lqs4=a['Lqs_mm'], dsp8=b['dsp'], dip8=b['dip'], Lqs8=b['Lqs_mm'],
               ratio=b['Lqs_mm']/a['Lqs_mm'], theta4=a['theta'], dlam5_4=a['dlam5_nm'], dlam5_8=b['dlam5_nm'],
               dnu5_4=a['dnu5_THz'], dnu5_8=b['dnu5_THz'], L5_4=a['L5_mm'], L5_8=b['L5_mm'])
# P5: practical OPA: signal 1.2-1.6, idler limited to 2.4 um
s = np.array([1.2, 1.6]); i = np.array([1.6, 1/(1/0.8-1/1.2)]); p8 = 0.8
H['P5'] = {k: [round(float(min(v)), 4), round(float(max(v)), 4)] for k, v in
           {'s': s, 'i': i, 'SHs': s/2, 'SHi': i/2, 'SFGsp': 1/(1/s+1/p8), 'SFGip': 1/(1/i+1/p8), 'FHs': s/4, 'FHi': i/4}.items()}
json.dump(H, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results10_hw.json'), 'w'), indent=1, default=float)
print(json.dumps(H, indent=1, default=float))
