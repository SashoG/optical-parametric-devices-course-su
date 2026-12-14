"""Лекция 7, Нелинейни материали. КЪМ ЗАДАЧИТЕ: числата в отговорите.
Числата в отговорите на задачи 1–5.

З1: deff и FOM; З2: двуосен кристал; З3: GVM и дължина на кристала; З4: B-интеграл;
З5: магическа дължина на вълната (проверка към zadacha5.py).
Пуска се след chetivo_chisla.py (чете results07.json). Записва results07_hw.json.

Пускане (от папката на лекцията): python zadachi_chisla.py
"""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mat07 as m
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results07.json')))
deg = np.degrees
def find(key, lab): return [r for r in R[key] if r['label'].startswith(lab)][0]
A = {}
# ===== Задача 1: deff и FOM, 1030 → 1800 nm, BBO тип I срещу MgO:PPLN (24,5 °C) =====
lp, ls = 1.03, 1.8; li = m.idler(lp, ls)
th = m.pm_angles('BBO', lp, ls, 'xz', ('e','o','o'))[0]
nB = [m.n_and_pol('BBO', l, th, np.pi/2, p)[0] for l, p in zip((lp, ls, li), ('e','o','o'))]
dB = abs(m.deff('BBO', th, np.pi/2, ('e','o','o'), (lp, ls, li)))
nL = [float(m._ln_e(l)) for l in (lp, ls, li)]
FB = dB**2/np.prod(nB); FL = 12.9**2/np.prod(nL)
A['1'] = dict(li=round(li, 3), theta=round(deg(th), 2), deff_d22cos=round(2.2*np.cos(th), 2), deff=round(dB, 2),
              n_BBO=[round(float(x), 3) for x in nB], n_PPLN=[round(x, 3) for x in nL],
              FOM_BBO=round(FB, 3), FOM_PPLN=round(FL, 2), ratio=round(FL/FB, 1), Gamma_ratio=round(np.sqrt(FL/FB), 2),
              Lam=round(1/(nL[0]/lp-nL[1]/ls-nL[2]/li), 2))
# ===== Задача 2: двуосен кристал, BIBO, 1030 → 2000 nm; Ω при 1,03 µm =====
lp, ls = 1.03, 2.0; li = m.idler(lp, ls)
th1 = m.pm_angles('BIBO', lp, ls, 'xz', ('e','o','o')); th2 = m.pm_angles('BIBO', lp, ls, 'xz', ('o','e','e'))
A['2'] = dict(Omega=round(deg(m.optic_axis_angle('BIBO', lp)), 2),
              nxyz=[round(float(x), 4) for x in m.principal_n('BIBO', lp)], li=round(li, 3),
              ne_p_typeA=round(float(m.n_and_pol('BIBO', lp, th1[0], 0, 'e')[0]), 4),
              ne_typeB=[round(float(m.n_and_pol('BIBO', l, th2[0], 0, 'e')[0]), 4) for l in (lp, ls, li)], ny=[round(float(m.principal_n('BIBO', l)[1]), 4) for l in (lp, ls, li)], ny_p=round(float(m.principal_n('BIBO', lp)[1]), 4),
              typeA=dict(theta=round(deg(th1[0]), 2), deff=round(abs(m.deff('BIBO', th1[0], 0, ('e','o','o'), (lp, ls, li))), 2),
                         check_d12cos=round(3.2*np.cos(th1[0]), 2)),
              typeB=dict(theta=round(deg(th2[0]), 2), deff=round(abs(m.deff('BIBO', th2[0], 0, ('o','e','e'), (lp, ls, li))), 2),
                         check_d14sin2=round(1.66*np.sin(2*th2[0]), 2)))
# ===== Задачи 3 и 4: GVM, L_qs и B-интеграл, BBO и BIBO, 800 → 1300 nm, τp = 50 fs, Ip = 100 GW/cm² =====
tau, Ip = 50.0, 100e13
n2 = {'BBO': 5.1e-20, 'BIBO': 9.5e-20}   # m²/W: Bache 2013 (800 nm); Petrov 2010 табл. 3 (n2x, 1064 nm)
A['3'] = {}; A['4'] = {}
for lab in ('BBO', 'BIBO'):
    r = find('800', lab)
    G = r['Gamma_cm']*np.sqrt(Ip/50e13)*100          # 1/m
    Lqs = tau/max(abs(r['dsp']), abs(r['dip']))*1e-3  # m
    A['3'][lab] = dict(dsp=r['dsp'], dip=r['dip'], Lqs_mm=round(Lqs*1e3, 2), Gamma_cm=round(G/100, 1), GL=round(G*Lqs, 1),
                       G=float('%.3g' % (np.cosh(G*Lqs)**2)))
    Bmm = 2*np.pi*n2[lab]*Ip*1e-3/0.8e-6
    LB = 1/Bmm*1e-3
    L = min(Lqs, LB)
    A['4'][lab] = dict(B_per_mm=round(Bmm, 3), B_at_Lqs=round(Bmm*Lqs*1e3, 2), L_B1_mm=round(LB*1e3, 2),
                       L_used_mm=round(L*1e3, 2), GL=round(G*L, 1))
# ===== Задача 5: нулева GVD (магическа дължина на вълната), вкл. BBO по Eimerl et al. (1987) =====
def bboE_o(l): L = np.asarray(l, float)**2; return np.sqrt(2.7405+0.0184/(L-0.0179)-0.0155*L)   # 0,22–1,06 µm
A['5'] = {lab: dict(ZDW=round(z, 3), lp_magic=round(z/2, 3)) for lab, z in
          [('KTP (x)', m.zero_gvd(m.CRYSTALS['KTP']['n'][0], 1.0, 3.5)), ('KTP (y)', m.zero_gvd(m.CRYSTALS['KTP']['n'][1], 1.0, 3.5)),
           ('LBO (x)', m.zero_gvd(m.CRYSTALS['LBO']['n'][0], 1.0, 3.5)), ('LBO (y)', m.zero_gvd(m.CRYSTALS['LBO']['n'][1], 1.0, 3.5)),
           ('BBO (o, Eimerl)', m.zero_gvd(bboE_o, 1.0, 3.5))]}
A['5']['table5'] = R['magic']
print(json.dumps(A, ensure_ascii=False, indent=1))
json.dump(A, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results07_hw.json'), 'w'), ensure_ascii=False, indent=1)
