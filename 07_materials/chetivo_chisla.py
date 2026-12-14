"""Лекция 7, Нелинейни материали. КЪМ ЧЕТИВОТО.
Числата и таблиците в четивото на лекция 7.

Ъгли на синхронизъм, deff, FOM, GVM и L_qs за BBO, BIBO, LBO, KTP, MgO:PPLN при
напомпване 800 и 1030 nm; ъгъл Ω на двуосните кристали; „магическа“ дължина на вълната.
Записва results07.json. Използва mat07.py.

Пускане (от папката на лекцията): python chetivo_chisla.py
"""
import sys, json, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mat07 as m
deg = np.degrees
IP = 50e13          # 50 GW/cm² в W/m²
TAU = 100.0         # fs, продължителност на напомпването за L_qs
CONF = {  # име, кристал, равнина, поляризации (p,s,i), индекс на решението
 '800': [('BBO тип I', 'BBO', 'xz', ('e','o','o'), 0),
         ('BIBO тип I (xz)', 'BIBO', 'xz', ('e','o','o'), 0),
         ('LBO тип I (xy)', 'LBO', 'xy', ('e','o','o'), 0),
         ('KTP тип II (xz)', 'KTP', 'xz', ('o','o','e'), 0)],
 '1030': [('BBO тип I', 'BBO', 'xz', ('e','o','o'), 0),
          ('BIBO тип I (xz)', 'BIBO', 'xz', ('e','o','o'), 0),
          ('LBO тип I (xy)', 'LBO', 'xy', ('e','o','o'), 0),
          ('KTP тип II (xz)', 'KTP', 'xz', ('o','o','e'), 0)],
}
LAM = {'800': (0.8, 1.3), '1030': (1.03, 1.55)}
out = {}
def row(label, name, plane, pols, k, lp, ls):
    li = m.idler(lp, ls)
    a = m.pm_angles(name, lp, ls, plane, pols)[k]
    th, ph = m.angles(plane, a)
    if name == 'BBO': ph = np.pi/2      # φ = 90°: |sin3φ| = 1
    n = [m.n_and_pol(name, l, th, ph, p)[0] for l, p in zip((lp, ls, li), pols)]
    ng = [m.n_group(name, l, th, ph, p) for l, p in zip((lp, ls, li), pols)]
    d = abs(m.deff(name, th, ph, pols, (lp, ls, li)))
    G = m.Gamma(lp, ls, *n, d, IP)
    rho = [abs(m.walkoff_e(name, l, th, ph, plane if name != 'BBO' else 'xz'))*1e3 if p == 'e' else 0.0
           for l, p in zip((lp, ls, li), pols)]
    dsp = (ng[1]-ng[0])/m.c*1e12; dip = (ng[2]-ng[0])/m.c*1e12; dsi = (ng[1]-ng[2])/m.c*1e12   # fs/mm
    Lqs = TAU/max(abs(dsp), abs(dip))
    b2s = m.gvd(name, ls, th, ph, pols[1])
    r = dict(label=label, angle=round(deg(a), 2), deff=round(d, 2), FOM=round(d**2/np.prod(n), 3),
             Gamma_cm=round(G/100, 2), rho_mrad=[round(x, 1) for x in rho],
             dsp=round(dsp, 1), dip=round(dip, 1), dsi=round(dsi, 1), Lqs_mm=round(Lqs, 2),
             GL_Lqs=round(G*Lqs*1e-3, 1), b2s=round(b2s, 0), n=[round(x, 4) for x in n])
    return r
for key, confs in CONF.items():
    lp, ls = LAM[key]
    out[key] = [row(*c, lp, ls) for c in confs]
# MgO:PPLN (QPM, e→e+e) при 1030 → 1550
lp, ls = 1.03, 1.55; li = m.idler(lp, ls)
n = [m._ln_e(l) for l in (lp, ls, li)]
ng = [x - l*(m._ln_e(l+1e-4)-m._ln_e(l-1e-4))/2e-4 for x, l in zip(n, (lp, ls, li))]
Lam = 1/(n[0]/lp - n[1]/ls - n[2]/li)
d = 12.9
G = m.Gamma(lp, ls, *n, d, IP)
dsp = (ng[1]-ng[0])/m.c*1e12; dip = (ng[2]-ng[0])/m.c*1e12; dsi = (ng[1]-ng[2])/m.c*1e12
Lqs = TAU/max(abs(dsp), abs(dip))
out['1030'].append(dict(label='MgO:PPLN (QPM)', angle=round(Lam, 2), deff=d, FOM=round(d**2/np.prod(n), 3),
                        Gamma_cm=round(G/100, 2), rho_mrad=[0, 0, 0], dsp=round(dsp, 1), dip=round(dip, 1), dsi=round(dsi, 1),
                        Lqs_mm=round(Lqs, 2), GL_Lqs=round(G*Lqs*1e-3, 1), n=[round(x, 4) for x in n]))
# Ъгъл Ω на BIBO, LBO, KTP
out['Omega'] = {nm: {str(l): round(deg(m.optic_axis_angle(nm, l)), 2) for l in (0.8, 1.064, 1.3, 2.0)} for nm in ('BIBO', 'LBO', 'KTP')}
# „Магическа“ дължина на вълната (нулева GVD на сигнала/допълнителната вълна при израждане)
mag = {}
for lab, f in [('BBO (o)', m._bbo_o), ('BIBO (y, xz-равнина)', m.CRYSTALS['BIBO']['n'][1]),
               ('LBO (z, xy-равнина)', m.CRYSTALS['LBO']['n'][2]), ('KTP/PPKTP (z)', m.CRYSTALS['KTP']['n'][2]),
               ('MgO:LN/PPLN (e)', m._ln_e), ('LGS (z)', m.CRYSTALS['LGS']['n'][2])]:
    z = m.zero_gvd(f, 1.0, 3.5)
    mag[lab] = dict(ZDW=round(z, 3), lp_magic=round(z/2, 3))
out['magic'] = mag
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results07.json'), 'w'), ensure_ascii=False, indent=1)
