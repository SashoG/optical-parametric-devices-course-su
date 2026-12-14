"""Лекция 13, Усилване на чирповани импулси (OPCPA). КЪМ ЧЕТИВОТО.
Сканиране с модела sim13.py за четивото (компромис лента/ефективност, гаусов сноп).

Записва results13_scan.json, който се чете от chetivo_figuri.py.

Пускане (от папката на лекцията): python chetivo_skan_opcpa.py
"""
import numpy as np, json, sim13 as S
out = {}
# 1) компромис ширина на засяването / ефективност
rows = []
for shape in ('gauss', 'flat'):
    for T in (0.3e-12, 0.45e-12, 0.6e-12, 0.8e-12, 1.0e-12, 1.3e-12):
        r = S.run(shape=shape, Tseed=T, L=2.4e-3, nz=49)
        k = int(np.argmax(r['eff']))
        s_in = r['Is']/r['Is'].max(); s_out = r['s'][k]/r['s'][k].max()
        lam = S.O.c/r['nu']*1e9
        def edges(sp):  # спектрални граници на ниво 10 %
            ok = sp > 0.1; return float(lam[ok].min()), float(lam[ok].max())
        rows.append(dict(shape=shape, Tseed_ps=T*1e12, eff=float(r['eff'][k]), Lopt=float(r['zs'][k]*1e3),
                         in10=edges(s_in), out10=edges(s_out)))
        print(rows[-1])
out['tradeoff'] = rows
# 2) пространство: гаусов сноп (напомпване и засяване с еднакъв w) срещу плосък
for shape in ('gauss', 'flat'):
    xs = np.linspace(0, 2.0, 41)      # r/w
    effs = []; Ep = []; Es = []
    rr = []
    for x in xs:
        f = np.exp(-2*x**2)
        r = S.run(shape=shape, Ip0=50e13*f, Is0=1e10*f, L=3.6e-3, nz=73)
        rr.append(r)
    zs = rr[0]['zs']
    w = 2*np.pi*xs  # тегло r dr
    Epz = np.trapezoid([np.trapezoid(r['Ip'], r['t']) for r in rr]*w, xs)
    gain_s = np.array([np.trapezoid(r['s'], r['t'], axis=1) - np.trapezoid(r['Is'], r['t']) for r in rr])  # (r, z)
    eff = np.trapezoid(gain_s*w[:, None], xs, axis=0)/Epz
    k = int(np.argmax(eff))
    out['space_gauss_'+shape] = dict(eff_max=float(eff[k]), Lopt=float(zs[k]*1e3))
    print('space gauss beam, time', shape, out['space_gauss_'+shape])
json.dump(out, open('results13_scan.json', 'w'), indent=1)
