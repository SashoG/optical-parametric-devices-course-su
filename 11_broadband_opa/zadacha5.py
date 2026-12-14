"""Лекция 11, Широколентово усилване. ЗАДАЧА С PYTHON (решение).
Задача 5: оптимален неколинеарен ъгъл на BBO NOPA при 400 nm (около 1 мин).

Използва nopa.py и mat07.py.

Пускане (от папката на лекцията): python zadacha5.py
"""
import numpy as np, nopa as P, mat07 as M
c = M.c; r = np.radians; GW = 1e13
lsg = np.linspace(0.46, 0.9, 900); nu = c/(lsg*1e-6)
for a in np.arange(3.3, 4.11, 0.1):
    best = 0
    for th in np.arange(30.6, 32.2, 0.025):
        G = P.gain('BBO', 0.4, lsg, r(th), r(a), 1e-3, 100*GW)
        idx = np.where(G >= G.max()/2)[0]
        if len(idx) != idx[-1]-idx[0]+1: continue   # only one connected band
        best = max(best, abs(nu[idx[0]]-nu[idx[-1]])/1e12)
    print(f'alpha = {a:.1f} deg: FWHM = {best:.1f} THz')
