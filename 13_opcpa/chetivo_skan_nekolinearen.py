"""Лекция 13, Усилване на чирповани импулси (OPCPA). КЪМ ЧЕТИВОТО.
Оптимален неколинеарен ъгъл за BBO и LBO (таблицата в разд. „Кристали и архитектури“).

За всяка схема търси α с най-широка област, в която |Δk| < π/L при L = 3 mm.
Използва opcpa13.py.

Пускане (от папката на лекцията): python chetivo_skan_nekolinearen.py
"""
import numpy as np, opcpa13 as O
lam = np.linspace(0.62, 1.2, 581)
for cr, lp, lc, lo, hi in [('BBO', 0.515, 0.85, 0.2, 0.8), ('BBO', 0.532, 0.85, 0.2, 0.8), ('LBO', 0.515, 0.85, 0.05, 1.0), ('BBO', 0.4, 0.6, 0.2, 0.8)]:
    best = None
    for a_deg in np.arange(0.0, 4.6, 0.1):
        a = np.radians(a_deg)
        try: th = O.pm_angle(cr, lp, lc, a, lo, hi)
        except Exception as e: continue
        dk = np.array([O.dk_nc(cr, lp, l, th, a) for l in lam])
        # ширина, в която |Δk| < π/L за L = 3 mm
        L = 3e-3; ok = np.abs(dk) < np.pi/L
        i0 = np.argmin(abs(lam-lc)); a_, b_ = i0, i0
        while a_ > 0 and ok[a_-1]: a_ -= 1
        while b_ < len(lam)-1 and ok[b_+1]: b_ += 1
        bw = (lam[b_]-lam[a_])*1e3
        if best is None or bw > best[0]: best = (bw, a_deg, np.degrees(th), lam[a_], lam[b_])
    print(cr, lp, best)
