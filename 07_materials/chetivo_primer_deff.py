"""Лекция 7, Нелинейни материали. КЪМ ЧЕТИВОТО: пример от приложението.
Ъгъл на синхронизъм и deff на BIBO (0,8 → 1,3 µm, равнина xz, e → o + o).

Очакван резултат: θ = 10,92° и 169,08°, deff = ±3,14 pm/V. Използва mat07.py.

Пускане (от папката на лекцията): python chetivo_primer_deff.py
"""
import numpy as np, mat07 as m
lp, ls = 0.8, 1.3
lams = (lp, ls, m.idler(lp, ls))
for th in m.pm_angles('BIBO', lp, ls, 'xz', ('e', 'o', 'o')):     # radians
    d = m.deff('BIBO', th, 0.0, ('e', 'o', 'o'), lams)
    print(f'theta = {np.degrees(th):.2f} deg, deff = {d:+.2f} pm/V')   # 10.92 / 169.08 deg, +-3.14 pm/V
