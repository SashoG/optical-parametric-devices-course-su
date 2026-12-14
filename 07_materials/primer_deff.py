"""Лекция 7, приложение: ъгъл на синхронизъм и deff на BIBO (0,8 -> 1,3 um, равнина xz, e -> o + o).
Пускане: python primer_deff.py
"""
import numpy as np, mat07 as m
lp, ls = 0.8, 1.3
lams = (lp, ls, m.idler(lp, ls))
for th in m.pm_angles('BIBO', lp, ls, 'xz', ('e', 'o', 'o')):     # radians
    d = m.deff('BIBO', th, 0.0, ('e', 'o', 'o'), lams)
    print(f'theta = {np.degrees(th):.2f} deg, deff = {d:+.2f} pm/V')   # 10.92 / 169.08 deg, +-3.14 pm/V
