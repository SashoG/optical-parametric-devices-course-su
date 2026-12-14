"""Лекция 8, Близка ИЧ област. ЗАДАЧА С PYTHON (решение).
Задача 5: криви на пренастройка на BBO OPA при 800 и 1030 nm.

Използва mat07.py.

Пускане (от папката на лекцията): python zadacha5.py
"""
import numpy as np, mat07 as m
for lp, pols in [(0.8, ('e','o','o')), (0.8, ('e','o','e')), (1.03, ('e','o','o'))]:
    lo = 1/(1/lp - 1/2.6); hi = 2*lp
    for ls in np.linspace(lo, hi*0.999, 5):
        th = m.pm_angles('BBO', lp, ls, 'xz', pols)[0]
        print(lp, pols, round(ls, 3), round(np.degrees(th), 2))
