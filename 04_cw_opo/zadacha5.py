"""Лекция 4, Непрекъснати ОПО. ЗАДАЧА С PYTHON (решение).
Задача 5: избор на решетка, криви на пренастройка с температурата.

Използва mgoln.py.

Пускане (от папката на лекцията): python zadacha5.py
"""
from mgoln import *
import numpy as np, matplotlib.pyplot as plt
lp = 1.064
for Lam in np.arange(29.0, 31.6, 0.5):
    T = np.linspace(30, 200, 86); li = []
    for t in T:
        try: li.append(idler(lp, signal_for(lp, Lam, t)))
        except ValueError: li.append(np.nan)   # no solution (past degeneracy)
    plt.plot(T, li, label=f'{Lam} um')
plt.xlabel('T (C)'); plt.ylabel('idler (um)'); plt.legend(); plt.show()
