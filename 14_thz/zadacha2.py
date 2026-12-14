"""Лекция 14, Терахерцово лъчение. ЗАДАЧА С PYTHON (решение).
Задача 2 (г): THz спектър от ZnTe при различна дебелина на кристала.

Използва thz14.py.

Пускане (от папката на лекцията): python zadacha2.py
"""
import numpy as np, matplotlib.pyplot as plt, thz14 as T
nu = np.linspace(0.1, 4.5, 500)
for L in [0.5e-3, 1e-3, 2e-3]:
    plt.plot(nu, T.or_spectrum('ZnTe', 0.8, 100, L, nu), label=f'{L*1e3} mm')
plt.xlabel('nu (THz)'); plt.legend(); plt.show()
