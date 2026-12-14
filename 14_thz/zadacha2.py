"""Лекция 14, задача 2 (г) (Python): THz спектър от ZnTe при различна дебелина.
Използва thz14.py и mat07.py. Пускане: python zadacha2.py
"""
import numpy as np, matplotlib.pyplot as plt, thz14 as T
nu = np.linspace(0.1, 4.5, 500)
for L in [0.5e-3, 1e-3, 2e-3]:
    plt.plot(nu, T.or_spectrum('ZnTe', 0.8, 100, L, nu), label=f'{L*1e3} mm')
plt.xlabel('nu (THz)'); plt.legend(); plt.show()
