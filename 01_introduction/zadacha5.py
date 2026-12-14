"""Лекция 1, Въведение. ЗАДАЧА С PYTHON (решение).
Задача 5: спектър на допълнителната вълна при PPLN ОПО.

Пресмята λi от закона за запазване на енергията и чертае графика.

Пускане (от папката на лекцията): python zadacha5.py
"""
import numpy as np
import matplotlib.pyplot as plt


def idler(lp, ls):
    """Idler wavelength from energy conservation (same units as lp, ls)."""
    return 1.0 / (1.0/lp - 1.0/ls)


lp = 1.064                                   # um
ls = np.linspace(1.02*lp, 2*lp, 400)
plt.plot(ls, idler(lp, ls))
plt.plot(2*lp, 2*lp, 'o', label='degenerate point')
plt.xlabel('lambda_s, um'); plt.ylabel('lambda_i, um'); plt.ylim(0, 6); plt.legend()
print(idler(lp, 1.4), idler(lp, 2.0))        # 4.433, 2.274 um
plt.show()
