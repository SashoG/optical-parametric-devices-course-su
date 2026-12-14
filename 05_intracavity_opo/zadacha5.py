"""Лекция 5, Вътрешнорезонаторни ОПО. ЗАДАЧА С PYTHON (решение).
Задача 5: потискане на релаксационните трептения с удвояване.

Използва icopo.py.

Пускане (от папката на лекцията): python zadacha5.py
"""
from icopo import *
x, tu, tp, ts, sig = 2.87, 98e-6, 6.7e-8, 1.67e-7, 12
for eps in np.linspace(0.001, 0.05, 500):
    r = [z for z in roots(sig, x, tu, tp, ts, eps) if abs(z.imag) > 0]
    if r and 1/abs(r[0].real) < 10e-6:
        print('smallest eps:', eps); break
t, (P, n, S) = simulate(sig, x, tu, tp, ts, eps, tmax=200e-6, npts=20000)
print('pump power at the end of the run (normalised):', P[-1])
