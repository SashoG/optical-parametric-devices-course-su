"""Лекция 7, Нелинейни материали. ЗАДАЧА С PYTHON (решение).
Задача 5: „магическа“ дължина на вълната на напомпването.

Нулева GVD при λ0 и напомпване λp = λ0/2. Използва mat07.py.

Пускане (от папката на лекцията): python zadacha5.py
"""
import mat07 as m
from scipy.optimize import brentq


def zero_gvd(n, lo=0.8, hi=3.0, h=1e-3):
    """Zero of d2n/dlambda2 (zero GVD) between lo and hi, lambda in um."""
    d2n = lambda l: (n(l+h) - 2*n(l) + n(l-h))/h**2
    return brentq(d2n, lo, hi)


for name in ('BIBO', 'KTP', 'LBO'):
    for ax, nfun in zip('xyz', m.CRYSTALS[name]['n']):
        try:
            l0 = zero_gvd(nfun, 1.0, 3.5)
            print(f'{name} n_{ax}: lambda_0 = {l0:.3f} um, lambda_p = {l0/2:.3f} um')
        except ValueError:
            print(f'{name} n_{ax}: no zero GVD between 1.0 and 3.5 um')
