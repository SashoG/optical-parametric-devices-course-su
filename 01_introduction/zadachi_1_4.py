"""Лекция 1, Въведение. КЪМ ЗАДАЧИТЕ: числата в отговорите.
Числата в отговорите на задачи 1–4.

З1: допълнителна вълна и квантова граница; З2: поле при 1 GW/cm² в BBO;
З3: дължина на кохерентност при SHG на 1064 nm (MgO:LN и BBO); З4: период на PPLN.
Самостоятелен файл: уравненията на Sellmeier са вътре (Gayer 2008, Tamošauskas 2018).

Пускане (от папката на лекцията): python zadachi_1_4.py
"""
import numpy as np
c, eps0 = 299792458, 8.8541878128e-12
e, a0 = 1.602176634e-19, 5.29177210903e-11


def n_ln_e(lam, T=24.5):   # Gayer et al. 2008, 5% MgO:CLN, e-pol, lam in um
    a = [5.756, 0.0983, 0.2020, 189.32, 12.52, 1.32e-2]
    b = [2.860e-6, 4.700e-8, 6.113e-8, 1.516e-4]
    f = (T - 24.5)*(T + 570.82); L = lam**2
    return np.sqrt(a[0] + b[0]*f + (a[1] + b[1]*f)/(L - (a[2] + b[2]*f)**2)
                   + (a[3] + b[3]*f)/(L - a[4]**2) - a[5]*L)


def n_bbo_o(lam):
    L = lam**2
    # Tamosauskas et al. 2018, 0.188-5.2 um
    return np.sqrt(1 + 0.90291*L/(L - 0.003926) + 0.83155*L/(L - 0.018786)
                   + 0.76536*L/(L - 60.01))


lp, ls = 1.064, 1.550
li = 1/(1/lp - 1/ls)                                     # Problem 1
E0 = np.sqrt(2*1e13/(n_bbo_o(1.064)*eps0*c))             # Problem 2
Eat = e/(4*np.pi*eps0*a0**2)
Lc_ln = 1.064/(4*(n_ln_e(0.532) - n_ln_e(1.064)))        # Problem 3
Lc_bbo = 1.064/(4*(n_bbo_o(0.532) - n_bbo_o(1.064)))
for T in (25, 100):                                      # Problem 4
    print('T =', T, 'C, QPM period [um]:', 1/(n_ln_e(lp, T)/lp - n_ln_e(ls, T)/ls - n_ln_e(li, T)/li))
print('li [um] =', li)
print('E0 [V/m] =', E0, ' E0/Eat =', E0/Eat)
print('Lc LN [um] =', Lc_ln, ' Lc BBO [um] =', Lc_bbo)
