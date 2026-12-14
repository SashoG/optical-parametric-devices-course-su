"""Лекция 2, Фазов синхронизъм. КЪМ ЧЕТИВОТО: пример от приложението.
Раздел „Моделиране на условията за синхронизъм“: ъгъл на BBO, тип I (e → o + o).

Кратък самостоятелен пример; на него се опира и задача 5 (Python).

Пускане (от папката на лекцията): python chetivo_primer_theta_bbo.py
"""
import numpy as np
from scipy.optimize import brentq


# BBO, Tamosauskas et al., Opt. Mater. Express 8, 1410 (2018); lambda in um
def n_o(l): L = l**2; return np.sqrt(1+0.90291*L/(L-0.003926)+0.83155*L/(L-0.018786)+0.76536*L/(L-60.01))
def n_e(l): L = l**2; return np.sqrt(1+1.151075*L/(L-0.007142)+0.21803*L/(L-0.02259)+0.656*L/(L-263))


def n_th(l, th):            # extraordinary index at angle th, eq. (ntheta)
    return 1/np.sqrt(np.cos(th)**2/n_o(l)**2 + np.sin(th)**2/n_e(l)**2)


def dk_typeI(th, lp, ls):   # e -> o + o, 1/um
    li = 1/(1/lp - 1/ls)
    return 2*np.pi*(n_th(lp, th)/lp - n_o(ls)/ls - n_o(li)/li)


lp, ls = 0.8, 1.3
th_m = brentq(dk_typeI, np.radians(1), np.radians(89), args=(lp, ls))
print(np.degrees(th_m))     # 20.30 deg
