"""Лекция 1, Въведение. МОДУЛ (библиотека, не се пуска самостоятелно).
Показатели на пречупване, използвани в четивото на лекция 1.

Функции (λ в µm):
  n_ln_e(λ, T)  5 % MgO:LiNbO3, необикновен лъч; Gayer et al., Appl. Phys. B 91, 343 (2008)
  n_bbo_o(λ), n_bbo_e(λ)  BBO; Tamošauskas et al., Opt. Mater. Express 8, 1410 (2018)
Константи в SI: c, eps0, e, h, a0 (боров радиус).
Използва се от chetivo_figuri.py и chetivo_primer_usilvane.py.
"""
import numpy as np
c=299792458; eps0=8.8541878128e-12; e=1.602176634e-19; h=6.62607015e-34; a0=5.29177210903e-11
def n_ln_e(lam_um,T=24.5):
    # Gayer et al., Appl. Phys. B 91, 343 (2008), 5 mol% MgO:CLN, extraordinary
    a=[5.756,0.0983,0.2020,189.32,12.52,1.32e-2]; b=[2.860e-6,4.700e-8,6.113e-8,1.516e-4]
    f=(T-24.5)*(T+570.82); L=lam_um**2
    return np.sqrt(a[0]+b[0]*f+(a[1]+b[1]*f)/(L-(a[2]+b[2]*f)**2)+(a[3]+b[3]*f)/(L-a[4]**2)-a[5]*L)
def n_bbo_o(l): L=l**2; return np.sqrt(1+0.90291*L/(L-0.003926)+0.83155*L/(L-0.018786)+0.76536*L/(L-60.01))  # Tamosauskas 2018
def n_bbo_e(l): L=l**2; return np.sqrt(1+1.151075*L/(L-0.007142)+0.21803*L/(L-0.02259)+0.656*L/(L-263))
