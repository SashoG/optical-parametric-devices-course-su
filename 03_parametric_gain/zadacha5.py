"""Лекция 3, Параметрично усилване. ЗАДАЧА С PYTHON (решение).
Задача 5: изчерпване на напомпването в BBO OPA.

Решава уравненията на свързаните вълни и намира дължината с максимален сигнал.
Използва opa.py.

Пускане (от папката на лекцията): python zadacha5.py
"""
import numpy as np
from opa import *
GW = 1e13                  # 1 GW/cm^2 in W/m^2
lp, ls, Ip = 0.8, 1.3, 40*GW
th = bbo_typeI_theta(lp, ls); li = idler(lp, ls); d = bbo_deff_I(th)
npp, ns, ni = n_bbo_eth(lp, th), n_bbo_o(ls), n_bbo_o(li)
Is0 = 1e-3*GW
z, Ipz, Isz, Iiz = coupled(lp, ls, npp, ns, ni, d, Ip, Is0, 8e-3, npts=16001)
j = first_peak(Isz)                         # first maximum of the signal
print(z[j]*1e3, (Isz[j]-Is0)/Ip, Iiz[j]/Ip) # L_opt [mm], eta_s, eta_i
G1 = Gamma(lp, ls, npp, ns, ni, d, Ip)
print(np.log(4*lp*Ip/(ls*Is0))/(2*G1)*1e3)  # estimate (5.1) [mm]
mr = (Isz-Is0)*ls - Iiz*li                  # Manley-Rowe: photon fluxes
print(abs(mr).max()/(Iiz*li).max())
