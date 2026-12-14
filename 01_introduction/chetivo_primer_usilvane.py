"""Лекция 1, Въведение. КЪМ ЧЕТИВОТО: пример от приложението.
Пример от разд. „Параметрично срещу лазерно усилване“.

PPLN, 1064 nm → 1550 nm + 3393 nm, L = 2 cm, deff = 12,9 pm/V, T = 100 °C.
Пресмята Γ, ΓL и усилването G = cosh²(ΓL) при 1 MW/cm² и 100 MW/cm².
Използва mat01.py.

Пускане (от папката на лекцията): python chetivo_primer_usilvane.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mat01 import n_ln_e
c=299792458; eps0=8.8541878128e-12
lp,ls=1.064e-6,1.55e-6; li=1/(1/lp-1/ls)
T=100; npp,ns,ni=[n_ln_e(x*1e6,T) for x in (lp,ls,li)]
d=12.9e-12; L=0.02
k=8*np.pi**2*d**2/(ns*ni*npp*eps0*c*ls*li)   # Gamma^2 = k * Ip
for I in [1e6*1e4,1e8*1e4]:
    G=np.sqrt(k*I)
    print(I/1e4,'W/cm2 Gamma 1/cm',G/100,'GL',G*L,'gain cosh2',np.cosh(G*L)**2)
# OPG from vacuum noise needs G ~ 1e10..1e12: required GL and Ip for L = 2 cm
for Gt in [1e10,1e12]:
    x=np.arccosh(np.sqrt(Gt)); print('OPG G=%.0e: GL=%.2f, Ip=%.0f MW/cm2'%(Gt,x,(x/L)**2/k/1e10))
