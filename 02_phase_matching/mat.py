"""Лекция 2, Фазов синхронизъм. МОДУЛ (библиотека, не се пуска самостоятелно).
Показатели на пречупване и функции за синхронизъм (лекция 2).

Sellmeier (λ в µm):
  bbo_o, bbo_e    BBO, Tamošauskas et al., OME 8, 1410 (2018), 0,188–5,2 µm
  bboE_o, bboE_e  BBO, Eimerl et al., JAP 62, 1968 (1987), 0,22–1,06 µm (за сравнение)
  ktp_x/y/z       KTP, Kato & Takaoka, Appl. Opt. 41, 5040 (2002), 20 °C
  ln_e            MgO:LN, Gayer et al., APB 91, 343 (2008)
Други: ne_theta (необикновен показател при ъгъл θ), idler, walkoff (ъгъл на отклонение
на снопа), dk_bbo (Δk за BBO тип I), theta_pm (ъгъл на синхронизъм).
"""
import numpy as np
c=299792458.0; eps0=8.8541878128e-12
# BBO: Tamosauskas et al., Opt. Mater. Express 8, 1410 (2018), 0.188-5.2 um
def bbo_o(l): L=l**2; return np.sqrt(1+0.90291*L/(L-0.003926)+0.83155*L/(L-0.018786)+0.76536*L/(L-60.01))
def bbo_e(l): L=l**2; return np.sqrt(1+1.151075*L/(L-0.007142)+0.21803*L/(L-0.02259)+0.656*L/(L-263))
# BBO: Eimerl et al., J. Appl. Phys. 62, 1968 (1987), 0.22-1.06 um
def bboE_o(l): L=l**2; return np.sqrt(2.7405+0.0184/(L-0.0179)-0.0155*L)
def bboE_e(l): L=l**2; return np.sqrt(2.3730+0.0128/(L-0.0156)-0.0044*L)
# KTP: Kato & Takaoka, Appl. Opt. 41, 5040 (2002), 20 C, 0.43-3.54 um
def ktp_x(l): L=l**2; return np.sqrt(3.29100+0.04140/(L-0.03978)+9.35522/(L-31.45571))
def ktp_y(l): L=l**2; return np.sqrt(3.45018+0.04341/(L-0.04597)+16.98825/(L-39.43799))
def ktp_z(l): L=l**2; return np.sqrt(4.59423+0.06206/(L-0.04763)+110.80672/(L-86.12171))
# MgO:LN extraordinary: Gayer et al., Appl. Phys. B 91, 343 (2008)
def ln_e(l,T=24.5):
    a=[5.756,0.0983,0.2020,189.32,12.52,1.32e-2]; b=[2.860e-6,4.700e-8,6.113e-8,1.516e-4]
    f=(T-24.5)*(T+570.82); L=l**2
    return np.sqrt(a[0]+b[0]*f+(a[1]+b[1]*f)/(L-(a[2]+b[2]*f)**2)+(a[3]+b[3]*f)/(L-a[4]**2)-a[5]*L)
def ne_theta(no,ne,th): return 1/np.sqrt(np.cos(th)**2/no**2+np.sin(th)**2/ne**2)
def idler(lp,ls): return 1/(1/lp-1/ls)
def walkoff(no,ne,th):
    n=ne_theta(no,ne,th); return np.arctan(0.5*n**2*(1/ne**2-1/no**2)*np.sin(2*th))
from scipy.optimize import brentq
def dk_bbo(th,lp,ls,typ,o=bbo_o,e=bbo_e):
    li=idler(lp,ls)
    np_=ne_theta(o(lp),e(lp),th)
    ns=o(ls) if typ in('I','IIi') else ne_theta(o(ls),e(ls),th)   # IIi: signal o, idler e ; IIs: signal e, idler o
    ni=o(li) if typ in('I','IIs') else ne_theta(o(li),e(li),th)
    return 2*np.pi*(np_/lp-ns/ls-ni/li)  # 1/um
def theta_pm(lp,ls,typ,**kw):
    f=lambda t: dk_bbo(t,lp,ls,typ,**kw)
    th=np.linspace(1e-4,np.pi/2-1e-4,2000); v=f(th); idx=np.where(np.sign(v[:-1])!=np.sign(v[1:]))[0]
    return [brentq(f,th[i],th[i+1]) for i in idx]
