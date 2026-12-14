"""Лекция 3, Параметрично усилване. КЪМ ЧЕТИВОТО.
Числата в разд. „Изтощаване на напомпването и ефективност на OPA“.

BBO тип I, 800 → 1300 nm, 40 GW/cm²: оптимална дължина и ефективност при две нива
на засяване, сравнение с оценката при неизчерпващо се напомпване. Използва opa.py.

Пускане (от папката на лекцията): python chetivo_chisla_izcherpvane.py
"""
import sys, warnings; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
from opa import *
GW=1e13
lp,ls,I=0.8,1.3,40
th=bbo_typeI_theta(lp,ls); li=idler(lp,ls); d=bbo_deff_I(th)
npp,ns,ni=n_bbo_eth(lp,th),n_bbo_o(ls),n_bbo_o(li)
G1=Gamma(lp,ls,npp,ns,ni,d,I*GW)
for f in [2.5e-5,2.5e-3]:
    z,Ip,Is,Ii=coupled(lp,ls,npp,ns,ni,d,I*GW,f*I*GW,8e-3,npts=16001)
    j=first_peak(Is)
    print("seed frac %.1e (%.3g GW/cm2): Lopt=%.3f mm, eta_s=%.4f eta_i=%.4f G=%.4g; undepleted Lsat=%.3f mm"%(f,f*I,z[j]*1e3,(Is[j]-f*I*GW)/(I*GW),Ii[j]/(I*GW),Is[j]/(f*I*GW),np.log(4*(lp/ls)/f)/(2*G1)*1e3))
f=2.5e-5
z,Ip,Is,Ii=coupled(lp,ls,npp,ns,ni,d,I*GW,f*I*GW,8e-3,npts=16001); Lopt=z[first_peak(Is)]
for L in np.linspace(0.9,1.5,7)*Lopt:
    print("L=%.2f mm: gauss-space %.3f, gauss space+time %.3f"%(L*1e3,eta_beam(lp,ls,npp,ns,ni,d,I*GW,f,L),eta_beam(lp,ls,npp,ns,ni,d,I*GW,f,L,temporal=True,nr=40,nt=31)))
