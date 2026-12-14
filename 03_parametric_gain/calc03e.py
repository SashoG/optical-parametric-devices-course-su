import sys, warnings; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
from opa import *
GW=1e13
# SRO plane-wave efficiency: N sin^2u/u^2 = 1, depletion sin^2 u
for N in [1.01,1.5,2.0,np.pi**2/4,3.0,4.0]:
    u=brentq(lambda u: N*np.sin(u)**2/u**2-1,1e-6,np.pi-1e-6) if N<=np.pi**2/4+1e-9 else brentq(lambda u: N*np.sin(u)**2/u**2-1,np.pi/2,np.pi-1e-6)
    print("N=%.3f u=%.4f depletion=%.4f converted photons/Nth=%.4f"%(N,u,np.sin(u)**2,N*np.sin(u)**2))
# FM table
rows=[]
lp,ls=0.8,1.3; li=idler(lp,ls)
th=bbo_typeI_theta(lp,ls); d=bbo_deff_I(th); n3=(n_bbo_eth(lp,th),n_bbo_o(ls),n_bbo_o(li))
rows.append(("BBO ooe",lp,ls,np.degrees(th),d,n3))
f=lambda t: n_bibo_xz(lp,t)/lp-n_bibo('y',ls)/ls-n_bibo('y',li)/li
tb=brentq(f,1e-3,np.radians(25)); d=3.2e-12*abs(np.cos(tb)); n3=(n_bibo_xz(lp,tb),n_bibo('y',ls),n_bibo('y',li))
rows.append(("BIBO ooe x-z",lp,ls,180-np.degrees(tb),d,n3))
lp2,ls2=1.064,1.55; li2=idler(lp2,ls2); T=100
rows.append(("PPLN eee",lp2,ls2,np.nan,(2/np.pi)*20.3e-12,(n_ln_e(lp2,T),n_ln_e(ls2,T),n_ln_e(li2,T))))
lp3=1.064; ls3=1.55
th3=bbo_typeI_theta(lp3,ls3); d3=bbo_deff_I(th3); rows.append(("BBO ooe",lp3,ls3,np.degrees(th3),d3,(n_bbo_eth(lp3,th3),n_bbo_o(ls3),n_bbo_o(idler(lp3,ls3)))))
for name,lp_,ls_,thd,d,(a,b,cc) in rows:
    FM=(d*1e12)**2/(a*b*cc); G=Gamma(lp_,ls_,a,b,cc,d,GW)
    print("%-14s lp=%.3f ls=%.2f li=%.3f th=%s deff=%.2f FM=%.3f pm2/V2 Gam(1GW/cm2)=%.3f /mm, L for GL=5 at 10 GW/cm2: %.2f mm"%(name,lp_,ls_,idler(lp_,ls_),"%.2f"%thd,d*1e12,FM,G*1e-3,5/(G*np.sqrt(10))*1e3))
# BBO magic check vs Petrov table5 (degenerate theta at 0.716)
print("BBO degenerate theta at 0.716:",np.degrees(bbo_typeI_theta(0.716,1.432)))
# idler absorption: Γeff = sqrt(Γ²+(α/4)²) - α/4 ; table
for r in [0,0.5,1,2,4,10]:
    print("alpha/Gamma=%g  Geff/G=%.3f  approx 2Γ/α=%.3f"%(r,np.sqrt(1+(r/4)**2)-r/4, (2/r if r>0 else np.nan)))
