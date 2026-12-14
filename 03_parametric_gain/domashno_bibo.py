"""Лекция 3, Параметрично усилване. ДОМАШНО.
Числата за домашното с BIBO (файл „03 Параметрично усилване - домашно.pdf“).

BIBO, напомпване 800 nm, равнина x–z: ъгли на синхронизъм за сигнал 1,1–1,6 µm,
спектър на усилване при среза 169°, сравнение с BBO, GVM и GVD около израждането.
Използва opa.py.

Пускане (от папката на лекцията): python domashno_bibo.py
"""
import sys, warnings; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
from opa import *
GW=1e13
lp=0.8; L=3e-3; I=30
def th_bibo(ls):
    li=idler(lp,ls); f=lambda t: n_bibo_xz(lp,t)/lp-n_bibo('y',ls)/ls-n_bibo('y',li)/li
    return brentq(f,1e-3,np.radians(25))
print("indices at 0.8: nx ny nz", n_bibo('x',.8),n_bibo('y',.8),n_bibo('z',.8))
for ls in [1.1,1.2,1.3,1.4,1.5,1.6]:
    t=th_bibo(ls); li=idler(lp,ls)
    print("ls=%.1f li=%.3f theta=%.2f (169-?) n_p=%.5f n_s=%.5f n_i=%.5f"%(ls,li,180-np.degrees(t),n_bibo_xz(lp,t),n_bibo('y',ls),n_bibo('y',li)))
thc=np.radians(180-169.0); thc=np.radians(11.0)  # cut 169° ≡ 11° от z
nup=c/(lp*1e-6); nu=np.linspace(nup/2*1.0000001,c/0.95e-6,100001); lam=c/nu*1e6
li=idler(lp,lam)
dk=k(n_bibo_xz(lp,thc),lp)-k(n_bibo('y',lam),lam)-k(n_bibo('y',li),li)
d=3.2e-12*abs(np.cos(thc))
Gam=Gamma(lp,lam,n_bibo_xz(lp,thc),n_bibo('y',lam),n_bibo('y',li),d,I*GW)
G=gain(Gam,dk,L)
m=np.nan_to_num(G)>=np.nanmax(G)/2
print("theta_c=169.0: Gmax=%.3g at ls=%.3f; half-max signal band %.3f-%.3f um (with mirror idler) ; deff=%.3f; Gam(1.6)=%.3f/mm"%(np.nanmax(G),lam[np.nanargmax(G)],lam[m].min(),lam[m].max(),d*1e12,Gamma(lp,1.6,n_bibo_xz(lp,thc),n_bibo('y',1.6),n_bibo('y',1.6),d,I*GW)*1e-3))
print("   FWHM in nu (signal side only; full band around degeneracy is twice this) %.1f THz"%((nu[m].max()-nu[m].min())*1e-12))
# срезът от старото домашно, θ = 168° (= 12° от z): няма синхронизъм
for thd in [168.0,168.5,169.0]:
    t=np.radians(180-thd); dk0=k(n_bibo_xz(lp,t),lp)-2*k(n_bibo('y',1.6),1.6)
    print("cut %.1f: dk at degeneracy %.0f /m, min |dk| over band %.0f /m"%(thd,dk0,np.min(abs(k(n_bibo_xz(lp,t),lp)-k(n_bibo('y',lam),lam)-k(n_bibo('y',li),li)))))
# сравнение с BBO при неговия ъгъл на израждане, същите L и I
thb=bbo_typeI_theta(lp,1.6); db=bbo_deff_I(thb)
dkb=bbo_typeI_dk(lp,lam,thb); Gb=gain(Gamma(lp,lam,n_bbo_eth(lp,thb),n_bbo_o(lam),n_bbo_o(li),db,I*GW),dkb,L)
mb=np.nan_to_num(Gb)>=np.nanmax(Gb)/2
print("BBO deg theta=%.2f Gmax=%.3g FWHM %.1f THz band %.3f-%.3f"%(np.degrees(thb),np.nanmax(Gb),(nu[mb].max()-nu[mb].min())*1e-12,lam[mb].min(),lam[mb].max()))
# GVM напомпване–сигнал при израждане за BIBO (напомпване e в x–z при 11°), групов показател числено
ngp=group_index(lambda l: n_bibo_xz(l,thc),lp); ngs=group_index(lambda l: n_bibo('y',l),1.6)
print("BIBO GVM p-s at 1.6: %.1f fs/mm; L_split for 100 fs = %.2f mm"%((ngp-ngs)/c*1e12, 100e-15/abs((ngp-ngs)/c)*1e3))
ngpb=group_index(lambda l: n_bbo_eth(l,thb),lp); ngsb=group_index(n_bbo_o,1.6)
print("BBO GVM p-s at 1.6: %.1f fs/mm"%((ngpb-ngsb)/c*1e12))
# GVD на сигнала при 1,6 µm (подсказка към т. 5)
print("beta2 at 1.6 um: BBO (o) %.1f fs2/mm, BIBO (y) %.1f fs2/mm"%(beta2(n_bbo_o,1.6)*1e27, beta2(lambda l: n_bibo('y',l),1.6)*1e27))
