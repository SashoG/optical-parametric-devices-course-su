"""Лекция 3, Параметрично усилване. КЪМ ЧЕТИВОТО И ЗАДАЧИТЕ.
Числата в разд. „Числено пресмятане на усилването“ и в отговорите на задачи 1–4.

Пример от текста: BBO тип I, 800 → 1200 nm, 3 mm, 40 GW/cm².
З1: усилване на OPA; З2: ъглова приемлива ширина; З3: праг на SRO с PPLN; З4: ширина на лентата.
Използва opa.py.

Пускане (от папката на лекцията): python chetivo_i_zadachi_chisla.py
"""
import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from opa import *
GW=1e13  # 1 GW/cm² в W/m²
out={}
def P(*a): print(*a)
# ===== Четиво, разд. „Пример: OPA с BBO“: BBO тип I 0,8 -> 1,2 µm, 3 mm, 40 GW/cm² =====
# (и същото при 0,4 -> 0,6 µm; сравнение със Sennaroglu)
for lp,ls,L,I in [(0.8,1.2,3e-3,40),(0.4,0.6,3e-3,40)]:
    th=bbo_typeI_theta(lp,ls); li=idler(lp,ls); d=bbo_deff_I(th)
    G_=Gamma(lp,ls,n_bbo_eth(lp,th),n_bbo_o(ls),n_bbo_o(li),d,I*GW)
    P("EX",lp,ls,"li=%.3f th=%.2f deff=%.2f Gam=%.3f/mm GL=%.2f G=%.3g Ghg=%.3g"%(li,np.degrees(th),d*1e12,G_*1e-3,G_*L,gain(G_,0,L),0.25*np.exp(2*G_*L)))
# ===== Задача 1: усилване на OPA, BBO тип I 0,8 -> 1,3 µm, 3 mm, 40 GW/cm² =====
lp,ls,L,I=0.8,1.3,3e-3,40
th=bbo_typeI_theta(lp,ls); li=idler(lp,ls); d=bbo_deff_I(th)
npp,ns,ni=n_bbo_eth(lp,th),n_bbo_o(ls),n_bbo_o(li)
G1=Gamma(lp,ls,npp,ns,ni,d,I*GW)
P("P1 li=%.4f um th=%.3f deg np=%.5f ns=%.5f ni=%.5f deff=%.3f pm/V Gam=%.4f /mm GL=%.3f G=%.4g Ghg=%.4g Gi/Is0=%.4g"%(li,np.degrees(th),npp,ns,ni,d*1e12,G1*1e-3,G1*L,gain(G1,0,L),0.25*np.exp(2*G1*L),(gain(G1,0,L)-1)*(1/ls)/(1/li)*0+ (ls/li)*(gain(G1,0,L)-1)))
P("   photon E idler eV %.4f"%(1.239841984/li))
# ===== Задача 2: ъглова приемлива ширина; отклонение 0,05° (вътрешен ъгъл) =====
for dth in [0.02,0.05,0.1]:
    dk=bbo_typeI_dk(lp,ls,th+np.radians(dth))
    P("P2 dth=%.2f dk=%.1f /m dk/2Gam=%.3f G=%.4g ratio=%.3g"%(dth,dk,dk/2/G1,gain(G1,dk,L),gain(G1,dk,L)/gain(G1,0,L)))
# ъглов допуск (FWHM на G при високо усилване)
ths=np.radians(np.linspace(-0.3,0.3,60001))+th
Gs=gain(G1,np.array([bbo_typeI_dk(lp,ls,t) for t in ths[::10]]),L); tt=np.degrees(ths[::10]-th)
m=Gs>=Gs.max()/2; P("   angular FWHM (deg, internal) %.4f"%(tt[m].max()-tt[m].min()))
dkdth=(bbo_typeI_dk(lp,ls,th+1e-6)-bbo_typeI_dk(lp,ls,th-1e-6))/2e-6
P("   dDk/dth = %.4g 1/(m rad)"%dkdth, " hg formula FWHM deg=%.4f"%(np.degrees(2*2*np.sqrt(np.log(2)*G1/L)/abs(dkdth))))
# ===== Задача 3: праг на SRO, PPLN, 1064 -> 1550 nm, L = 50 mm, Rs = 0,98, deff = (2/π)·20,3 pm/V =====
lp,ls,L,T=1.064,1.55,50e-3,100.0
li=idler(lp,ls); d=(2/np.pi)*20.3e-12
npp,ns,ni=n_ln_e(lp,T),n_ln_e(ls,T),n_ln_e(li,T)
for Rs in [0.98]:
    GL=np.arccosh(1/np.sqrt(Rs)); Gth=GL/L
    G1GW=Gamma(lp,ls,npp,ns,ni,d,1*GW)
    Ith=(Gth/G1GW)**2*GW
    P("P3 li=%.4f np ns ni %.4f %.4f %.4f GthL=%.4f (approx sqrt(1-R)=%.4f) Gth=%.3f/m Ith=%.4g W/m2 = %.4g kW/cm2"%(li,npp,ns,ni,GL,np.sqrt(1-Rs),Gth,Ith,Ith*1e-7))
    for w0 in [30e-6,50e-6]:
        P("   power for flat-top radius %g um: %.3g W; Gaussian peak w0 (P=pi w0^2 I/2): %.3g W"%(w0*1e6,Ith*np.pi*w0**2,Ith*np.pi*w0**2/2))
    # за сравнение: DRO с Ri = 0,98
    P("   DRO Ri=Rs=0.98: (GL)^2 ~ (1-Rs)(1-Ri)/4 = %.3g; ratio SRO/DRO=%.0f"%((1-Rs)*(1-Rs)/4,4/(1-Rs)))
    P("   Gamma at 1 GW/cm2 %.3f /mm"%(G1GW*1e-3))
# ===== Задача 4: ширина на лентата, BBO тип I, 800 nm, 4 mm, 50 GW/cm² =====
lp,L,I=0.8,4e-3,50
for ls in [1.3,1.6]:
    th=bbo_typeI_theta(lp,ls); li=idler(lp,ls); d=bbo_deff_I(th)
    G_=Gamma(lp,ls,n_bbo_eth(lp,th),n_bbo_o(ls),n_bbo_o(li),d,I*GW)
    ngs,ngi=group_index(n_bbo_o,ls),group_index(n_bbo_o,li)
    dsi=(ngs-ngi)/c  # s/m
    lam=np.linspace(1.0,2.4,140001)
    lam=lam[(lam>0.85*ls)&(lam<1.15*ls*1.4)]
    dk=np.array([bbo_typeI_dk(lp,x,th) for x in lam])
    Gs=gain(G_,dk,L); nu=c/(lam*1e-6)
    m=Gs>=Gs.max()/2; dnu=nu[m].max()-nu[m].min()
    # ниско усилване (същата геометрия), FWHM на sinc²
    low=np.sinc(dk*L/2/np.pi)**2; m2=low>=0.5; dnu_low=nu[m2].max()-nu[m2].min()
    b2=beta2(n_bbo_o,1.6)
    hg=2*np.sqrt(np.log(2))/np.pi*np.sqrt(G_/L)/abs(dsi) if abs(dsi)>1e-16 else np.nan
    deg=2*np.log(2)**0.25/np.pi*(G_/L)**0.25/np.sqrt(2*abs(b2))
    P("P4 ls=%.2f li=%.3f th=%.2f GL=%.2f Gmax=%.3g ngs=%.4f ngi=%.4f dsi=%.1f fs/mm  exactFWHM=%.2f THz (%.0f nm) lowgainFWHM=%.2f THz  formula1=%.2f THz formula2(deg)=%.2f THz  b2(1.6)=%.1f fs2/mm"%(ls,li,np.degrees(th),G_*L,Gs.max(),ngs,ngi,dsi*1e15*1e-3,dnu*1e-12,(lam[m].max()-lam[m].min())*1e3,dnu_low*1e-12,hg*1e-12,deg*1e-12,b2*1e30*1e-3))
