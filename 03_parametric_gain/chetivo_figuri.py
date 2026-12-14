"""Лекция 3, Параметрично усилване. КЪМ ЧЕТИВОТО: фигури.
Всички фигури в четивото на лекция 3.

Усилване срещу ΔkL, изчерпване на напомпването, спектри на усилване, праг на SRO и др.
Записва ги в fig/. Използва opa.py.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import sys, warnings; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); warnings.filterwarnings('ignore')
from opa import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import figcomma; figcomma.use(); num = figcomma.num
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig') + '/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':150,'savefig.bbox':'tight','axes.grid':True,'grid.alpha':0.25})
C=['#2A6FDB','#D9480F','#7B2CBF','#1B2A41','#8A94A6']   # course palette: pump, signal, idler, navy, grey
CN=['#8A94A6','#1B2A41','#D9480F']                       # neutral sequence for curves that are not the three waves
GW=1e13
def save(f,name): f.savefig(OUT+name+'.pdf'); f.savefig(OUT+name+'.png',dpi=200); plt.close(f)

# Ф1: G(ΔkL)/G(0) за ΓL = 0.3, 2, 5
f,ax=plt.subplots(figsize=(6,3.4))
x=np.linspace(-30,30,3001)
for GL,cc in zip([0.3,2,5],CN):
    G=gain(GL,x,1.0)-1; ax.plot(x,G/G.max(),color=cc,label=r'$\Gamma L=$'+num(GL))
ax.plot(x,np.sinc(x/2/np.pi)**2,'k:',lw=1,label=r'sinc$^2(\Delta kL/2)$')
ax.set_xlabel(r'$\Delta k\,L$'); ax.set_ylabel(r'$(G-1)/(G_0-1)$'); ax.legend(frameon=False,fontsize=9); ax.set_xlim(-30,30)
save(f,'F1_gain_dk')

# Ф2: изчерпване, BBO тип I, 0.8 -> 1.3 µm, 40 GW/cm², Is0 = 1 MW/cm²
lp,ls,I=0.8,1.3,40; th=bbo_typeI_theta(lp,ls); li=idler(lp,ls); d=bbo_deff_I(th)
npp,ns,ni=n_bbo_eth(lp,th),n_bbo_o(ls),n_bbo_o(li); f0=2.5e-5
z,Ip,Is,Ii=coupled(lp,ls,npp,ns,ni,d,I*GW,f0*I*GW,6e-3,npts=6001)
G1=Gamma(lp,ls,npp,ns,ni,d,I*GW)
f,ax=plt.subplots(figsize=(6,3.4))
ax.plot(z*1e3,Ip/(I*GW),color=C[0],label='напомпване')
ax.plot(z*1e3,Is/(I*GW),color=C[1],label='сигнал (1,3 µm)')
ax.plot(z*1e3,Ii/(I*GW),color=C[2],label='допълнителна (2,08 µm)')
und=f0*gain(G1,0,z)
ax.plot(z*1e3,und,'--',color=C[1],lw=1,label='сигнал без изчерпване')
ax.axhline(lp/ls,color='gray',lw=0.8,ls=':'); ax.text(0.1,lp/ls+0.03,r'граница на Manley–Rowe $\lambda_p/\lambda_s$',fontsize=8,color='gray')
ax.set_ylim(0,1.05); ax.set_xlabel('z, mm'); ax.set_ylabel(r'$I/I_{p}(0)$'); ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.18),ncol=2)
save(f,'F2_depletion')

# Ф3: обща ефективност срещу L: плоска вълна, гаусов сноп, гаусов сноп + импулс
Ls=np.linspace(2.0,6.0,41)*1e-3
pw=[]; gs=[]; gst=[]
for L in Ls:
    z_,Ip_,Is_,Ii_=coupled(lp,ls,npp,ns,ni,d,I*GW,f0*I*GW,L,npts=3)
    pw.append(1-Ip_[-1]/(I*GW))
    gs.append(eta_beam(lp,ls,npp,ns,ni,d,I*GW,f0,L,nr=50))
    gst.append(eta_beam(lp,ls,npp,ns,ni,d,I*GW,f0,L,temporal=True,nr=36,nt=29))
f,ax=plt.subplots(figsize=(6,3.4))
ax.plot(Ls*1e3,pw,color=CN[0],label='плоска вълна')
ax.plot(Ls*1e3,gs,color=CN[1],label='гаусов сноп')
ax.plot(Ls*1e3,gst,color=CN[2],label='гаусов сноп и гаусов импулс')
ax.set_xlabel('L, mm'); ax.set_ylabel('обща ефективност $\\eta_s+\\eta_i$'); ax.set_ylim(0,1.05); ax.legend(frameon=False,fontsize=8)
save(f,'F3_eff_profile')
print("F3 max: plane %.2f, gauss %.2f at %.2f mm, gauss+t %.2f at %.2f mm"%(max(pw),max(gs),Ls[np.argmax(gs)]*1e3,max(gst),Ls[np.argmax(gst)]*1e3))

# Ф4: спектри на усилването, BBO тип I, 0.8 µm, 4 mm, 50 GW/cm²
L=4e-3; I4=50; nup=c/(lp*1e-6)
f,ax=plt.subplots(figsize=(6,3.4))
for ls0,cc in zip([1.1,1.3,1.6],CN):
    th=bbo_typeI_theta(lp,ls0)
    lam=np.linspace(1.0,2.6,8001); lii=idler(lp,lam)
    G=gain(Gamma(lp,lam,n_bbo_eth(lp,th),n_bbo_o(lam),n_bbo_o(lii),bbo_deff_I(th),I4*GW),bbo_typeI_dk(lp,lam,th),L)
    ax.plot(lam,G/np.nanmax(G),color=cc,label=(r'$\theta=%.2f^\circ$ (сигнал %.1f µm)'%(np.degrees(th),ls0)).replace('.',','))
ax.set_xlabel('дължина на вълната на сигнала/допълнителната вълна, µm'); ax.set_ylabel(r'$G/G_{max}$'); ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=3); ax.set_xlim(1.0,2.6)
save(f,'F4_bandwidth')

# Ф5: поглъщане на допълнителната вълна
r=np.linspace(0,10,400)
f,ax=plt.subplots(figsize=(5,3))
ax.plot(r,np.sqrt(1+(r/4)**2)-r/4,color=CN[1],label='точно')
ax.plot(r[r>2],2/r[r>2],'--',color=CN[2],label=r'$2\Gamma/\alpha_i$ (силно поглъщане)')
ax.set_xlabel(r'$\alpha_i/\Gamma$'); ax.set_ylabel(r'$\Gamma_{\rm eff}/\Gamma$'); ax.set_ylim(0,1.05); ax.legend(frameon=False,fontsize=8)
save(f,'F5_idler_abs')

# Ф6: праг (ΓL)_th срещу загуби за SRO и DRO
loss=np.logspace(-3,-0.3,200); R=1-loss
sro=np.arccosh(1/np.sqrt(R))
dro=[brentq(lambda x: np.cosh(x)-(1+np.sqrt(Rr*Rr))/(np.sqrt(Rr)+np.sqrt(Rr)),1e-9,5) for Rr in R]
f,ax=plt.subplots(figsize=(5.5,3.2))
ax.loglog(loss,sro,color=CN[1],label='SRO ($R_i=0$)'); ax.loglog(loss,dro,color=CN[2],label='DRO ($R_s=R_i=R$)')
ax.set_xlabel(r'загуби за обиколка $1-R$'); ax.set_ylabel(r'$(\Gamma L)_{th}$'); ax.legend(frameon=False,fontsize=8)
save(f,'F6_threshold')
print("DRO check R=0.98: GL=%.4f approx (1-R)/2=%.4f ; SRO %.4f"%(dro[np.argmin(abs(R-0.98))],0.01,np.arccosh(1/np.sqrt(0.98))))

# Ф7: SRO изчерпване срещу N
N=np.linspace(1,6,500); dep=[]
for n in N:
    if n<=1: dep.append(0); continue
    lo,hi=(1e-6,np.pi/2) if n<=np.pi**2/4 else (np.pi/2,np.pi-1e-9)
    u=brentq(lambda u: n*np.sin(u)**2/u**2-1,lo,hi); dep.append(np.sin(u)**2)
f,ax=plt.subplots(figsize=(5.5,3.2))
ax.plot(N,dep,color=C[0],label='изчерпване на напомпването')
ax.plot(N,np.array(dep)*N/N.max(),color=CN[1],label='преобразувани фотони (норм.)')
ax.axvline(np.pi**2/4,color='gray',ls=':',lw=0.8); ax.text(np.pi**2/4+0.05,0.1,r'$N=\pi^2/4$',fontsize=8)
ax.set_xlabel(r'$N=I_p/I_{p,th}$'); ax.set_ylabel('дял'); ax.set_ylim(0,1.05); ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=2)
save(f,'F7_sro_eff')
