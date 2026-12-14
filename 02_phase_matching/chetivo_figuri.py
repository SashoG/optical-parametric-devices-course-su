"""Лекция 2, Фазов синхронизъм. КЪМ ЧЕТИВОТО: фигури.
Всички фигури в четивото на лекция 2.

Повърхнини на показателите, криви на синхронизъм, усилване срещу ΔkL, QPM и др.
Записва ги в fig/. Използва mat.py.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import sys; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mat import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..', 'common'))
import figcomma; figcomma.use(); num=figcomma.num
from matplotlib.patches import Ellipse, Rectangle, Polygon
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'fig')+'/'; os.makedirs(out,exist_ok=True)
C=dict(p='#2a6fdb',s='#d9480f',i='#7b2cbf',g='#555',k='#222')
d=np.degrees
# ===== Фиг. F1: повърхнини на показателите =====
fig,axs=plt.subplots(1,2,figsize=(9.5,3.8))
ax=axs[0]; t=np.linspace(0,np.pi/2,300)
no,ne,ns=1.0,0.72,0.86   # illustrative (exaggerated)
x=lambda r,t: r*np.sin(t); y=lambda r,t: r*np.cos(t)
ax.plot(x(no,t),y(no,t),color=C['p'],ls='--',lw=1.2); ax.text(0.80,0.66,r'$n_o(\omega_p)$',color=C['p'])
nt=ne_theta(no,ne,t); ax.plot(x(nt,t),y(nt,t),color=C['p'],lw=2); ax.text(0.73,0.08,r'$n_e(\omega_p,\theta)$',color=C['p'])
ax.plot(x(ns,t),y(ns,t),color=C['s'],lw=2); ax.text(0.36,0.62,r'$n_o(\omega_s)$',color=C['s'])
thm=brentq(lambda a: ne_theta(no,ne,a)-ns,0.01,1.5)
ax.plot([0,1.05*np.sin(thm)],[0,1.05*np.cos(thm)],color=C['k'],lw=1); ax.plot(x(ns,thm),y(ns,thm),'ko',ms=5)
a=np.linspace(0,thm,50); ax.plot(0.25*np.sin(a),0.25*np.cos(a),color=C['k'],lw=0.8); ax.text(0.07,0.29,r'$\theta_m$')
ax.annotate('',xy=(0,1.12),xytext=(0,0),arrowprops=dict(arrowstyle='-|>',color=C['g'])); ax.text(0.02,1.1,'z (опт. ос)',color=C['g'])
ax.text(1.04*np.sin(thm)+0.02,1.04*np.cos(thm),r'$\mathbf{k}$')
ax.set_xlim(0,1.15); ax.set_ylim(0,1.18); ax.set_aspect('equal'); ax.axis('off'); ax.set_title('(а) схема (двулъчепречупването е преувеличено)',fontsize=9)
ax=axs[1]; th=np.linspace(0,90,400); tr=np.radians(th)
ax.plot(th,ne_theta(bbo_o(0.8),bbo_e(0.8),tr),color=C['p'],lw=2,label=r'$n_e(\lambda_p=800\,$nm$,\theta)$')
ax.axhline(bbo_o(1.6),color=C['s'],lw=2,label=r'$n_o(\lambda_s=\lambda_i=1600\,$nm$)$')
t0=brentq(lambda a: ne_theta(bbo_o(.8),bbo_e(.8),a)-bbo_o(1.6),0.1,1.5); ax.plot(d(t0),bbo_o(1.6),'ko'); ax.annotate(r'$\theta_m=$'+num(d(t0),'{:.1f}')+'°',(d(t0),bbo_o(1.6)),(d(t0)+15,bbo_o(1.6)+0.008),arrowprops=dict(arrowstyle='->'))
ax.set_xlabel(r'$\theta$, °'); ax.set_ylabel('показател на пречупване'); ax.legend(frameon=False,fontsize=8,loc='lower left'); ax.set_title('(б) BBO, изроден OPA тип I',fontsize=9)
fig.tight_layout(); fig.savefig(out+'F1.pdf'); plt.close()
print('F1 theta', d(t0))
# ===== Фиг. F2: фазови диаграми =====
fig,axs=plt.subplots(1,2,figsize=(9,4))
def arr(ax,ph,r,col,lab,x0=0,y0=0,lw=2,ls='-'):
    dx,dy=r*np.cos(ph),r*np.sin(ph); ax.annotate('',xy=(x0+dx,y0+dy),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',lw=lw,color=col,ls=ls))
    ax.text(x0+dx*1.08,y0+dy*1.08,lab,color=col,ha='center',va='center')
for ax,(fs,fi,ttl) in zip(axs,[(30,60,r'(а) $\Phi=\varphi_p-\varphi_s-\varphi_i=-\pi/2$: усилване'),(-30,-60,r'(б) $\Phi=+\pi/2$: обратно преобразуване')]):
    fs,fi=np.radians(fs),np.radians(fi)
    arr(ax,0,1.0,C['p'],r'$A_p$'); arr(ax,fs,0.6,C['s'],r'$A_s$'); arr(ax,fi,0.5,C['i'],r'$A_i$')
    ps=np.pi/2+0-fi; pi_=np.pi/2+0-fs; pp=np.pi/2+fs+fi
    arr(ax,ps,0.22,C['s'],r'$\delta A_s$',0.6*np.cos(fs),0.6*np.sin(fs),lw=1.5)
    arr(ax,pi_,0.22,C['i'],r'$\delta A_i$',0.5*np.cos(fi),0.5*np.sin(fi),lw=1.5)
    arr(ax,pp,0.22,C['p'],r'$\delta A_p$',1.0,0,lw=1.5)
    ax.axhline(0,color='#bbb',lw=0.6); ax.axvline(0,color='#bbb',lw=0.6)
    ax.set_xlim(-0.3,1.4); ax.set_ylim(-0.85,0.85); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(ttl,fontsize=9)
fig.tight_layout(); fig.savefig(out+'F2.pdf'); plt.close()
# ===== Фиг. F3: усилване срещу ΔkL =====
fig,ax=plt.subplots(figsize=(6,3.6)); x=np.linspace(-30,30,2001)
for GL,col in [(0.5,C['g']),(2,C['i']),(5,C['s'])]:
    g=np.sqrt((GL**2-(x/2)**2).astype(complex)); G=(GL**2)*np.abs(np.sinh(g)/g)**2
    ax.plot(x,G/G.max(),color=col,lw=2,label=r'$\Gamma L=$'+num(GL))
ax.plot(x,np.sinc(x/2/np.pi)**2,'k:',lw=1,label=r'sinc$^2(\Delta kL/2)$')
ax.set_xlabel(r'$\Delta k L$'); ax.set_ylabel(r'$(G-1)/(G-1)_{\max}$'); ax.legend(frameon=False,fontsize=8); ax.set_xlim(-30,30)
fig.tight_layout(); fig.savefig(out+'F3.pdf'); plt.close()
# ===== Фиг. F4: криви на пренастройка =====
fig,axs=plt.subplots(1,2,figsize=(9.5,3.8))
def curve(lp,typ,thgrid):
    res=[]
    for th in thgrid:
        f=lambda s: dk_bbo(th,lp,s,typ)
        ss=np.linspace(lp*1.0005,min(idler(lp,5.0),5.0) if False else 2*lp*1.0+0.0,1)  # placeholder
        grid=np.linspace(1/(1/lp-1/5.0),2*lp,1500); v=f(grid); idx=np.where(np.sign(v[:-1])!=np.sign(v[1:]))[0]
        for i in idx: s=brentq(f,grid[i],grid[i+1]); res.append((d(th),s)); res.append((d(th),idler(lp,s)))
    return np.array(res)
lp=0.8
for typ,col,lab,rng in [('I',C['s'],'тип I (e→o+o)',(19.6,23)),('IIs','#1B2A41','тип II (e→e+o)',(25,45)),('IIi',C['i'],'тип II (e→o+e)',(24,32))]:
    r=curve(lp,typ,np.radians(np.linspace(*rng,160)))
    if len(r): axs[0].plot(r[:,0],r[:,1]*1e3,'.',ms=1.6,color=col,label=lab)
axs[0].axhline(1600,color=C['g'],ls=':',lw=0.8); axs[0].set_ylim(1000,3200); axs[0].set_xlabel(r'$\theta$, °'); axs[0].set_ylabel(r'$\lambda_s,\ \lambda_i$, nm')
axs[0].set_title(r'(а) BBO, $\lambda_p=800$ nm',fontsize=9); axs[0].legend(frameon=False,fontsize=8,markerscale=6)
r=curve(0.4,'I',np.radians(np.linspace(26,42,200)))
axs[1].plot(r[:,0],r[:,1]*1e3,'.',ms=1.6,color=C['s']); axs[1].axhline(800,color=C['g'],ls=':',lw=0.8)
axs[1].set_ylim(450,2600); axs[1].set_xlabel(r'$\theta$, °'); axs[1].set_title(r'(б) BBO, тип I, $\lambda_p=400$ nm',fontsize=9)
fig.tight_layout(); fig.savefig(out+'F4.pdf'); plt.close()
# ===== Фиг. F5: отклонение на снопа (walk-off) =====
fig,axs=plt.subplots(1,2,figsize=(9.5,3.4),gridspec_kw=dict(width_ratios=[1.3,1]))
ax=axs[0]; ax.add_patch(Rectangle((0,-0.5),4,1.6,fc='#e7f0ff',ec='k'))
ax.add_patch(Polygon([[-.6,-.15],[4.6,-.15],[4.6,.15],[-.6,.15]],fc=C['s'],alpha=.35,ec='none')); ax.text(4.65,0,'o (сигнал)',va='center',color=C['s'],fontsize=9)
r=0.17; ax.add_patch(Polygon([[-.6,-.15],[0,-.15],[4,-.15+4*r],[4.6,-.15+4*r],[4.6,.15+4*r],[4,.15+4*r],[0,.15],[-.6,.15]],fc=C['p'],alpha=.35,ec='none'))
ax.text(4.65,.15+4*r,'e (напомпване)',va='center',color=C['p'],fontsize=9)
ax.annotate('',xy=(3.2,0),xytext=(1.0,0),arrowprops=dict(arrowstyle='-|>',color='k')); ax.text(3.25,-0.08,r'$\mathbf{k}$',va='top')
ax.annotate('',xy=(3.2,2.2*r),xytext=(1.0,0),arrowprops=dict(arrowstyle='-|>',color=C['p'])); ax.text(3.25,2.2*r,r'$\mathbf{S}$',color=C['p'])
ax.text(1.6,0.06,r'$\rho$',fontsize=11); ax.text(2,-0.42,'L',ha='center'); ax.set_xlim(-0.7,6); ax.set_ylim(-0.6,1.2); ax.axis('off')
ax.set_title('(а) ρ: ъгъл между S и k за необикновената вълна',fontsize=9)
ax=axs[1]; th=np.radians(np.linspace(0,90,300))
for lp,col in [(0.8,C['p']),(0.4,'#1B2A41')]:
    ax.plot(d(th),1e3*walkoff(bbo_o(lp),bbo_e(lp),th),color=col,lw=2,label='%d nm'%(lp*1e3))
ax.set_xlabel(r'$\theta$, °'); ax.set_ylabel(r'$\rho$, mrad'); ax.legend(frameon=False,fontsize=8); ax.set_title('(б) BBO, e-вълна',fontsize=9)
fig.tight_layout(); fig.savefig(out+'F5.pdf'); plt.close()
# ===== Фиг. F6: нарастване при QPM =====
fig,axs=plt.subplots(2,1,figsize=(6.5,4.6),gridspec_kw=dict(height_ratios=[1,4]),sharex=True)
Lc=1.0; dk=np.pi/Lc; z=np.linspace(0,8*Lc,4001); dz=z[1]-z[0]
dQ=np.sign(np.cos(np.pi*z/Lc*1)+1e-12)  # sign flips every Lc: Lambda=2Lc
dQ=np.where((np.floor(z/Lc)%2)==0,1,-1)
axs[0].step(z,dQ,where='post',color='k'); axs[0].set_yticks([-1,1]); axs[0].set_ylabel(r'$d/d_{\rm eff}$'); axs[0].set_ylim(-1.5,1.5)
for lab,dd,k,col in [('без синхронизъм',np.ones_like(z),dk,C['g']),('QPM, m = 1',dQ,dk,C['s']),(r'$\Delta k=0$',np.ones_like(z),0,C['p'])]:
    A=np.abs(np.cumsum(dd*np.exp(1j*k*z))*dz); axs[1].plot(z,A,color=col,lw=2,label=lab)
axs[1].plot(z,2/np.pi*z,'k:',lw=1,label=r'наклон $2/\pi$')
axs[1].set_xlabel(r'$z/L_c$'); axs[1].set_ylabel(r'$|A|$, отн. ед.'); axs[1].legend(frameon=False,fontsize=8); axs[1].set_ylim(0,6)
fig.tight_layout(); fig.savefig(out+'F6.pdf'); plt.close()
# ===== Фиг. F7: период на QPM =====
fig,ax=plt.subplots(figsize=(6,3.6)); lp=1.064
ls=np.linspace(1.52,2.128,200); li=idler(lp,ls)
for name,f,col in [('PPLN (MgO), 100 °C',lambda l: ln_e(l,100.),C['p']),('PPKTP, 20 °C',ktp_z,C['s'])]:
    Lam=2*np.pi/(2*np.pi*(f(lp)/lp-f(ls)/ls-f(li)/li)); ax.plot(ls*1e3,Lam,color=col,lw=2,label=name)
ax2=ax.secondary_xaxis('top',functions=(lambda s: 1/(1/1064-1/s), lambda i: 1/(1/1064-1/i))); ax2.set_xlabel(r'$\lambda_i$, nm'); ax2.set_xticks([4000,3500,3000,2500,2200])
ax.set_xlabel(r'$\lambda_s$, nm'); ax.set_ylabel(r'$\Lambda$, µm'); ax.legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig(out+'F7.pdf'); plt.close()
print('ok')
