"""Лекция 1, Въведение. КЪМ ЧЕТИВОТО: фигури.
Всички фигури в четивото на лекция 1.

Енергийни диаграми на χ(2)-процесите, фазово разминаване и дължина на кохерентност,
параметрично срещу лазерно усилване и др. Фигурите се записват в fig/.
Използва mat01.py и common/figcomma.py (десетична запетая по осите).

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import sys, os
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,'..', 'common'))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figcomma; figcomma.use()
from matplotlib.patches import FancyArrowPatch, Rectangle
from mat01 import n_ln_e, n_bbo_o
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=os.path.join(HERE,'fig')+'/'; os.makedirs(out,exist_ok=True)
C=dict(p='#2a6fdb',s='#d9480f',i='#7b2cbf',g='#555')
# ===== Фиг. F1: енергийни диаграми =====
fig,axs=plt.subplots(1,4,figsize=(11,3.4))
def arrow(ax,x,y0,y1,col,lab,side=1):
    ax.annotate('',xy=(x,y1),xytext=(x,y0),arrowprops=dict(arrowstyle='-|>',lw=2.2,color=col))
    ax.text(x+0.07*side,(y0+y1)/2,lab,color=col,ha='left' if side>0 else 'right',va='center',fontsize=12)
cases=[('ГВХ',[(0.25,0,.5,'s','ω'),(0.25,.5,1,'s','ω'),(0.7,1,0,'p','2ω')]),
       ('СЧГ',[(0.25,0,.6,'s','ω₁'),(0.25,.6,1,'i','ω₂'),(0.7,1,0,'p','ω₃=ω₁+ω₂')]),
       ('РЧГ / OPA',[(0.25,0,1,'p','ωp'),(0.7,1,.4,'s','ωs'),(0.7,.4,0,'i','ωi')]),
       ('OPG / SPDC',[(0.25,0,1,'p','ωp'),(0.7,1,.35,'s','ωs'),(0.7,.35,0,'i','ωi')])]
for ax,(t,arrs) in zip(axs,cases):
    ax.axhline(0,color='k',lw=1.5); ax.axhline(1,color=C['g'],lw=1,ls='--')
    for x,y0,y1,k,l in arrs: arrow(ax,x,y0,y1,C[k],l)
    ax.set_xlim(0,1.3); ax.set_ylim(-.1,1.12); ax.axis('off'); ax.set_title(t)
    ax.text(1.28,1.02,'вирт.',ha='right',fontsize=8,color=C['g']); ax.text(1.28,.03,'осн.',ha='right',fontsize=8)
axs[2].text(0.05,-0.08,'сигналът е на входа',fontsize=8,color=C['g'])
axs[3].text(0.05,-0.08,'няма входен сигнал',fontsize=8,color=C['g'])
fig.tight_layout(); fig.savefig(out+'F1.png',dpi=200); plt.close()
# ===== Фиг. F2: схеми на устройствата =====
fig,axs=plt.subplots(2,2,figsize=(10,4.6))
def crystal(ax): ax.add_patch(Rectangle((0.4,0.35),0.25,0.3,fc='#cfe2ff',ec='k')); ax.text(.525,.5,'χ⁽²⁾',ha='center',va='center')
def beam(ax,x0,x1,y,col,lab=None,ls='-'):
    ax.annotate('',xy=(x1,y),xytext=(x0,y),arrowprops=dict(arrowstyle='-|>',lw=2,color=col,ls=ls))
    if lab: ax.text(x0,y+.05,lab,color=col,fontsize=9)
def mirror(ax,x): ax.plot([x,x],[.2,.8],color='k',lw=4)
titles=['OPG: само напомпване','OPA: напомпване + слаб сигнал','SRO: резонира една вълна (сигнал)','DRO: резонират сигнал и допълнителна вълна']
for k,ax in enumerate(axs.flat):
    ax.set_xlim(0,1.05); ax.set_ylim(0,1); ax.axis('off'); ax.set_title(titles[k],fontsize=10)
    crystal(ax)
    if k<2:
        beam(ax,0.02,0.4,.55,C['p'],'ωp')
        if k==1: beam(ax,0.02,0.4,.42,C['s'],'ωs (вход)')
        beam(ax,0.65,1.0,.6,C['p']); beam(ax,0.65,1.0,.5,C['s'],None); beam(ax,0.65,1.0,.4,C['i'])
        ax.text(1.0,.62,'ωp',color=C['p'],fontsize=9,ha='right',va='bottom'); ax.text(1.0,.36,'ωs, ωi',fontsize=9,ha='right',va='top')
    else:
        mirror(ax,.25); mirror(ax,.8)
        beam(ax,0.0,0.4,.5,C['p'],'ωp')
        ax.plot([.25,.8],[.3,.3],color=C['s'],lw=1.5); ax.text(.27,.22,'сигнал (резонира)',color=C['s'],fontsize=8)
        if k==3: ax.plot([.25,.8],[.72,.72],color=C['i'],lw=1.5); ax.text(.27,.75,'допълнителна (резонира)',color=C['i'],fontsize=8)
        beam(ax,0.84,1.03,.5,C['i'] if k==2 else C['g'],'ωi' if k==2 else 'изход')
fig.tight_layout(); fig.savefig(out+'F2.png',dpi=200); plt.close()
# ===== Фиг. F3: дължина на кохерентност при SHG =====
lam=np.linspace(0.8,2.0,300)
Lln=lam/(4*(n_ln_e(lam/2)-n_ln_e(lam))); Lbbo=lam/(4*(n_bbo_o(lam/2)-n_bbo_o(lam)))
fig,ax=plt.subplots(figsize=(6.4,3.8))
ax.plot(lam*1e3,Lln,color=C['p'],lw=2,label='MgO:LiNbO₃, e+e→e (25 °C)')
ax.plot(lam*1e3,Lbbo,color=C['s'],lw=2,label='BBO, o+o→o (по оптичната ос)')
ax.set_xlabel('дължина на вълната на основното лъчение, nm'); ax.set_ylabel('Lc = π/|Δk|, µm'); ax.set_ylim(0,30)
ax.legend(frameon=False,fontsize=9); ax.grid(alpha=.3,which='both')
fig.tight_layout(); fig.savefig(out+'F3.png',dpi=200); plt.close()
# ===== Фиг. F4: допълнителна вълна срещу сигнал =====
fig,ax=plt.subplots(figsize=(6.4,3.8))
for lp,col in [(0.532,'#2b8a3e'),(0.800,C['s']),(1.064,C['i'])]:
    ls=np.linspace(lp*1.02,2*lp,400); li=1/(1/lp-1/ls)
    ax.plot(ls*1e3,li*1e3,lw=2,color=col,label=f'λp = {lp*1e3:.0f} nm'); ax.plot(2*lp*1e3,2*lp*1e3,'o',color=col)
ax.set_xlabel('λs, nm'); ax.set_ylabel('λi, nm'); ax.set_ylim(0,6000); ax.set_xlim(500,2200)
ax.legend(frameon=False); ax.grid(alpha=.3); ax.text(1250,5500,'точки: изродено взаимодействие λs = λi = 2λp',fontsize=8)
fig.tight_layout(); fig.savefig(out+'F4.png',dpi=200); plt.close()
# ===== Фиг. F5: обхвати на прозрачност (приблизително) =====
cr=[('LBO',0.16,2.6),('BBO',0.19,3.3),('BIBO',0.286,2.6),('KTP',0.35,4.4),('MgO:LiNbO₃',0.4,5.0),('OP-GaP',0.57,12),('ZnGeP₂',0.74,12)]
fig,ax=plt.subplots(figsize=(6.6,3.6))
for k,(n,a,b) in enumerate(cr):
    ax.barh(k,b-a,left=a,color='#8A94A6' if b<6 else '#1B2A41',height=.55)
ax.set_yticks(range(len(cr))); ax.set_yticklabels([c[0] for c in cr]); ax.set_xscale('log')
ax.set_xticks([0.2,0.5,1,2,5,10]); ax.set_xticklabels(['0,2','0,5','1','2','5','10'])
ax.set_xlabel('приблизителен обхват на прозрачност, µm'); ax.grid(alpha=.3,axis='x')
fig.tight_layout(); fig.savefig(out+'F5.png',dpi=200); plt.close()
print('done')
