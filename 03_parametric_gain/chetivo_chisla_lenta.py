"""Лекция 3, Параметрично усилване. КЪМ ЧЕТИВОТО.
Числата в разд. „Ширина на лентата на усилване“.

Точна ширина (FWHM) на лентата на усилване на BBO тип I при 800 nm срещу приближените
формули за високо и ниско усилване и за израждане. Използва opa.py.

Пускане (от папката на лекцията): python chetivo_chisla_lenta.py
"""
import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from opa import *
GW=1e13
def lobe_fwhm(nu,Gs,nu0):
    i0=np.argmin(abs(nu-nu0)); half=Gs[i0:].max() if False else None
    # ширина на областта около nu0, където G >= Gmax_lobe/2
    j=i0
    # локален максимум около nu0
    win=(abs(nu-nu0)<0.1*nu0)
    gmax=Gs[win].max(); ii=np.where(win)[0][np.argmax(Gs[win])]
    l=ii
    while l>0 and Gs[l]>=gmax/2: l-=1
    r=ii
    while r<len(Gs)-1 and Gs[r]>=gmax/2: r+=1
    return nu[r]-nu[l], gmax, nu[l], nu[r]
lp,L,I=0.8,4e-3,50
nup=c/(lp*1e-6)
for ls in [1.1,1.2,1.3,1.6]:
    th=bbo_typeI_theta(lp,ls); li=idler(lp,ls); d=bbo_deff_I(th)
    G_=Gamma(lp,ls,n_bbo_eth(lp,th),n_bbo_o(ls),n_bbo_o(li),d,I*GW)
    ngs,ngi=group_index(n_bbo_o,ls),group_index(n_bbo_o,li); dsi=(ngs-ngi)/c
    nu=np.linspace(nup/2*1.0000001,nup*0.95,200001); lam=c/nu*1e6
    dk=bbo_typeI_dk(lp,lam,th)
    Gs=gain(G_,dk,L); low=np.sinc(dk*L/2/np.pi)**2
    w,gm,a,b=lobe_fwhm(nu,Gs,c/(ls*1e-6)); wl,_,_,_=lobe_fwhm(nu,low,c/(ls*1e-6))
    hg=2*np.sqrt(np.log(2))/np.pi*np.sqrt(G_/L)/abs(dsi) if ls!=1.6 else np.nan
    lg=0.886/(L*abs(dsi)) if ls!=1.6 else np.nan
    b2=beta2(n_bbo_o,1.6); deg=2*np.log(2)**0.25/np.pi*(G_/L)**0.25/np.sqrt(2*abs(b2))
    print("ls=%.1f th=%.2f GL=%.2f dsi=%.1f fs/mm | exact HG FWHM=%.2f THz [%.3f-%.3f um]  formula=%.2f | low exact=%.2f formula=%.2f | deg-formula=%.2f"%(ls,np.degrees(th),G_*L,dsi*1e12,w*1e-12,c/b*1e6,c/a*1e6,hg*1e-12,wl*1e-12,lg*1e-12,deg*1e-12))
print("beta2(1.6um) fs2/mm",beta2(n_bbo_o,1.6)*1e27)
