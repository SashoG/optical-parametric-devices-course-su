"""Лекция 2, Фазов синхронизъм. КЪМ ЧЕТИВОТО И ЗАДАЧИТЕ.
Числата в четивото и в отговорите на задачи 1–5.

Контролни стойности от текста (SHG в BBO), З1: ъгъл на синхронизъм на BBO тип I,
З2: отклонение на снопа, З3: ъглова приемлива ширина, З4: период на QPM при 532 nm,
З5: криви на пренастройка; накрая проверка на формула (3.4) срещу числено решение.
Използва mat.py.

Пускане (от папката на лекцията): python chetivo_i_zadachi_chisla.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from mat import *
d=np.degrees
# ===== Четиво: контролни стойности (SHG в BBO) =====
print("--- Контролни стойности")
print("BBO SHG 1064, type I: %.2f deg"%d(brentq(lambda t: ne_theta(bbo_o(.532),bbo_e(.532),t)-bbo_o(1.064),0.1,1.5)))
print("BBO SHG 800, type I: %.2f deg"%d(brentq(lambda t: ne_theta(bbo_o(.4),bbo_e(.4),t)-bbo_o(.8),0.1,1.5)))
for lam in [1.064,0.88]:
    dk=2*np.pi*(ktp_z(lam/2)/(lam/2)-2*ktp_z(lam)/lam); print("PPKTP SHG %.3f um: Lambda = %.2f um"%(lam,2*np.pi/dk))
# ===== Задача 1: ъгъл на синхронизъм, BBO тип I, 800 -> 1300 nm =====
print("--- Задача 1")
lp,ls=0.8,1.3; li=idler(lp,ls); th=theta_pm(lp,ls,'I')[0]
print("li = %.1f nm, theta_m = %.2f deg"%(li*1e3,d(th)))
print("no(p)=%.4f ne(p)=%.4f np(th)=%.4f ns=%.4f ni=%.4f"%(bbo_o(lp),bbo_e(lp),ne_theta(bbo_o(lp),bbo_e(lp),th),bbo_o(ls),bbo_o(li)))
thE=theta_pm(lp,ls,'I',o=bboE_o,e=bboE_e)[0]; print("Eimerl: %.2f deg (diff %.2f deg = %.1f mrad)"%(d(thE),d(thE-th),(thE-th)*1e3))
# ===== Задача 2: отклонение на снопа (walk-off) =====
print("--- Задача 2")
rho=walkoff(bbo_o(lp),bbo_e(lp),th); print("rho = %.1f mrad = %.2f deg"%(rho*1e3,d(rho)))
for w in [1.0,0.2]: print("w0=%.1f mm: La = %.1f mm"%(w,np.sqrt(np.pi)*w/np.tan(rho)))
# ===== Задача 3: ъглова приемлива ширина =====
print("--- Задача 3")
L=2000.; npth=ne_theta(bbo_o(lp),bbo_e(lp),th)
dth=0.886*lp/(L*npth*np.tan(rho)); print("BBO: dtheta = %.2f mrad (%.3f deg), outside ~ %.1f mrad"%(dth*1e3,d(dth),dth*npth*1e3))
f=lambda t: np.sinc(dk_bbo(t,lp,ls,'I')*L/2/np.pi)**2-0.5
print("   (numerical: %.2f mrad)"%((brentq(f,th,th+.01)-brentq(f,th-.01,th))*1e3))
lp3=1.064; ls3=brentq(lambda s: ktp_y(lp3)/lp3-ktp_y(s)/s-ktp_z(idler(lp3,s))/idler(lp3,s),1.5,1.7); li3=idler(lp3,ls3)
def dk3(dth):
    t=np.pi/2-dth; ni=1/np.sqrt(np.cos(t)**2/ktp_x(li3)**2+np.sin(t)**2/ktp_z(li3)**2)
    return 2*np.pi*(ktp_y(lp3)/lp3-ktp_y(ls3)/ls3-ni/li3)
t=brentq(lambda t: np.sinc(dk3(t)*L/2/np.pi)**2-0.5,1e-6,0.5)
print("KTP x-cut: ls = %.1f nm, li = %.1f nm, FWHM = %.0f mrad (%.1f deg), ratio %.0f"%(ls3*1e3,li3*1e3,2*t*1e3,d(2*t),2*t/dth))
# ===== Задача 4: период на QPM, напомпване 532 nm =====
print("--- Задача 4")
lp,ls=0.532,0.8; li=idler(lp,ls)
dk=2*np.pi*(ktp_z(lp)/lp-ktp_z(ls)/ls-ktp_z(li)/li); print("li = %.1f nm, Lambda = %.2f um; nz = %.4f %.4f %.4f"%(li*1e3,2*np.pi/dk,ktp_z(lp),ktp_z(ls),ktp_z(li)))
D33_KTP=14.6; D22,D31=2.2,-0.04   # pm/V: KTP Shoji 1997 (SHG 1.064 um); BBO d31 small, opposite sign to d22 (Bache 2013)
dQ=2/np.pi*D33_KTP; th4=theta_pm(lp,ls,"I")[0]; de=D22*np.cos(th4)+D31*np.sin(th4)   # eq. (5.1), |sin 3phi| = 1
nb=(ne_theta(bbo_o(lp),bbo_e(lp),th4),bbo_o(ls),bbo_o(li)); nk=(ktp_z(lp),ktp_z(ls),ktp_z(li))
Fk=dQ**2/np.prod(nk); Fb=de**2/np.prod(nb)
print("dQ = %.2f pm/V; BBO theta = %.2f deg, deff = %.3f pm/V (d22 cos only: %.3f)"%(dQ,d(th4),de,D22*np.cos(th4)))
print("BBO type I deff at 20 deg: %.3f pm/V"%(D22*np.cos(np.radians(20))+D31*np.sin(np.radians(20))))
print("FOM: PPKTP %.2f, BBO %.2f pm^2/V^2, ratio %.1f, Gamma x%.2f"%(Fk,Fb,Fk/Fb,np.sqrt(Fk/Fb)))
ws,wi=2*np.pi*c/(ls*1e-6),2*np.pi*c/(li*1e-6); Ip=1e13
for nm,dd,n3 in [('PPKTP',dQ,nk),('BBO',de,nb)]:
    print("  Gamma(1 GW/cm2) %s = %.2f 1/mm"%(nm,np.sqrt(2*ws*wi*(dd*1e-12)**2*Ip/(np.prod(n3)*eps0*c**3))*1e-3))
# ===== Задача 5: криви на пренастройка =====
print("--- Задача 5")
for typ,nm in [('I','type I'),('IIs','type II e->e+o'),('IIi','type II e->o+e')]:
    print(nm, ["ls=%.1f: %.2f deg"%(s,d(theta_pm(0.8,s,typ)[0])) for s in [1.2,1.3,1.6]])
# ===== Четиво: проверка на формула (3.4) с числено решение =====
print("--- Проверка на ур. (3.4) с числено решение")
ks_,ki_,Ap,Dk,Lz=1/1.6,0.6/1.6,1.0,0.7,2.0
def rhs(z,y):
    As,Ai=y[0]+1j*y[1],y[2]+1j*y[3]
    a=1j*ks_*Ap*np.conj(Ai)*np.exp(1j*Dk*z); b=1j*ki_*Ap*np.conj(As)*np.exp(1j*Dk*z); return [a.real,a.imag,b.real,b.imag]
s=solve_ivp(rhs,[0,Lz],[1e-3,0,0,0],rtol=1e-10,atol=1e-14); G1=abs(s.y[0,-1]+1j*s.y[1,-1])**2/1e-6
Gm=np.sqrt(ks_*ki_)*Ap; g=np.sqrt(complex(Gm**2-(Dk/2)**2)); print("G ODE = %.6f, formula = %.6f"%(G1,1+Gm**2*abs(np.sinh(g*Lz)/g)**2))
