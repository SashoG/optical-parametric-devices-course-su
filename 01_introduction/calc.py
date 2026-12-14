import numpy as np
if __name__!='__main__': pass
c=299792458; eps0=8.8541878128e-12; e=1.602176634e-19; h=6.62607015e-34; a0=5.29177210903e-11
def n_ln_e(lam_um,T=24.5):
    # Gayer et al., Appl. Phys. B 91, 343 (2008), 5 mol% MgO:CLN, extraordinary
    a=[5.756,0.0983,0.2020,189.32,12.52,1.32e-2]; b=[2.860e-6,4.700e-8,6.113e-8,1.516e-4]
    f=(T-24.5)*(T+570.82); L=lam_um**2
    return np.sqrt(a[0]+b[0]*f+(a[1]+b[1]*f)/(L-(a[2]+b[2]*f)**2)+(a[3]+b[3]*f)/(L-a[4]**2)-a[5]*L)
def n_bbo_o(l): L=l**2; return np.sqrt(1+0.90291*L/(L-0.003926)+0.83155*L/(L-0.018786)+0.76536*L/(L-60.01))  # Tamosauskas 2018
def n_bbo_e(l): L=l**2; return np.sqrt(1+1.151075*L/(L-0.007142)+0.21803*L/(L-0.02259)+0.656*L/(L-263))
# Problem 1
lp,ls=1.064,1.550; li=1/(1/lp-1/ls); print("P1 li um",li)
for nm,l in [('p',lp),('s',ls),('i',li)]: print(nm,'E eV',1.239841984/l)
print("frac s",lp/ls,"frac i",lp/li)
# Problem 3: coherence length SHG 1064
for T in [24.5]:
    n1=n_ln_e(1.064,T); n2=n_ln_e(0.532,T); print("LN ne1064",n1,"ne532",n2,"Lc um",1.064/(4*(n2-n1)),"reversals in 1 cm",1e4/(1.064/(4*(n2-n1))))
n1=n_bbo_o(1.064); n2=n_bbo_o(0.532); print("BBO no1064",n1,"no532",n2,"Lc um",1.064/(4*(n2-n1)),"reversals in 1 cm",1e4/(1.064/(4*(n2-n1))))
# BBO type I PM angle for SHG 1064 (info)
no2=n_bbo_o(.532); ne2=n_bbo_e(.532); 
s2=(n1**-2-no2**-2)/(ne2**-2-no2**-2); print("BBO typeI theta deg",np.degrees(np.arcsin(np.sqrt(s2))))
# Problem 4: QPM period
for T in [24.5,100]:
    dk=2*np.pi*(n_ln_e(lp,T)/lp-n_ln_e(ls,T)/ls-n_ln_e(li,T)/li)  # 1/um
    print("T",T,"Lambda um",2*np.pi/dk, "n",n_ln_e(lp,T),n_ln_e(ls,T),n_ln_e(li,T))
# Problem 2: field at 1 GW/cm2 in BBO (o, 1064)
I=1e9*1e4; n=n_bbo_o(1.064); E=np.sqrt(2*I/(n*eps0*c)); Eat=e/(4*np.pi*eps0*a0**2)
print("E V/m",E,"Eat",Eat,"ratio",E/Eat)
# Lc vs wavelength for figure check
