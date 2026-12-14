"""Лекция 6, Синхронно напомпвани ОПО. ЗАДАЧА С PYTHON (решение).
Задача 5: разстройка на резонатора на SPOPO.

Използва spopo.py и mgoln.py. Пресмятането отнема няколко минути.

Пускане (от папката на лекцията): python zadacha5.py
"""
from spopo import *
nf = {j: (lambda l: n_ln(l, 100.0)) for j in 'psi'}
cr = Crystal(1.04, 1.55, nf, 12.9e-12, 1e-3)
Aeff, f, tau = np.pi*(20e-6)**2, 80e6, 200e-15
Ipk = 0.8814*0.3/(f*tau)/Aeff
for dL in np.arange(-9, 9.1, 1.0)*1e-6:      # mirror shift [m]
    r = spopo(cr, Ipk, tau, Aeff, R=0.92, dT=2*dL/c, nrt=500)
    print(dL*1e6, r['Eout']*f*1e3, centroid_um(cr, r['As'], 's'))
