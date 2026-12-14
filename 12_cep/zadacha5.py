"""Лекция 12, задача 5 (Python): извличане на CEP с FTSI от f-2f интерферограма.
Използва cep12.py и opa.py. Пускане: python zadacha5.py
"""
import numpy as np, cep12 as C
rng = np.random.default_rng(5)
true = np.linspace(0, 4*np.pi, 60)
ph = [C.ftsi_phase(*C.f2f_spectrum(p, tau=250e-15, noise=0.02, rng=rng),
                   tau_guess=250e-15) for p in true]
ret = -(np.unwrap(ph) - np.unwrap(ph)[0])   # the beat term contains -phi_CE
err = np.angle(np.exp(1j*(ret - true)))
print(err.std())                            # about 0.008 rad
