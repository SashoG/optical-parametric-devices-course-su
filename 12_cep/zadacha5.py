"""Лекция 12, Стабилизация на фазата (CEP). ЗАДАЧА С PYTHON (решение).
Задача 5: извличане на CEP с FTSI от интерферограма f–2f.

Използва cep12.py.

Пускане (от папката на лекцията): python zadacha5.py
"""
import numpy as np, cep12 as C
rng = np.random.default_rng(5)
true = np.linspace(0, 4*np.pi, 60)
ph = [C.ftsi_phase(*C.f2f_spectrum(p, tau=250e-15, noise=0.02, rng=rng),
                   tau_guess=250e-15) for p in true]
ret = -(np.unwrap(ph) - np.unwrap(ph)[0])   # the beat term contains -phi_CE
err = np.angle(np.exp(1j*(ret - true)))
print(err.std())                            # about 0.008 rad
