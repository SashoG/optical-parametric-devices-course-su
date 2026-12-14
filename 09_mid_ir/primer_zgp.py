"""Лекция 9, приложение: ZGP тип I (o -> e + e), напомпване 2,09 um, допълнителна вълна 4,5 um.
Използва mir09.py и mat07.py. Пускане: python primer_zgp.py
"""
import numpy as np, mir09 as m
th = m.zgp_theta_I(2.09, 4.5)        # 0.9690 rad = 55.52 deg
print(th, np.degrees(th))
print(m.zgp_deff_I(th))              # 72*sin(2*th) = 67.2 pm/V
