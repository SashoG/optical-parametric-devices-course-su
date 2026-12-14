"""Лекция 8, приложение: праг на ns ОПО с KTP (x-срез, 1064 -> 1571 + 3298 nm).
Използва nsopo.py и mat07.py. Пускане: python primer_nsopo.py
"""
import mat07 as m
from nsopo import NsOPO
nx, ny, nz = m.CRYSTALS['KTP']['n']
lp, ls = 1.064, 1.5707; li = m.idler(lp, ls)
n = (float(ny(lp)), float(ny(ls)), float(nz(li)))   # pump y, signal y, idler z
print(NsOPO(1.064e-6, 1.5707e-6, n, 2.6e-12, 0.02, 0.04, 0.8,
            1.5e-3, 10e-9).threshold())      # -> 0.0183 J
