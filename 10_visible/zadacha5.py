"""Лекция 10, задача 5 (Python): покритие с хармоници на OPA с напомпване 800 nm.
Пускане: python zadacha5.py
"""
import numpy as np
lp = 0.8; s = np.array([1.2, 1.6]); i = 1/(1/lp - 1/s)
bands = {'SH s': s/2, 'SH i': i/2, 'SFG s+p': 1/(1/s+1/lp),
         'SFG i+p': 1/(1/i+1/lp), 'FH s': s/4, 'FH i': i/4}
for k, v in sorted(bands.items(), key=lambda kv: min(kv[1])):
    print(f'{k:8s} {min(v):.3f}-{max(v):.3f} um')
