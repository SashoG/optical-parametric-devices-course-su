"""Лекция 5, Вътрешнорезонаторни ОПО. МОДУЛ (библиотека, не се пуска самостоятелно).
Прост модел на непрекъснат вътрешнорезонаторен SRO (лекция 5).

Едномодов модел с плоски вълни и малко изчерпване. Нормирани величини:
  sigma = g0/L_p     скорост на напомпване в единици на прага на лазера
  x     = P_th/P_sat праг на ОПО (вътре в резонатора) в единици на мощността на насищане
  P     = P_c/P_th   вътрешнорезонаторна мощност на напомпването в единици на прага на ОПО
  S     = L_NL/L_p   нелинейни загуби (преобразуване) в единици на пасивните загуби
  n     = g/L_p      наситено усилване за обиколка в единици на пасивните загуби
  eps   = загуби от удвояване на напомпването при P_c = P_th (0 = без кристал за удвояване)
Скоростни уравнения:
  tau_ph dP/dt = P (n − 1 − S − eps·P)
  tau_s dS/dt = S (P − 1)
  tau_u dn/dt = sigma − n (1 + x·P)
Функции: steady (стационарно решение), roots (собствени стойности на линеаризацията),
simulate (числено интегриране), laser_out/laser_opt (лазер с изходно огледало), icsro.
"""
import numpy as np
from scipy.integrate import solve_ivp

def steady(sigma, x, eps=0.0):
    """Steady state (P, n, S). Region I: no lasing, II: laser only, III: laser + OPO."""
    if sigma <= 1:
        return 0.0, sigma, 0.0
    # region II (S=0): n = 1 + eps*P and sigma = n (1 + x P)
    # -> eps*x P^2 + (x + eps) P + 1 - sigma = 0
    if eps == 0:
        P2 = (sigma - 1) / x
    else:
        a, b, c = eps * x, x + eps, 1 - sigma
        P2 = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    if P2 <= 1:
        return P2, 1 + eps * P2, 0.0
    n = sigma / (1 + x)
    return 1.0, n, n - 1 - eps

def roots(sigma, x, tu, tp, ts, eps=0.0):
    """Eigenvalues of the linearised system around the region-III steady state."""
    P0, n0, S0 = steady(sigma, x, eps)
    J = np.array([[-eps * P0 / tp, P0 / tp, -P0 / tp],
                  [-n0 * x / tu, -(1 + x * P0) / tu, 0.0],
                  [S0 / ts, 0.0, 0.0]])
    return np.linalg.eigvals(J)

def roots_laser(sigma, tu, tp):
    """Laser alone (OPO blocked). Variables p = P_c/P_sat, n. tau_ph dp/dt = p(n-1), tau_u dn/dt = sigma - n(1+p)."""
    p0 = sigma - 1
    J = np.array([[0.0, p0 / tp], [-1 / tu, -sigma / tu]])
    return np.linalg.eigvals(J)

def simulate(sigma, x, tu, tp, ts, eps=0.0, tmax=None, y0=None, npts=4000):
    """Time evolution after switching the diode on at t = 0 (tiny seeds).
    Integrated in u = ln P, v = ln S (robust for the large laser spike)."""
    def f(t, y):
        u, n, v = y
        P, S = np.exp(u), np.exp(v)
        return [(n - 1 - S - eps * P) / tp, (sigma - n * (1 + x * P)) / tu, (P - 1) / ts]
    if y0 is None:
        y0 = [1e-6, 0.0, 1e-6]
    if tmax is None:
        tmax = 6 * tu
    t = np.linspace(0, tmax, npts)
    z0 = [np.log(y0[0]), y0[1], np.log(y0[2])]
    sol = solve_ivp(f, (0, tmax), z0, t_eval=t, method='LSODA', rtol=1e-8, atol=1e-10)
    return sol.t, np.array([np.exp(sol.y[0]), sol.y[1], np.exp(sol.y[2])])

# ---- physical (steady-state) helpers, powers in W -----------------------
# Laser: HR mirrors, passive round-trip loss Lp, threshold Pd_thL (diode power),
# saturation power Psat. Then g0 = Lp*Pd/Pd_thL and eta_s = Lp*Psat/Pd_thL.

def laser_out(Pd, Pd_thL, Psat, Lp, T):
    """Output of the same laser with an extra output coupler T."""
    g0 = Lp * Pd / Pd_thL
    return T * Psat * max(g0 / (Lp + T) - 1.0, 0.0)

def laser_opt(Pd, Pd_thL, Psat, Lp):
    """Optimum output coupler and the maximum extractable power (Rigrod, low gain)."""
    g0 = Lp * Pd / Pd_thL
    return np.sqrt(g0 * Lp) - Lp, Psat * (np.sqrt(g0) - np.sqrt(Lp)) ** 2

def icsro(Pd, Pd_thL, Psat, Pth, Lp, lp, li):
    """Diode power -> (P_c, P_DC, P_idler, P_signal generated) for the ICSRO."""
    sigma, x = Pd / Pd_thL, Pth / Psat
    P, n, S = steady(sigma, x)
    Pc = P * Pth if P < 1 else Pth
    PDC = S * Lp * Pth            # L_NL * P_c with P_c = P_th
    return Pc, PDC, PDC * lp / li, PDC * (1 - lp / li)
