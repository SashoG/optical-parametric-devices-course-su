"""Лекция 5, Вътрешнорезонаторни ОПО. КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F5 в четивото на лекция 5.

Схеми, затягане на напомпването, преобразувана мощност, преходни процеси, спектър на трептенията.
Записва ги в fig/. Използва icopo.py.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
import numpy as np, matplotlib
matplotlib.use('Agg')
import figcomma; figcomma.use()
import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon, Arc
from scipy.integrate import solve_ivp
from icopo import *

NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})

# --- parameters of the example (Stothard et al. 1998 / Turnbull 1999 ch.5) --
Pd_thL, Pc1, Pth, Lp = 0.060, 18.0, 3.3, 0.02
Psat = Pc1 / (1 / Pd_thL - 1)
lp, ls = 1.064, 1.55
li = 1 / (1 / lp - 1 / ls)
x = Pth / Psat
tu, tp, ts = 98e-6, 2 * 0.20 / 3e8 / Lp, 2 * 0.15 / 3e8 / 0.006

# ===== Фиг. F1: схеми =====
def mirror(ax, x0, y0, h=0.9, curved=0, c=NAVY, ang=0):
    if ang:
        d = 0.45 * h
        ax.plot([x0 - d, x0 + d], [y0 - ang * d, y0 + ang * d], color=c, lw=3, solid_capstyle='round')
    elif curved:
        ax.add_patch(Arc((x0 - curved * 0.9, y0), 1.4, h * 1.3, theta1=-40, theta2=40, color=c, lw=3))
    else:
        ax.plot([x0, x0], [y0 - h / 2, y0 + h / 2], color=c, lw=3, solid_capstyle='round')

def box(ax, x0, y0, w, h, fc, txt, tc='white'):
    ax.add_patch(Rectangle((x0, y0 - h / 2), w, h, fc=fc, ec=NAVY, lw=1))
    ax.text(x0 + w / 2, y0, txt, ha='center', va='center', color=tc, fontsize=8.5)

fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6))
for ax in axs:
    ax.set_xlim(-0.6, 10.6); ax.set_ylim(-1.9, 1.3); ax.axis('off')
# (a) common cavity: diode -> gain -> crystal, all waves share M1/M2
ax = axs[0]
ax.text(-0.6, 1.15, '(а) общ резонатор', color=NAVY, fontsize=10, fontweight='bold')
box(ax, -0.5, 0, 0.8, 0.5, GREY, 'диод')
ax.annotate('', xy=(0.75, 0), xytext=(0.35, 0), arrowprops=dict(arrowstyle='->', color=GREY, lw=1.5))
mirror(ax, 0.9, 0); box(ax, 1.05, 0, 1.25, 0.7, '#3B5B7A', 'Nd:YVO$_4$')
box(ax, 4.0, 0, 2.6, 0.55, '#C9D3E0', 'PPLN', tc=NAVY)
mirror(ax, 8.6, 0)
ax.plot([0.9, 8.6], [0.12, 0.12], color=PUMP, lw=2); ax.plot([4.0, 8.6], [-0.06, -0.06], color=SIG, lw=2)
ax.annotate('', xy=(10.2, -0.2), xytext=(8.6, -0.2), arrowprops=dict(arrowstyle='->', color=IDL, lw=2))
ax.text(9.4, -0.45, '$\\lambda_i$', color=IDL, ha='center')
ax.text(2.8, 0.35, '$P_c$ (1064 nm)', color=PUMP, fontsize=9)
ax.text(6.9, -0.35, 'сигнал', color=SIG, fontsize=9)
ax.text(0.9, -0.7, 'M1', color=NAVY, ha='center', fontsize=8); ax.text(8.6, -0.7, 'M2', color=NAVY, ha='center', fontsize=8)
# (b) coupled cavities with dichroic beam splitter
ax = axs[1]
ax.text(-0.6, 1.15, '(б) свързани резонатори (дихроично огледало DM)', color=NAVY, fontsize=10, fontweight='bold')
y = 0.2
box(ax, -0.5, y, 0.8, 0.5, GREY, 'диод')
ax.annotate('', xy=(0.75, y), xytext=(0.35, y), arrowprops=dict(arrowstyle='->', color=GREY, lw=1.5))
mirror(ax, 0.9, y); box(ax, 1.05, y, 1.25, 0.7, '#3B5B7A', 'Nd:YVO$_4$')
ax.add_patch(matplotlib.patches.Ellipse((3.0, y), 0.18, 0.8, fc='#E8EEF6', ec=NAVY))
ax.text(3.0, y + 0.55, 'L', color=NAVY, ha='center', fontsize=8)
mirror(ax, 4.3, y, ang=1, c=NAVY); ax.text(4.3, y + 0.65, 'DM', ha='center', color=NAVY, fontsize=8)
box(ax, 5.2, y, 2.6, 0.55, '#C9D3E0', 'PPLN', tc=NAVY)
mirror(ax, 8.6, y)
ax.plot([0.9, 8.6], [y + 0.1, y + 0.1], color=PUMP, lw=2)
ax.plot([4.3, 8.6], [y - 0.08, y - 0.08], color=SIG, lw=2)
ax.plot([4.3, 2.9], [y - 0.08, y - 1.42], color=SIG, lw=2)
mirror(ax, 2.9, y - 1.42, h=0.7, ang=-1, c=NAVY)
ax.text(2.3, y - 1.75, 'M3', color=NAVY, fontsize=8)
ax.annotate('', xy=(10.2, y - 0.25), xytext=(8.6, y - 0.25), arrowprops=dict(arrowstyle='->', color=IDL, lw=2))
ax.text(9.4, y - 0.5, '$\\lambda_i$', color=IDL, ha='center')
ax.text(5.0, -1.2, 'DM: HT @ 1064 nm, HR @ сигнала', color=NAVY, fontsize=8.5)
fig.savefig('fig/F1_schemes.pdf'); plt.close(fig)

# ===== Фиг. F2: затягане на напомпването =====
Pd = np.linspace(0, 1.0, 400)
off = Psat * np.clip(Pd / Pd_thL - 1, 0, None)
on = np.array([icsro(p, Pd_thL, Psat, Pth, Lp, lp, li)[0] if p > Pd_thL else 0 for p in Pd])
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(Pd * 1e3, off, color=GREY, ls='--', label='ОПО изключен (лазер)')
ax.plot(Pd * 1e3, on, color=PUMP, lw=2.2, label='ОПО включен')
Pdth = (1 + x) * Pd_thL
ax.axhline(Pth, color=SIG, lw=0.8, ls=':'); ax.text(20, Pth + 0.4, '$P_{\\mathrm{th}}$ на ОПО', color=SIG)
ax.axvline(Pdth * 1e3, color=NAVY, lw=0.6, ls=':')
ax.text(Pdth * 1e3 + 10, 12, f'праг на ICSRO\n{Pdth*1e3:.0f} mW', color=NAVY, fontsize=9)
ax.plot([1000], [18], 'o', mfc='white', mec=GREY); ax.text(860, 18.6, 'експ. 18 W', color=GREY, fontsize=8)
ax.set_xlabel('мощност на диода $P_d$ (mW)'); ax.set_ylabel('вътрешнорезонаторна мощност $P_c$ (W)')
ax.set_xlim(0, 1000); ax.set_ylim(0, 20); ax.legend(frameon=False, loc='upper left')
fig.savefig('fig/F2_clamping.pdf'); plt.close(fig)

# ===== Фиг. F3: оптимален праг на ОПО =====
Pd = np.linspace(0.001, 1.0, 400)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for k, P_th in enumerate([1.0, 3.3, 8.0]):
    Pi = np.array([icsro(p, Pd_thL, Psat, P_th, Lp, lp, li)[2] for p in Pd])
    ax.plot(Pd * 1e3, Pi * 1e3, color=[IDL, PUMP, SIG][k], lw=2 if k == 1 else 1.4,
            label=f'$P_{{\\mathrm{{th}}}}$ = {figcomma.num(P_th)} W')
env = np.array([laser_opt(p, Pd_thL, Psat, Lp)[1] if p > Pd_thL else 0 for p in Pd]) * lp / li
ax.plot(Pd * 1e3, env * 1e3, color=NAVY, ls='--', lw=1.2, label='$(\\lambda_p/\\lambda_i)\\,P_{\\mathrm{out}}^{\\mathrm{opt}}$')
ax.plot([1000], [70], 'o', mfc='white', mec=PUMP); ax.text(830, 73, 'експ. 70 mW', color=PUMP, fontsize=8)
ax.set_xlabel('мощност на диода $P_d$ (mW)'); ax.set_ylabel('допълнителна вълна $P_i$ (mW)')
ax.set_xlim(0, 1000); ax.set_ylim(0, 90); ax.legend(frameon=False, loc='upper left', fontsize=9)
fig.savefig('fig/F3_optimum.pdf'); plt.close(fig)

# ===== Фиг. F4: преходни процеси след 2 % смущение на усилването =====
sig = 12.0
def rhs(t, y, eps):
    P, n, S = y
    return [P * (n - 1 - S - eps * P) / tp, (sig - n * (1 + x * P)) / tu, S * (P - 1) / ts]
def rhs_L(t, y):
    p, n = y
    return [p * (n - 1) / tp, (sig - n * (1 + p)) / tu]
T = 60e-6; te = np.linspace(0, T, 6000)
sL = solve_ivp(rhs_L, (0, T), [sig - 1, 1.02], t_eval=te, method='DOP853', rtol=1e-9, atol=1e-12, max_step=2e-8)
fig, axs = plt.subplots(3, 1, figsize=(6.0, 5.2), sharex=True)
axs[0].plot(te * 1e6, sL.y[0] / (sig - 1), color=GREY); axs[0].set_title('(а) само лазер', fontsize=9.5, color=NAVY, loc='left')
for k, eps in enumerate([0.0, 0.05]):
    P0, n0, S0 = steady(sig, x, eps)
    s = solve_ivp(rhs, (0, T), [P0, n0 * 1.02, S0], args=(eps,), t_eval=te, method='DOP853', rtol=1e-9, atol=1e-12, max_step=2e-8)
    axs[k + 1].plot(te * 1e6, s.y[0] / P0, color=PUMP, lw=0.6)
    axs[k + 1].set_title(['(б) ICSRO', '(в) ICSRO + удвояване на напомпването ($\\epsilon$ = 0,05)'][k], fontsize=9.5, color=NAVY, loc='left')
for a in axs:
    a.set_ylabel('$P_c/P_c^{(0)}$'); a.set_ylim(0.9, 1.1)
axs[2].set_xlabel('време (µs)')
fig.tight_layout(); fig.savefig('fig/F4_transients.pdf', dpi=200); plt.close(fig)

# ===== Фиг. F5: време на затихване и честота срещу напомпването =====
sigs = np.linspace(1.5 * (1 + x), 20, 120)
def osc(r):
    c = [z for z in r if abs(z.imag) > 0]
    return (1 / abs(c[0].real), abs(c[0].imag) / 2 / np.pi) if c else (np.nan, np.nan)
L = np.array([osc(roots_laser(s, tu, tp)) for s in sigs])
O = np.array([osc(roots(s, x, tu, tp, ts)) for s in sigs])
E = np.array([osc(roots(s, x, tu, tp, ts, 0.05)) for s in sigs])
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
for arr, c, lab in [(L, GREY, 'лазер'), (O, PUMP, 'ICSRO'), (E, SIG, 'ICSRO + SHG')]:
    axs[0].semilogy(sigs, arr[:, 0] * 1e6, color=c, label=lab)
    axs[1].semilogy(sigs, arr[:, 1] / 1e6, color=c, label=lab)
axs[0].set_ylabel('време на затихване $1/\\gamma$ (µs)'); axs[1].set_ylabel('честота $\\omega/2\\pi$ (MHz)')
for a in axs: a.set_xlabel('$\\sigma = P_d/P_{d,\\mathrm{th}}^{L}$')
axs[0].legend(frameon=False, fontsize=8.5)
from matplotlib.ticker import FuncFormatter, LogLocator
for a in axs:
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, p: figcomma.num(v)))
    a.yaxis.set_minor_formatter(FuncFormatter(lambda v, p: ''))
axs[1].set_yticks([0.1, 0.2, 0.5, 1, 2, 3])
fig.tight_layout(); fig.savefig('fig/F5_ro.pdf'); plt.close(fig)
print('figs ok')
