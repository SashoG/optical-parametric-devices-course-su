"""Лекция 9, Средна ИЧ област. КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F5 в четивото на лекция 9.

Пуска се след chetivo_i_zadachi_chisla.py. Записва ги в fig/.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import os, sys, json, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import mir09 as m
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import figcomma; figcomma.use()          # decimal comma on all tick labels
NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
GREEN, GOLD = '#2B8A3E', '#B08900'
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})
os.makedirs(OUT, exist_ok=True)
def save(fig, name):
    if OUT == 'fig': fig.savefig(f'fig/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)

# ===== Фиг. F1: карта на средната ИЧ: молекулни ивици, прозорци, източници =====
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.set_xscale('log'); ax.set_xlim(2, 20); ax.set_ylim(-1.5, 10.3)
ticks = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
ax.set_xlabel('λ (µm)'); ax.set_yticks([])
ax.spines['left'].set_visible(False)
for a, b in [(3, 5), (8, 12)]:
    ax.axvspan(a, b, color='#E8F0FB', zorder=0)
ax.text(3.9, 9.95, 'атм. прозорец 3–5 µm', ha='center', fontsize=FS-2, color=PUMP)
ax.text(9.8, 9.95, 'атм. прозорец 8–12 µm', ha='center', fontsize=FS-2, color=PUMP)
bands = [(2.7, 'O–H'), (3.3, 'C–H'), (4.26, 'CO$_2$'), (4.6, 'CO'), (5.8, 'C=O'), (6.0, 'амид I'),
         (6.45, 'амид II'), (7.7, 'CH$_4$'), (9.6, 'O$_3$'), (15.0, 'CO$_2$')]
rowy = [7.4, 8.1, 7.4, 8.1, 7.4, 8.1, 8.8, 7.4, 7.4, 7.4]
for i, (l, lab) in enumerate(bands):
    y = rowy[i]
    ax.plot([l, l], [6.9, y-0.1], color=SIG, lw=1.2)
    ax.text(l, y, lab, ha='center', va='bottom', fontsize=FS-2.5, color=SIG)
ax.text(12.5, 6.75, 'молекулни ленти\n(ориентировъчно)', fontsize=FS-2.5, color=SIG, va='top')
src = [('MgO:PPLN, KTA (допълнителна вълна, 1 µm)', 2.5, 4.5, PUMP),
       ('LGS, BGSe, AGS (1 µm напомпване)', 3, 12, GOLD),
       ('CSP (1,064 µm NCPM или 2 µm напомпване)', 3, 6.5, GREEN),
       ('ZGP (2 µm напомпване)', 3, 10, IDL),
       ('OP-GaAs, OP-GaP (2 µm)', 3, 14, IDL),
       ('Cr:ZnSe / Fe:ZnSe лазери', 2.0, 5.0, GREY),
       ('QCL', 3.5, 20, GREY)]
for k, (lab, a, b, col) in enumerate(src):
    y = 5.6 - k*1.0
    ax.plot([a, b], [y, y], color=col, lw=6, solid_capstyle='butt', alpha=0.85)
    ax.text(a*1.02, y+0.28, lab, fontsize=FS-2.5, color=NAVY, va='bottom')
save(fig, 'F1')

# ===== Фиг. F2: Γ срещу λi и Manley–Rowe =====
I = 10e10
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
li = np.linspace(2.4, 4.5, 60)
G = [m.Gamma(1.064, x, m.ln_n(1.064), m.ln_n(m.signal(1.064, x)), m.ln_n(x), m.DEFF_PPLN, I)/100 for x in li]
ax[0].plot(li, G, color=PUMP, label='MgO:PPLN, 1,064 µm')
li = np.linspace(3, 11, 40); G = []
for x in li:
    ph, d, n = m.lgs_pm(1.064, x); G.append(m.Gamma(1.064, x, *n, d, I)/100)
ax[0].plot(li, G, color=GOLD, label='LGS, 1,064 µm')
li = np.linspace(4.18, 9, 50); G = []
for x in li:
    th = m.zgp_theta_I(2.09, x); ls = m.signal(2.09, x)
    G.append(m.Gamma(2.09, x, m.zgp_o(2.09), m.zgp_ne_theta(ls, th), m.zgp_ne_theta(x, th), m.zgp_deff_I(th), I)/100)
ax[0].plot(li, G, color=IDL, label='ZGP, 2,09 µm')
li = np.linspace(4.18, 14, 50)
G = [m.Gamma(2.09, x, m.gaas_n(2.09), m.gaas_n(m.signal(2.09, x)), m.gaas_n(x), m.DEFF_OPGAAS, I)/100 for x in li]
ax[0].plot(li, G, '--', color=IDL, label='OP-GaAs, 2,09 µm')
ax[0].set_xlabel('λ$_i$ (µm)'); ax[0].set_ylabel('Γ (cm$^{-1}$) при 10 MW/cm$^2$')
ax[0].set_ylim(0, 3.3 if FS < 11 else 3.9); ax[0].legend(fontsize=FS-2.5 if FS < 11 else FS-4, frameon=False, loc='upper right', ncol=1)
ax[0].set_title('(а)', fontsize=FS, color=NAVY, loc='left')
x = np.linspace(2.2, 14, 200)
ax[1].plot(x, 100*1.064/x, color=PUMP, label='λ$_p$ = 1,064 µm')
x2 = x[x >= 4.18]; ax[1].plot(x2, 100*2.09/x2, color=IDL, label='λ$_p$ = 2,09 µm')
ax[1].axvline(6.45, color=GREY, lw=0.8, ls=':'); ax[1].text(6.6, 3, '6,45 µm', color=GREY, fontsize=FS-2)
ax[1].set_xlabel('λ$_i$ (µm)'); ax[1].set_ylabel('макс. η$_i$ = λ$_p$/λ$_i$ (%)'); ax[1].set_ylim(0, 55)
ax[1].legend(fontsize=FS-2.5, frameon=False)
ax[1].set_title('(б)', fontsize=FS, color=NAVY, loc='left')
save(fig, 'F2')

# ===== Фиг. F3: пренастройка на ZGP и периоди на QPM =====
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
th = np.linspace(48, 56.5, 300); LS, LI = [], []
for t in np.radians(th):
    f = lambda x: m.zgp_dk_I(2.09, x, t)
    xs = np.linspace(4.181, 9.0, 600); v = f(xs)
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    if len(idx):
        from scipy.optimize import brentq
        xi = brentq(f, xs[idx[0]], xs[idx[0]+1]); LI.append((np.degrees(t), xi, m.signal(2.09, xi)))
LI = np.array(LI)
ax[0].plot(LI[:, 0], LI[:, 1], color=IDL, label='допълнителна вълна')
ax[0].plot(LI[:, 0], LI[:, 2], color=SIG, label='сигнал')
ax[0].set_xlabel('θ (°)'); ax[0].set_ylabel('λ (µm)'); ax[0].set_title('(а) ZGP, тип I (o → e + e), λ$_p$ = 2,09 µm', fontsize=FS-1)
ax[0].legend(fontsize=FS-2.5, frameon=False)
li = np.linspace(4.18, 12, 80)
ax[1].plot(li, [m.gaas_period(2.09, x) for x in li], color=IDL, label='OP-GaAs, λ$_p$ = 2,09 µm')
li2 = np.linspace(2.5, 4.5, 60)
ax[1].plot(li2, [m.ppln_period(1.064, x) for x in li2], color=PUMP, label='MgO:PPLN, λ$_p$ = 1,064 µm')
ax[1].set_xlabel('λ$_i$ (µm)'); ax[1].set_ylabel('Λ (µm)'); ax[1].set_ylim(0, 95)
ax[1].legend(fontsize=FS-2.5, frameon=False, loc='lower right')
ax[1].set_title('(б) период на QPM', fontsize=FS-1)
save(fig, 'F3')

# ===== Фиг. F4: схеми на напомпване =====
fig, ax = plt.subplots(figsize=(7.4, 3.3)); ax.set_xlim(0, 10.6); ax.set_ylim(-0.3, 6.3); ax.axis('off')
def box(x, y, w, h, txt, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc='white', ec=col, lw=1.4))
    ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=FS-2.5, color=NAVY)
def arr(x1, y1, x2, y2, col, lab=None, dy=0.12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12, color=col, lw=1.6))
    if lab: ax.text((x1+x2)/2, y1+dy, lab, ha='center', va='bottom', fontsize=FS-3, color=col)
rows = [(5.2, '(а) директно'), (3.2, '(б) тандем'), (1.2, '(в) DFG')]
for y, t in rows: ax.text(0.0, y+0.75, t, fontsize=FS-1.5, color=NAVY, weight='bold')
y = 4.5
box(0.1, y, 1.9, 0.8, 'Nd/Yb лазер\n1,03–1,06 µm', PUMP); arr(2.0, y+0.4, 3.6, y+0.4, PUMP, 'напомпване')
box(3.6, y, 2.9, 0.8, 'ОПО/OPA\nPPLN, KTA; LGS, BGSe, CSP', NAVY)
arr(6.5, y+0.55, 8.2, y+0.55, SIG, 'сигнал 1,3–2 µm'); arr(6.5, y+0.25, 8.2, y+0.25, IDL, 'допълнителна 3–12 µm', dy=-0.42)
y = 2.5
box(0.1, y, 1.9, 0.8, 'Nd/Yb лазер\n1 µm', PUMP); arr(2.0, y+0.4, 2.7, y+0.4, PUMP)
box(2.7, y, 2.2, 0.8, 'ОПО при израждане\n(PPLN, KTP)', NAVY); arr(4.9, y+0.4, 5.9, y+0.4, SIG, '~2 µm')
box(5.9, y, 1.9, 0.8, 'ОПО/OPA\nZGP, OP-GaAs', NAVY); arr(7.8, y+0.4, 9.4, y+0.4, IDL, '3–12 µm')
box(2.4, y-0.95, 2.9, 0.6, 'или Tm/Ho лазер, 1,9–2,1 µm', PUMP); arr(5.3, y-0.65, 5.9, y+0.15, PUMP)
y = 0.25
box(0.1, y+0.5, 1.9, 0.6, 'ω$_1$ (напр. 1 µm)', PUMP); box(0.1, y-0.25, 1.9, 0.6, 'ω$_2$ (напр. 1,5 µm)', SIG)
arr(2.0, y+0.8, 3.6, y+0.45, PUMP); arr(2.0, y+0.05, 3.6, y+0.35, SIG)
box(3.6, y, 2.9, 0.8, 'χ$^{(2)}$ кристал\nGaSe, LGS, AGS, OP-GaP', NAVY)
arr(6.5, y+0.4, 8.2, y+0.4, IDL, 'ω$_1$ − ω$_2$')
save(fig, 'F4')

# ===== Фиг. F5: пондеромоторна енергия и граница на HHG =====
fig, ax = plt.subplots(figsize=(4.6, 2.9))
lam = np.linspace(0.6, 4.2, 200)
ax.plot(lam, [m.Up_eV(1e14, x) for x in lam], color=NAVY, label='U$_p$')
ax.plot(lam, [3.17*m.Up_eV(1e14, x)+15.76 for x in lam], color=IDL, label='3,17U$_p$ + I$_{ion}$ (Ar)')
for x, col in [(0.8, PUMP), (3.2, IDL)]:
    y = 3.17*m.Up_eV(1e14, x)+15.76; ax.plot(x, y, 'o', color=col, ms=5); ax.text(x+0.1, y+(22 if x < 1 else -30), f'{y:.0f} eV', color=col, fontsize=FS-2)
ax.set_xlabel('λ (µm)'); ax.set_ylabel('енергия (eV) при 10$^{14}$ W/cm$^2$'); ax.legend(frameon=False, fontsize=FS-2)
save(fig, 'F5')
print('ok')
