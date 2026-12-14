"""Лекция 8, Близка ИЧ област. КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F5 в четивото на лекция 8.

Пуска се след chetivo_chisla.py. Записва ги в fig/.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import os, sys, json, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
import mat07 as m, nsopo as ns
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import figcomma; figcomma.use()          # decimal comma on all tick labels
NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
GREEN, GOLD = '#2B8A3E', '#B08900'
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})
R = json.load(open('results08.json'))
from matplotlib.ticker import FuncFormatter
def _c(x, p):
    s = f'{x:g}'; return s.replace('.', ',').replace('-', '−')
def save(fig, name):
    for a in fig.axes:
        if a.get_xscale() == 'linear': a.xaxis.set_major_formatter(FuncFormatter(_c))
        if a.get_yscale() == 'linear': a.yaxis.set_major_formatter(FuncFormatter(_c))
    if OUT == 'fig': fig.savefig(f'fig/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)

# ===== Фиг. F1: карта на източниците в близката ИЧ =====
fig, ax = plt.subplots(figsize=(7.4, 3.3))
rows = [('Ti:сапфир', 0.7, 1.0, NAVY), ('Yb, Nd', 1.02, 1.07, NAVY), ('Cr:форстерит', 1.2, 1.3, NAVY),
        ('Er (влакно)', 1.53, 1.6, NAVY), ('Tm, Ho', 1.85, 2.1, NAVY), ('Cr:ZnS/Se', 2.1, 2.6, NAVY),
        ('OPA, 0,8 µm: сигнал', 1.1, 1.6, SIG), ('OPA, 0,8 µm: допълнителна', 1.6, 2.6, IDL),
        ('OPA, 1,03 µm: сигнал', 1.4, 2.06, SIG), ('ns ОПО, KTP x-срез', 1.56, 1.58, SIG),
        ('cw/SPOPO, PPLN: сигнал', 1.4, 1.8, SIG)]
for k, (lab, a, b, col) in enumerate(rows[::-1]):
    ax.barh(k, b-a, left=a, height=0.55, color=col, alpha=0.85 if col != NAVY else 0.6)
    ax.text(0.68, k, lab, ha='right', va='center', fontsize=FS*0.8, color=NAVY)
ax.axvspan(1.25, 1.35, color=GREEN, alpha=0.12); ax.axvspan(1.65, 1.75, color=GREEN, alpha=0.12)
ax.text(1.30, len(rows)-0.3, 'тъкан\n1,3', ha='center', fontsize=FS*0.7, color=GREEN)
ax.text(1.70, len(rows)-0.3, 'тъкан\n1,7', ha='center', fontsize=FS*0.7, color=GREEN)
ax.axvline(1.4, color=GREY, ls='--', lw=0.8); ax.text(1.41, -0.9, '> 1,4 µm: безопасно за очите', fontsize=FS*0.7, color=GREY)
ax.set_xlim(0.65, 2.7); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_ylim(-1.2, len(rows)+0.6); ax.set_xlabel('Дължина на вълната (µm)')
ax.set_xlim(0.0, 2.7); ax.set_xticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6])
fig.tight_layout(); save(fig, 'F1')

# ===== Фиг. F2: изграждане на ns импулс =====
B = R['nsopo']; ktp = R['ktp']
o = ns.NsOPO(1.064e-6, ktp['ls']*1e-6, ktp['n'], ktp['deff']*1e-12, B['L'], B['Lopt'], 0.8, B['wp'], B['tau'])
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
for E, sty in ((2*B['Eth_R08'], '-'),):
    r = o.run(E); t = r['t']*1e9
    ax[0].plot(t, r['Pin']/1e6, color=PUMP, label='напомпване, вход')
    ax[0].plot(t, r['Pp']/1e6, '--', color=PUMP, label='напомпване, изход')
    ax[0].plot(t, r['Ps']/1e6, color=SIG, label='сигнал, изход')
    ax[0].plot(t, r['Pi']/1e6, color=IDL, label='допълнителна вълна')
ax[0].set_xlabel('t (ns)'); ax[0].set_ylabel('P (MW)'); ax[0].set_xlim(-20, 20)
ax[0].set_title(f'(а) E$_p$ = 2E$_{{th}}$ = {2*B["Eth_R08"]*1e3:.0f} mJ', fontsize=FS, color=NAVY)
ax[0].legend(fontsize=FS*0.68, frameon=False, loc='upper left')
for E, col in ((1.2*B['Eth_R08'], GOLD), (2*B['Eth_R08'], SIG), (4*B['Eth_R08'], NAVY)):
    r = o.run(E)
    ax[1].semilogy(r['t']*1e9, np.maximum(r['Ps'], 1e-12), color=col, label=f'{E/B["Eth_R08"]:.1f}×E$_{{th}}$'.replace('.', ','))
ax[1].set_ylim(1e-9, 3e6); ax[1].set_xlim(-25, 25); ax[1].set_xlabel('t (ns)'); ax[1].set_ylabel('P$_s$ (W)')
ax[1].set_title('(б) от шума до насищане', fontsize=FS, color=NAVY); ax[1].legend(fontsize=FS*0.7, frameon=False)
fig.tight_layout(); save(fig, 'F2')

# ===== Фиг. F3: изходна енергия и праг спрямо дължината на резонатора =====
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
for k, col, lab in (('R05', SIG, 'R = 0,5'), ('R08', NAVY, 'R = 0,8')):
    a = np.array(B['curves'][k]); ax[0].plot(a[:, 0]*1e3, a[:, 1]*1e3, 'o-', ms=3, color=col, label=lab)
ax[0].set_xlabel('E$_p$ (mJ)'); ax[0].set_ylabel('E$_s$ (mJ)'); ax[0].legend(frameon=False, fontsize=FS*0.8)
ax[0].set_title('(а) сигнал на изхода', fontsize=FS, color=NAVY)
a = np.array(B['thr_vs_Lopt'])
ax[1].plot(a[:, 0]*100, a[:, 1]*1e3, 'o-', color=SIG, ms=4)
ax[1].set_xlabel('оптична дължина на резонатора L$_{cav}$ (cm)'); ax[1].set_ylabel('E$_{th}$ (mJ)'); ax[1].set_ylim(0, None)
ax[1].set_title('(б) праг, R = 0,8', fontsize=FS, color=NAVY)
fig.tight_layout(); save(fig, 'F3')

# ===== Фиг. F4: криви на пренастройка =====
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.8))
ls = np.linspace(1.05, 1.6, 60)
for pols, col, lab in ((('e','o','o'), SIG, 'I: e → o + o'), (('e','o','e'), IDL, 'II: e → o + e'), (('e','e','o'), GREEN, 'II: e → e + o')):
    th = [np.degrees(m.pm_angles('BBO', 0.8, x, 'xz', pols)[0]) for x in ls]
    ax[0].plot(th, ls, color=col, label=lab); ax[0].plot(th, [m.idler(0.8, x) for x in ls], color=col, ls='--')
ax[0].set_xlabel('θ (°)'); ax[0].set_ylabel('λ (µm)'); ax[0].set_xlim(19, 40)
ax[0].set_title('(а) BBO, λ$_p$ = 0,8 µm', fontsize=FS, color=NAVY); ax[0].legend(fontsize=FS*0.65, frameon=False, loc='upper right')
ls = np.linspace(1.35, 2.06, 60)
th = [np.degrees(m.pm_angles('BBO', 1.03, x, 'xz', ('e','o','o'))[0]) for x in ls]
ax[1].plot(th, ls, color=SIG, label='сигнал'); ax[1].plot(th, [m.idler(1.03, x) for x in ls], '--', color=SIG, label='допълнителна вълна')
ax[1].set_xlabel('θ (°)'); ax[1].set_title('(б) BBO I, λ$_p$ = 1,03 µm', fontsize=FS, color=NAVY)
ax[1].legend(fontsize=FS*0.65, frameon=False, loc='upper right')
Lam = [1/(float(m._ln_e(1.03, 100))/1.03 - float(m._ln_e(x, 100))/x - float(m._ln_e(m.idler(1.03, x), 100))/m.idler(1.03, x)) for x in ls]
ax[2].plot(Lam, ls, color=NAVY, label='сигнал'); ax[2].plot(Lam, [m.idler(1.03, x) for x in ls], '--', color=NAVY, label='допълнителна вълна')
ax[2].set_xlabel('Λ (µm)'); ax[2].set_title('(в) MgO:PPLN, 100 °C', fontsize=FS, color=NAVY)
for a in ax[1:]: a.set_ylim(1.2, 4.6)
fig.tight_layout(); save(fig, 'F4')

# ===== Фиг. F5: двустъпален OPA =====
S = R['opa2']
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
a = np.array(S['E1_vs_L']); ax[0].semilogy(a[:, 0]*1e3, a[:, 1]*1e9, 'o-', color=SIG, ms=4)
ax[0].axhline(S['Eseed']*1e9, color=GREY, ls='--', lw=0.8); ax[0].text(1.5, S['Eseed']*1e9*1.5, 'засяващ импулс 30 pJ', fontsize=FS*0.75, color=GREY)
ax[0].set_xlabel('L$_1$ (mm)'); ax[0].set_ylabel('E$_s$ (nJ)'); ax[0].set_title(f'(а) стъпало 1: {S["Ep1"]*1e6:.0f} µJ, {S["I1_GW"]:.0f} GW/cm²', fontsize=FS, color=NAVY)
a = np.array(S['E2_vs_L'])
ax[1].plot(a[:, 0]*1e3, a[:, 1]*1e6, '-', color=SIG, lw=1.6, label='сигнал 1,3 µm')
ax[1].plot(a[:, 0]*1e3, a[:, 2]*1e6, '--', color=IDL, lw=1.6, label='допълнителна 2,08 µm')
k = np.argmin(abs(a[:, 0]-S['L2'])); ax[1].plot(a[k, 0]*1e3, a[k, 1]*1e6, 'o', color=SIG, ms=5)
ax[1].set_xlim(0, 5.1); ax[1].set_ylim(0, None)
ax[1].set_xlabel('L$_2$ (mm)'); ax[1].set_ylabel('E (µJ)'); ax[1].legend(frameon=False, fontsize=FS*0.75)
ax[1].set_title(f'(б) стъпало 2: 0,9 mJ, {S["I2_GW"]:.0f} GW/cm²', fontsize=FS, color=NAVY)
fig.tight_layout(); save(fig, 'F5')
print('ok')
