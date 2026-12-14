"""Лекция 10, Видима област. КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F5 в четивото на лекция 10 (около 1,5 мин).

Внася chetivo_chisla.py като модул. Записва ги в fig/.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import os, sys, json, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import figcomma; figcomma.use()
import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
from matplotlib.ticker import FuncFormatter
import mat07 as m
import chetivo_chisla as C
NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
GREEN, GOLD = '#2B8A3E', '#B08900'
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})
R = json.load(open('results10.json'))
def _c(x, p):
    s = f'{x:g}'; return s.replace('.', ',').replace('-', '−')
def save(fig, name):
    for a in fig.axes:
        if a.get_xscale() == 'linear': a.xaxis.set_major_formatter(FuncFormatter(_c))
        if a.get_yscale() == 'linear': a.yaxis.set_major_formatter(FuncFormatter(_c))
    if OUT == 'fig': fig.savefig(f'fig/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)

def wl_rgb(l):
    """approximate visible colour of wavelength l [um] (for the spectrum strip only)"""
    w = l*1e3
    if w < 380 or w > 750: return (0.85, 0.85, 0.85)
    if w < 440: r, g, b = -(w-440)/60, 0, 1
    elif w < 490: r, g, b = 0, (w-440)/50, 1
    elif w < 510: r, g, b = 0, 1, -(w-510)/20
    elif w < 580: r, g, b = (w-510)/70, 1, 0
    elif w < 645: r, g, b = 1, -(w-645)/65, 0
    else: r, g, b = 1, 0, 0
    f = 0.3+0.7*(w-380)/40 if w < 420 else (0.3+0.7*(750-w)/105 if w > 645 else 1)
    return tuple(min(1, max(0, (v*f)))*0.9+0.05 for v in (r, g, b))

# ===== Фиг. F1: карта на видимите източници =====
fig, ax = plt.subplots(figsize=(7.4, 3.6))
rows = [('Багрилни лазери (набор багрила)', [(0.40, 0.90)], GREY),
        ('ГВХ на Ti:сапфир', [(0.35, 0.50)], GREY),
        ('ns ОПО, BBO, 355 nm: сигнал', [(0.41, 0.71)], SIG),
        ('fs OPA, BBO, 400 nm: сигнал', [(0.46, 0.75)], SIG),
        ('fs OPA 800 nm + ГВХ/СЧС', [(0.29, 0.80)], GOLD),
        ('SPOPO, BIBO, 415 nm', [(0.48, 0.71)], SIG),
        ('SPOPO, PPLN + ГВХ в резонатора', [(0.665, 0.785)], GOLD),
        ('cw SRO 532 nm + ГВХ в резонатора', [(0.425, 0.489)], GOLD),
        ('cw ОПО 532 nm + ГВХ (търговски)', [(0.45, 0.65)], GOLD)]
n = len(rows)
for k, (lab, segs, col) in enumerate(rows[::-1]):
    for a, b in segs:
        ax.barh(k, b-a, left=a, height=0.55, color=col, alpha=0.85 if col != GREY else 0.55)
    ax.text(0.255, k, lab, ha='right', va='center', fontsize=FS*0.78, color=NAVY)
xs = np.linspace(0.38, 0.75, 300)
for x0, x1 in zip(xs[:-1], xs[1:]):
    ax.axvspan(x0, x1, ymin=0, ymax=0.035, color=wl_rgb(x0), lw=0)
for lp, lab, ha in ((0.355, '355 ', 'right'), (0.400, '400 ', 'right'), (0.415, ' 415', 'left'), (0.515, '515 ', 'right'), (0.532, ' 532', 'left')):
    ax.axvline(lp, color=PUMP, ls=':', lw=0.9); ax.text(lp, n-0.15, lab, color=PUMP, ha=ha, fontsize=FS*0.7)
ax.set_xlim(0.26, 0.92); ax.set_ylim(-0.8, n+0.2); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('Дължина на вълната (µm)')
save(fig, 'F1')

# ===== Фиг. F2: криви на пренастройка на BBO при 355 nm и SHG =====
lp = 0.355
ls = np.linspace(0.41, 0.709, 120)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.4, 1]))
for t, st in (('I', '-'), ('II', '--')):
    th = np.array([C.bbo_pm(lp, l, t) for l in ls]); ok = np.array([x is not None for x in th])
    thd = np.degrees(np.array([x if x is not None else np.nan for x in th], float))
    a1.plot(thd, ls, st, color=SIG, label=f'тип {t}: сигнал')
    a1.plot(thd, [m.idler(lp, l) for l in ls], st, color=IDL, label=f'тип {t}: допълнителна')
a1.axhline(0.71, color=GREY, lw=0.6); a1.text(23.3, 0.78, 'израждане 0,71 µm', color=GREY, fontsize=FS*0.75)
a1.set_xlabel('θ (°)'); a1.set_ylabel('λ (µm)'); a1.set_ylim(0.4, 2.6); a1.legend(fontsize=FS*0.7, frameon=False, ncol=2, loc='upper right')
a1.set_title('(а) ОПО, BBO, λp = 355 nm', fontsize=FS*0.9, color=NAVY)
lf = np.linspace(0.412, 0.75, 100)
ths = [np.degrees(C.brentq(lambda t: C.shg_dk(l, t), 0.2, np.pi/2-1e-6)) for l in lf]
a2.plot(ths, lf*1e3/2, color=PUMP)
a2.axhline(R['BBO_SHG_cutoff_fund_nm']/2, color=GREY, ls=':', lw=0.8)
a2.text(27, R['BBO_SHG_cutoff_fund_nm']/2+5, f"граница ≈ {R['BBO_SHG_cutoff_fund_nm']/2:.0f} nm", color=GREY, fontsize=FS*0.75)
a2.set_xlabel('θ (°)'); a2.set_ylabel('λ на ГВХ (nm)'); a2.set_xlim(25, 92)
a2.set_title('(б) ГВХ на сигнала, BBO тип I', fontsize=FS*0.9, color=NAVY)
fig.tight_layout(); save(fig, 'F2')

# ===== Фиг. F3: ширина на линията на ns ОПО =====
ls = np.linspace(0.43, 0.70, 40)
fig, ax = plt.subplots(figsize=(6.2, 3.1))
for t, st in (('I', '-'), ('II', '--')):
    nu1 = np.array([C.cm1(C.lw_single_pass(lp, l, t, C.L_ex)) for l in ls])
    nuN = nu1/np.sqrt(R['ns_N_in_tau'])
    nuth = np.array([C.cm1(C.lw_angle(lp, l, t, 0.5e-3)) for l in ls])
    ax.plot(ls, nuN, st, color=SIG, label=f'тип {t}: лента/√N')
    ax.plot(ls, nuth, st, color=PUMP, label=f'тип {t}: разходимост 0,5 mrad')
ax.axhline(R['FSR_cm'], color=GREY, lw=0.7); ax.text(0.435, R['FSR_cm']*1.15, r'надлъжен мод ($L_{\rm cav}$ = 5 cm)', color=GREY, fontsize=FS*0.72)
ax.set_yscale('log'); ax.set_xlabel('λs (µm)'); ax.set_ylabel(r'$\Delta\tilde\nu$ (cm$^{-1}$)')
ax.legend(fontsize=FS*0.7, frameon=False, ncol=2, loc='upper left'); ax.set_ylim(0.05, 3e3)
save(fig, 'F3')

# ===== Фиг. F4: OPA при 400 nm срещу 800 nm =====
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
ls4 = np.linspace(0.46, 0.79, 40); ls8 = np.linspace(1.1, 1.59, 40)
for lsx, lp_, col, lab in ((ls4, 0.4, PUMP, '400 nm'), (ls8, 0.8, NAVY, '800 nm')):
    P = [C.bbo_par(lp_, l, 'I') for l in lsx]
    x = lsx/lp_
    a1.plot(x, [p['dsp'] for p in P], '-', color=col, label=f'δsp, {lab}')
    a1.plot(x, [p['dip'] for p in P], '--', color=col, label=f'δip, {lab}')
    a2.plot(x, [p['dlam5_nm']/(l*1e3)*1e2 for p, l in zip(P, lsx)], color=col, label=lab)
a1.axhline(0, color=GREY, lw=0.6)
a1.set_xlabel('λs / λp'); a1.set_ylabel('GVM (fs/mm)'); a1.legend(fontsize=FS*0.68, frameon=False, ncol=2)
a1.set_title('(а) BBO тип I', fontsize=FS*0.9, color=NAVY)
a2.set_yscale('log'); a2.set_ylim(0.5, 100); a2.set_xlabel('λs / λp'); a2.set_ylabel('Δλs / λs (%)')
a2.set_title('(б) лента при ΓL = 5', fontsize=FS*0.9, color=NAVY); a2.legend(fontsize=FS*0.75, frameon=False)
fig.tight_layout(); save(fig, 'F4')

# ===== Фиг. F5: покритие на OPA с напомпване 800 nm чрез SHG/SFG =====
cov = R['coverage_800']
order = [('FH idler', '4ω допълнителна', IDL), ('FH signal', '4ω сигнал', SIG), ('SFG i+p', 'СЧС допълнителна + λp', IDL),
         ('SFG s+p', 'СЧС сигнал + λp', SIG), ('SH idler', 'ГВХ допълнителна', IDL), ('SH signal', 'ГВХ сигнал', SIG),
         ('idler', 'допълнителна вълна', IDL), ('signal', 'сигнал', SIG)]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
for k, (key, lab, col) in enumerate(order):
    a, b = cov[key]; ax.barh(k, b-a, left=a, height=0.55, color=col, alpha=0.85)
    ax.text(0.27, k, lab, ha='right', va='center', fontsize=FS*0.78, color=NAVY)
ax.axvline(0.8, color=PUMP, ls=':', lw=0.9); ax.text(0.8, len(order)-0.3, 'λp', color=PUMP, ha='center', fontsize=FS*0.75)
ax.set_xscale('log'); ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.3, 1.6, 2, 2.6])
ax.xaxis.set_major_formatter(FuncFormatter(_c)); ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, p: ''))
ax.set_xlim(0.28, 2.8); ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_ylim(-0.7, len(order))
ax.set_xlabel('Дължина на вълната (µm)')
save(fig, 'F5')
print('ok')
