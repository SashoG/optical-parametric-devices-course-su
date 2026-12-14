"""Лекция 4, Непрекъснати ОПО. КЪМ ЧЕТИВОТО: фигури.
Всички фигури в четивото на лекция 4.

Схеми, прагове, изчерпване, клъстери, ширина на усилването, пренастройка, приемлива ширина.
Пуска се след chetivo_i_zadachi_chisla.py (чете results.json). Записва ги в fig/.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
sys.path.insert(0, SRC)                                   # mgoln.py
sys.path.insert(0, os.path.join(SRC, '..', 'common'))  # figcomma.py
import numpy as np, matplotlib
matplotlib.use('Agg')
import figcomma; figcomma.use()
num = figcomma.num
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.integrate import quad
from scipy.optimize import brentq
from mgoln import *
OUT = os.path.join(SRC, 'fig'); os.makedirs(OUT, exist_ok=True)
# цветове на курса: напомпване синьо, сигнал оранжево, допълнителна вълна лилаво (README-slides.md)
CP, CS, CI = '#2A6FDB', '#D9480F', '#7B2CBF'
NAVY, GREEN, YEL, GR = '#1B2A41', '#2B8A3E', '#C77C02', '#666666'
B, O = CP, CS
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#999999',
    'axes.linewidth': 0.8, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
    'xtick.color': '#444444', 'ytick.color': '#444444', 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
lp, ls0 = 1.064, 1.550; T0 = 100.0
RES = os.path.join(HERE, 'results.json')   # първо: python3 chetivo_i_zadachi_chisla.py
R = json.load(open(RES))

# Ф1: схеми
fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.8))
cfg = [('SRO', ['s']), ('DRO', ['s', 'i']), ('PE-SRO', ['p', 's']), ('TRO', ['p', 's', 'i'])]
col = {'p': CP, 's': CS, 'i': CI}
nm = {'p': 'p', 's': 's', 'i': 'i'}
for ax, (t, res) in zip(axs.flat, cfg):
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis('off'); ax.set_title(t, fontsize=10, fontweight='bold')
    for x in (2, 8): ax.add_patch(Rectangle((x-0.1, 0.4), 0.2, 3.2, color='#555555', zorder=3))
    ax.add_patch(Rectangle((4, 0.5), 2, 3.0, facecolor='#e8eef7', edgecolor='#777777', zorder=1))
    ax.text(5, 3.75, 'χ⁽²⁾ кристал', ha='center', va='center', fontsize=7)
    ys = {'p': 3.0, 's': 2.0, 'i': 1.0}
    for w in 'psi':
        y = ys[w]; cl = col[w]
        if w in res:
            ax.plot([2.1, 7.9], [y+0.13, y+0.13], color=cl, lw=1.4, zorder=2)
            ax.plot([2.1, 7.9], [y-0.13, y-0.13], color=cl, lw=1.4, zorder=2)
        elif w == 'p':
            ax.plot([2.1, 7.9], [y, y], color=cl, lw=1.4, zorder=2)
        else:
            ax.plot([4.0, 7.9], [y, y], color=cl, lw=1.4, zorder=2)
        if w == 'p':
            ax.annotate('', xy=(1.9, y), xytext=(0.3, y), arrowprops=dict(arrowstyle='->', color=cl, lw=1.4))
        else:
            ax.annotate('', xy=(9.8, y), xytext=(8.1, y), arrowprops=dict(arrowstyle='->', color=cl, lw=1.4))
        ax.text(0.3 if w == 'p' else 9.8, y+0.25, {'p':'$\\omega_p$','s':'$\\omega_s$','i':'$\\omega_i$'}[w], color=cl, fontsize=8, ha='left' if w=='p' else 'right')
fig.text(0.5, 0.0, 'Двойна линия: вълната резонира. Единична: преминава веднъж през кристала.', ha='center', fontsize=8, color=GR)
fig.savefig(f'{OUT}/f1_schemes.pdf'); plt.close(fig)

# Ф2: праг като функция на deff (равнинни вълни, параметри като Breunig 2011, фиг. 3)
d = np.linspace(2, 20, 200)*1e-12
P_sro = c*eps0*8*1.5e-6*3e-6*8000e-12/(8*np.pi**2*d**2*0.02**2)*0.02
enh = 4*0.04/(0.04+0.04)**2
curves = [('SRO', P_sro, NAVY), ('PE-SRO', P_sro/enh, GREEN), ('DRO', P_sro*0.02/4, YEL), ('TRO', P_sro*0.02/4/enh, GR)]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for n_, P, cl in curves:
    ax.semilogy(d*1e12, P, color=cl); ax.text(20.3, P[-1], n_, color='#191919', va='center', fontsize=8)
ax.set_xlabel('$d_{\\rm eff}$ (pm/V)'); ax.set_ylabel('Праг $P_{\\rm th}$ (W)'); ax.set_xlim(2, 22)
fig.savefig(f'{OUT}/f2_thresholds.pdf'); plt.close(fig)

# Ф3: изчерпване на напомпването в SRO
Psi = np.linspace(1e-3, np.pi, 400); N_pw = Psi**2/np.sin(Psi)**2; D_pw = np.sin(Psi)**2
fig, ax = plt.subplots(figsize=(5.2, 3.2))
m = N_pw < 10
ax.plot(N_pw[m], D_pw[m], color=CP, label='плоски вълни')
# не е пресметнато: ориентировъчен литературен максимум за гаусови снопове (≈ 70 % при N ≈ 6,5–7)
ax.errorbar([6.75], [0.72], xerr=[[0.25], [0.25]], fmt='o', ms=7, color=CS, mec='white', mew=1.5, capsize=3,
            label='гаусови снопове: максимум ≈ 70 % (литература)')
ax.axvline(np.pi**2/4, color=GR, lw=0.8, ls=':'); ax.text(np.pi**2/4+0.1, 0.35, '$N=\\pi^2/4$', fontsize=8, color=GR)
ax.set_xlabel('$N = P_p/P_{\\rm th}$'); ax.set_ylabel('Изчерпване на напомпването'); ax.set_xlim(1, 10); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8, loc='lower right')
fig.savefig(f'{OUT}/f3_depletion.pdf'); plt.close(fig)

# Ф4: клъстери в DRO
L, Lair = 0.05, 0.05
li0 = idler(lp, ls0)
FSRs = c/(2*(Lair + ng(ls0, T0)*L)); FSRi = c/(2*(Lair + ng(li0, T0)*L))
nup = c/(lp*1e-6); nus0 = c/(ls0*1e-6)
m0 = np.round(nus0/FSRs); ms = m0 + np.arange(-400, 401)
nus = ms*FSRs; nui_need = nup - nus
nn = np.round(nui_need/FSRi); delta = nui_need - nn*FSRi   # разстройка, Hz
# изместваме, така че централният мод да е точно в резонанс
delta = (delta - delta[400] + FSRi/2) % FSRi - FSRi/2
R['FSRs_MHz'] = FSRs/1e6; R['FSRi_MHz'] = FSRi/1e6
R['cluster_GHz'] = FSRs*FSRi/abs(FSRs-FSRi)/1e9
fig, ax = plt.subplots(figsize=(5.6, 3.0))
x = (nus - nus[400])/1e9
ax.plot(x, np.abs(delta)/1e6, 'o', ms=2.5, color=CS)
lw_ = FSRs/100/1e6
ax.axhline(lw_, color=NAVY, lw=1, ls='--'); ax.text(x[-1], lw_*1.6, 'ширина на резонанса (финес 100)', ha='right', fontsize=7, color='#191919')
ax.set_yscale('log'); ax.set_ylim(1e-2, FSRi/2e6*1.2)
ax.set_xlabel('Отместване на сигнала (GHz)'); ax.set_ylabel('|δν| до най-близкия\nмод на допълнителната вълна (MHz)')
fig.savefig(f'{OUT}/f4_clusters.pdf'); plt.close(fig)

# Ф5: крива на усилването за няколко дължини
fig, ax = plt.subplots(figsize=(5.2, 3.0))
dnu = np.linspace(-1.5e12, 1.5e12, 3001)
dng = ng(ls0, T0) - ng(li0, T0)
for Lc, cl in ((0.01, '#F4A582'), (0.03, '#E8743B'), (0.05, '#A33506')):
    dk = 2*np.pi*dng*dnu/c
    ax.plot(dnu/1e12, np.sinc(dk*Lc/2/np.pi)**2, color=cl, label=f'L = {int(Lc*1e3)} mm')
ax.set_xlabel('Отместване на сигнала $\\nu_s-\\nu_{s0}$ (THz)'); ax.set_ylabel('Нормирано усилване')
ax.legend(frameon=False, fontsize=8)
fig.savefig(f'{OUT}/f5_gainbw.pdf'); plt.close(fig)

# Ф6: температурна пренастройка, многорешетъчен MgO:PPLN
fig, ax = plt.subplots(figsize=(5.4, 3.4))
Ts = np.linspace(30, 200, 86)
blues = ['#D7C4EE', '#BC9BE3', '#A072D6', '#8650C6', '#6A2FA8', '#4A1A7A']   # оттенъци на цвета на допълнителната вълна
tune = {}
for k, Lam0 in enumerate((29.0, 29.5, 30.0, 30.5, 31.0, 31.5)):
    li_T = []
    for T in Ts:
        try: li_T.append(idler(lp, signal_for(lp, Lam0, T)))
        except ValueError: li_T.append(np.nan)
    li_T = np.array(li_T); tune[Lam0] = li_T
    ok=~np.isnan(li_T); ax.plot(Ts, li_T, color=blues[k]); ax.text(Ts[ok][-1]+3, li_T[ok][-1], f'Λ = {num(Lam0, "{:.1f}")} µm', fontsize=7, va='center')
ax.set_xlabel('Температура (°C)'); ax.set_ylabel('$\\lambda_i$ (µm)'); ax.set_xlim(30, 230)
sec = ax.secondary_yaxis('right', functions=(lambda li_: 1/(1/lp - 1/li_), lambda ls_: 1/(1/lp - 1/ls_)))
sec.set_ylabel('$\\lambda_s$ (µm)')
ax.spines['right'].set_visible(True)
fig.savefig(f'{OUT}/f6_tuning.pdf'); plt.close(fig)
R['tune_ranges'] = {str(k): [float(np.nanmin(v)), float(np.nanmax(v))] for k, v in tune.items()}

# Ф7: температурна приемна ширина
Lam25 = R['Lam_room_design']
fig, ax = plt.subplots(figsize=(5.2, 3.0))
T = np.linspace(T0-15, T0+15, 3001)
dk = dk_um(lp, ls0, T) - 2*np.pi/period(Lam25, T)
for Lc, cl in ((0.01, '#9DB8E8'), (0.03, CP), (0.05, NAVY)):
    ax.plot(T-T0, np.sinc(dk*Lc*1e6/2/np.pi)**2, color=cl, label=f'L = {int(Lc*1e3)} mm')
ax.set_xlabel('$T - T_0$ (K)'); ax.set_ylabel('$\\mathrm{sinc}^2(\\Delta k L/2)$'); ax.legend(frameon=False, fontsize=8)
fig.savefig(f'{OUT}/f7_tempacc.pdf'); plt.close(fig)
json.dump(R, open(RES, 'w'), indent=1, ensure_ascii=False)
print({k: R[k] for k in ('FSRs_MHz', 'FSRi_MHz', 'cluster_GHz')}); print(R['tune_ranges'])
