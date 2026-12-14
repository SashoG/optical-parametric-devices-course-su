"""Лекция 7, Нелинейни материали. КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F5 в четивото на лекция 7.

F1: двуосни кристали и V_z; F2: deff; F3: GVM; F4: Γ срещу L_qs; F5: прозрачност.
Пуска се след chetivo_chisla.py. Записва ги в fig/.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import os, sys, json, numpy as np, matplotlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'common'))
matplotlib.use('Agg')
import figcomma; figcomma.use(); num = figcomma.num
import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
import mat07 as m
NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
GREEN, GOLD = '#2B8A3E', '#B08900'
OUT = os.environ.get('FIGOUT', os.path.join(HERE, 'fig')); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})
R = json.load(open(os.path.join(HERE, 'results07.json')))
COL = {'BBO': PUMP, 'BIBO': SIG, 'LBO': GREEN, 'KTP': IDL, 'PPLN': NAVY, 'LGS': GOLD}
def save(fig, name):
    if os.path.abspath(OUT) == os.path.join(HERE, 'fig'): fig.savefig(f'{OUT}/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)

# ===== Фиг. F2: deff в главните равнини =====
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
th = np.radians(np.r_[np.linspace(0.5, 89.9, 360), np.linspace(90.1, 179.5, 360)]); lp, ls = 0.8, 1.3; li = m.idler(lp, ls)
Om = m.optic_axis_angle('BIBO', 0.8)
for pols, lab, st in [(('e','o','o'), 'xz: e → o + o', '-'), (('o','e','e'), 'xz: o → e + e', '--')]:
    d = [abs(m.deff('BIBO', t, 0.0, pols, (lp, ls, li))) for t in th]
    ax[0].plot(np.degrees(th), d, st, color=SIG, label=lab)
for x in (np.degrees(Om), 180-np.degrees(Om)): ax[0].axvline(x, color=GREY, lw=0.8)
ax[0].text(np.degrees(Om)+2, 3.4, 'V$_z$', color=GREY); ax[0].text(180-np.degrees(Om)-3, 3.4, '180°−V$_z$', color=GREY, ha='right')
for pols, mk in ((('e','o','o'), 'o'), (('o','e','e'), 's')):   # ъгли на синхронизъм на двата процеса
    for t in m.pm_angles('BIBO', lp, ls, 'xz', pols):
        ax[0].plot(np.degrees(t), abs(m.deff('BIBO', t, 0.0, pols, (lp, ls, li))), mk, color=SIG, ms=5, mfc=SIG if mk == 'o' else 'white')
ax[0].set_xlabel('θ (°)'); ax[0].set_ylabel('|$d_\\mathrm{eff}$| (pm/V)'); ax[0].set_xlim(0, 180); ax[0].set_ylim(0, 3.6)
ax[0].set_title('(а) BIBO, тип I', fontsize=FS, color=NAVY); ax[0].legend(fontsize=FS*0.72, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.93))
a = np.radians(np.linspace(0, 89.9, 181))
ax[1].plot(np.degrees(a), 2.2*np.cos(a), color=PUMP, label='BBO: d$_{22}$cosθ')
ax[1].plot(np.degrees(a), [abs(m.deff('LBO', np.pi/2, x, ('e','o','o'), (lp, ls, li))) for x in a], color=GREEN, label='LBO (xy): d$_{32}$cosφ')
ax[1].plot(np.degrees(a), [abs(m.deff('KTP', x, 0.0, ('o','o','e'), (lp, ls, li))) for x in a], color=IDL, label='KTP (xz, тип II): d$_{24}$sinθ')
for r, col in [(R['800'][0], PUMP), (R['800'][2], GREEN), (R['800'][3], IDL)]:
    ax[1].plot(r['angle'], r['deff'], 'o', color=col, ms=5)
ax[1].set_xlabel('θ или φ (°)'); ax[1].set_xlim(0, 90); ax[1].set_ylim(0, 4)
ax[1].set_title('(б) BBO, LBO, KTP', fontsize=FS, color=NAVY); ax[1].legend(fontsize=FS*0.72, frameon=False, loc='upper left')
fig.tight_layout(); save(fig, 'F2')

# ===== Фиг. F1: показатели на BIBO и ъгъл V_z =====
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
l = np.linspace(0.45, 3.0, 300)
for f, lab, col in zip(m.CRYSTALS['BIBO']['n'], ('n$_x$', 'n$_y$', 'n$_z$'), (PUMP, SIG, IDL)):
    ax[0].plot(l, f(l), color=col, label=lab)
ax[0].set_xlabel('λ (µm)'); ax[0].set_ylabel('показател на пречупване'); ax[0].legend(frameon=False, fontsize=FS*0.8)
ax[0].set_title('(а) BIBO', fontsize=FS, color=NAVY)
l = np.linspace(0.5, 2.5, 200)
for nm, col in (('BIBO', SIG), ('LBO', GREEN), ('KTP', IDL)):
    ax[1].plot(l, [np.degrees(m.optic_axis_angle(nm, x)) for x in l], color=col, label=nm)
ax[1].axhline(45, color=GREY, lw=0.8); ax[1].text(0.55, 46.5, 'отрицателен', color=GREY, fontsize=FS*0.75); ax[1].text(0.55, 41, 'положителен', color=GREY, fontsize=FS*0.75)
ax[1].set_xlabel('λ (µm)'); ax[1].set_ylabel('V$_z$ (°)'); ax[1].legend(frameon=False, fontsize=FS*0.8, loc='center right', bbox_to_anchor=(1, 0.62))
ax[1].set_title('(б) ъгъл между оптичната ос и z', fontsize=FS, color=NAVY)
fig.tight_layout(); save(fig, 'F1')

# ===== Фиг. F3: GVM спрямо дължината на вълната на сигнала =====
def gvm_curve(name, plane, pols, lp, ls_arr, k=0):
    out = []
    for ls in ls_arr:
        li = m.idler(lp, ls)
        try: a = m.pm_angles(name, lp, ls, plane, pols)[k]
        except IndexError: out.append((np.nan, np.nan)); continue
        thh, ph = m.angles(plane, a)
        if name == 'BBO': ph = np.pi/2
        ng = [m.n_group(name, x, thh, ph, p) for x, p in zip((lp, ls, li), pols)]
        out.append(((ng[1]-ng[0])/m.c*1e12, (ng[2]-ng[0])/m.c*1e12))
    return np.array(out)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=False)
ls8 = np.linspace(1.1, 1.58, 25)
for name, plane, pols, col in (('BBO', 'xz', ('e','o','o'), PUMP), ('BIBO', 'xz', ('e','o','o'), SIG), ('LBO', 'xy', ('e','o','o'), GREEN)):
    g = gvm_curve(name, plane, pols, 0.8, ls8)
    ax[0].plot(ls8, g[:, 0], '-', color=col, label=name); ax[0].plot(ls8, g[:, 1], '--', color=col)
ax[0].axhline(0, color=GREY, lw=0.6); ax[0].set_xlabel('λ$_s$ (µm)'); ax[0].set_ylabel('GVM (fs/mm)')
ax[0].set_title('(а) напомпване 800 nm, тип I', fontsize=FS, color=NAVY); ax[0].legend(frameon=False, fontsize=FS*0.8)
ls10 = np.linspace(1.4, 2.0, 25)
for name, plane, pols, col in (('BBO', 'xz', ('e','o','o'), PUMP), ('BIBO', 'xz', ('e','o','o'), SIG), ('KTP', 'xz', ('o','o','e'), IDL)):
    g = gvm_curve(name, plane, pols, 1.03, ls10)
    ax[1].plot(ls10, g[:, 0], '-', color=col, label=name); ax[1].plot(ls10, g[:, 1], '--', color=col)
gl = []
for ls in ls10:
    li = m.idler(1.03, ls); ng = [m._ln_e(x) - x*(m._ln_e(x+1e-4)-m._ln_e(x-1e-4))/2e-4 for x in (1.03, ls, li)]
    gl.append(((ng[1]-ng[0])/m.c*1e12, (ng[2]-ng[0])/m.c*1e12))
gl = np.array(gl); ax[1].plot(ls10, gl[:, 0], '-', color=NAVY, label='MgO:PPLN'); ax[1].plot(ls10, gl[:, 1], '--', color=NAVY)
ax[1].axhline(0, color=GREY, lw=0.6); ax[1].set_xlabel('λ$_s$ (µm)')
ax[1].set_title('(б) напомпване 1030 nm', fontsize=FS, color=NAVY); ax[1].legend(frameon=False, fontsize=FS*0.75, ncol=2)
ax[1].text(0.02, 0.02, '— δ$_{sp}$   - - δ$_{ip}$', transform=ax[1].transAxes, color=NAVY, fontsize=FS*0.8)
fig.tight_layout(); save(fig, 'F3')

# ===== Фиг. F4: компромис Γ срещу L_qs =====
fig, ax = plt.subplots(figsize=(5.6, 3.4))
L = np.logspace(-1, 1.5, 100)
for gl in (1, 3, 10):
    ax.plot(L, gl/(L*0.1), color=GREY, lw=0.7); x0 = gl/(4*0.1)
    ax.text(x0, 4, f'ΓL = {gl}', color=GREY, fontsize=FS*0.7, ha='left', va='bottom', rotation=-33)
for key, mk in (('800', 'o'), ('1030', 's')):
    for r in R[key]:
        nm = r['label'].split()[0].replace('MgO:', '')
        ax.plot(r['Lqs_mm'], r['Gamma_cm'], mk, color=COL.get(nm, NAVY), ms=7, mfc='none' if key == '1030' else COL.get(nm, NAVY))
        ax.annotate(f"{nm} ({key})", (r['Lqs_mm'], r['Gamma_cm']), textcoords='offset points', xytext=(5, 3), fontsize=FS*0.7, color=COL.get(nm, NAVY))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.15, 30); ax.set_ylim(3, 120)
ax.set_xlabel('квазистатична дължина L$_{qs}$ при τ$_p$ = 100 fs (mm)'); ax.set_ylabel('Γ при 50 GW/cm² (1/cm)')
fig.tight_layout(); save(fig, 'F4')

# ===== Фиг. F5: обхвати на прозрачност =====
rows = [  # (име, от, до, група)
    ('KDP', 0.18, 1.5, 'ox'), ('LBO', 0.16, 3.2, 'ox'), ('BBO', 0.19, 3.5, 'ox'), ('BIBO', 0.29, 2.6, 'ox'),
    ('KTP', 0.35, 4.5, 'ox'), ('MgO:LN', 0.33, 5.5, 'ox'),
    ('LGS', 0.32, 11.6, 'mir'), ('AGS', 0.5, 13, 'mir'), ('BGSe', 0.47, 18, 'mir'), ('CSP', 0.5, 9, 'mir'),
    ('ZGP', 2.0, 12, 'mir'), ('OP-GaP', 0.57, 12, 'mir'), ('OP-GaAs', 0.9, 17, 'mir')]
fig, ax = plt.subplots(figsize=(7.4, 3.4))
for k, (nm, a, b, g) in enumerate(rows):
    ax.barh(k, np.log10(b)-np.log10(a), left=np.log10(a), color=PUMP if g == 'ox' else IDL, alpha=0.85, height=0.6)
    ax.text(np.log10(b)+0.02, k, f'{num(a)}–{num(b)}', va='center', fontsize=FS*0.7, color=NAVY)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
ticks = [0.2, 0.5, 1, 2, 5, 10, 20]; ax.set_xticks(np.log10(ticks)); ax.set_xticklabels([num(t) for t in ticks])
ax.set_xlim(np.log10(0.15), np.log10(30)); ax.set_xlabel('λ (µm)')
for x, lab, ha in ((0.8, 'Ti:сапфир ', 'right'), (1.03, ' Yb', 'left'), (2.0, 'Tm/Ho', 'center')):
    ax.axvline(np.log10(x), color=SIG, lw=0.8, ls='--'); ax.text(np.log10(x), -1.1, lab, color=SIG, fontsize=FS*0.7, ha=ha)
fig.tight_layout(); save(fig, 'F5')
print('ok')
