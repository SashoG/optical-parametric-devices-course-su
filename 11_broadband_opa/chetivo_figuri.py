"""Лекция 11, Широколентово усилване. КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F6 в четивото на лекция 11 (по реда в текста).

Пуска се след chetivo_chisla.py. Записва ги в fig/.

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
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import nopa as P, mat07 as M
NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
GREEN, GOLD = '#2B8A3E', '#B08900'
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})
r = np.radians; d = np.degrees; GW = 1e13
def _c(x, p):
    s = f'{x:g}'; return s.replace('.', ',').replace('-', '−')
def save(fig, name):
    for a in fig.axes:
        if a.axison and a.get_xscale() == 'linear': a.xaxis.set_major_formatter(FuncFormatter(_c))
        if a.axison and a.get_yscale() == 'linear': a.yaxis.set_major_formatter(FuncFormatter(_c))
    if OUT == 'fig': fig.savefig(f'fig/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)
def arrow(ax, p0, p1, col, lw=2.2, ls='-', label=None, off=(0, 0), ha='center'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=16, color=col, lw=lw, linestyle=ls))
    if label:
        ax.text((p0[0]+p1[0])/2+off[0], (p0[1]+p1[1])/2+off[1], label, color=col, ha=ha, va='center', fontsize=FS+1)

# ===== Фиг. F1: колинеарен OPA при израждане, 800 nm: BBO срещу BIBO; BBO без израждане =====
fig, a1 = plt.subplots(figsize=(6.4, 3.1))
ls = np.linspace(1.15, 2.6, 1500)
for setup, col, lab in (('BBO', SIG, 'BBO, израждане'), ('BIBO', IDL, 'BIBO, израждане')):
    th = P.theta_pm(setup, 0.8, 1.6, 0)
    G = P.gain(setup, 0.8, ls, th, 0, 2e-3, 50*GW); a1.plot(ls*1e3, G/G.max(), color=col, lw=2, label=lab)
th = P.theta_pm('BBO', 0.8, 1.3, 0); G = P.gain('BBO', 0.8, ls, th, 0, 2e-3, 50*GW)
a1.plot(ls*1e3, G/G.max(), color=GREY, lw=1.5, ls='--', label='BBO, λ$_s$ = 1,3 µm (и допълнителна 2,08 µm)')
a1.set_xlabel('λ$_s$ (nm)'); a1.set_ylabel('G / G$_{max}$'); a1.set_ylim(0, 1.42); a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
a1.legend(frameon=False, fontsize=FS-1, loc='upper center', ncol=2)
save(fig, 'F1')

# ===== Фиг. F2: геометрия на NOPA: вълнови вектори и групови скорости =====
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
for a in (a1, a2): a.set_aspect('equal'); a.axis('off')
# exaggerated angles for readability
al, Om = r(9), r(28); ks, ki = 5.0, 2.6
kp = np.hypot(ks + ki*np.cos(Om), ki*np.sin(Om)); alr = np.arctan2(ki*np.sin(Om), ks + ki*np.cos(Om))
O = np.array([0, 0]); Pp = kp*np.array([np.cos(alr), np.sin(alr)])
arrow(a1, O, (ks, 0), SIG, label=r'$\mathbf{k}_s$', off=(0, -0.35))
arrow(a1, (ks, 0), Pp, IDL, label=r'$\mathbf{k}_i$', off=(0.45, -0.1))
arrow(a1, O, Pp, PUMP, label=r'$\mathbf{k}_p$', off=(-0.2, 0.4))
a1.plot([0, 3.0*np.cos(r(-25))], [0, 3.0*np.sin(r(-25))], color=GREY, lw=1, ls='--')
a1.text(3.1*np.cos(r(-25)), 3.1*np.sin(r(-25))-0.1, 'оптична ос', color=GREY, fontsize=FS-1, va='top')
th = np.linspace(0, alr, 20); a1.plot(1.6*np.cos(th), 1.6*np.sin(th), color=NAVY, lw=1); a1.text(1.75, 0.13, r'$\alpha$', color=NAVY)
th = np.linspace(0, Om, 20); a1.plot(ks+0.8*np.cos(th), 0.8*np.sin(th), color=NAVY, lw=1); a1.text(ks+0.9, 0.2, r'$\Omega$', color=NAVY)
th = np.linspace(r(-25), alr, 30); a1.plot(1.15*np.cos(th), 1.15*np.sin(th), color=GREY, lw=1)
a1.add_patch(FancyArrowPatch((1.15*np.cos(alr-r(6)), 1.15*np.sin(alr-r(6))), (1.15*np.cos(alr), 1.15*np.sin(alr)), arrowstyle='-|>', mutation_scale=9, color=GREY, lw=1))
a1.text(1.3*np.cos(r(-15)), 1.3*np.sin(r(-15)), r'$\theta$', color=GREY, va='center')
a1.set_xlim(-0.3, 8.2); a1.set_ylim(-1.8, 2.0); a1.set_title('(а) фазов синхронизъм', color=NAVY, fontsize=FS)
# group velocities: vgi projected on the signal direction equals vgs
vs, vi = 4.0, 4.0/np.cos(Om)
arrow(a2, O, (vs, 0), SIG, label=r'$v_{gs}$', off=(0, -0.35))
arrow(a2, O, (vi*np.cos(Om), vi*np.sin(Om)), IDL, label=r'$v_{gi}$', off=(-0.35, 0.35))
a2.plot([vs, vs], [0, vi*np.sin(Om)], color=GREY, lw=1, ls='--')
a2.text(vs+0.15, 0.9, r'$v_{gi}\cos\Omega=v_{gs}$', color=NAVY, fontsize=FS)
a2.set_xlim(-0.3, 7.6); a2.set_ylim(-1.0, 2.6); a2.set_title('(б) групови скорости', color=NAVY, fontsize=FS)
save(fig, 'F2')

# ===== Фиг. F3: ъгъл на синхронизъм срещу λs при няколко α (BBO, 400 nm) =====
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
ls = np.linspace(0.46, 0.78, 160)
cols = [GREY, GOLD, SIG, GREEN, NAVY]
for a, col in zip((0, 2, 3, 3.7, 4.5), cols):
    th = [d(P.theta_pm('BBO', 0.4, l, r(a))) for l in ls]
    a1.plot(ls*1e3, th, color=col, lw=2.4 if a == 3.7 else 1.5, label=f'α = {a:g}°'.replace('.', ','))
a1.set_xlabel('λ$_s$ (nm)'); a1.set_ylabel('θ$_m$ (°)'); a1.legend(frameon=False, fontsize=FS-1, loc='lower right')
a1.set_ylim(27, 34.5)
lsm = np.linspace(0.48, 0.76, 60); mg = [P.magic('BBO', 0.4, l) for l in lsm]
a2.plot(lsm*1e3, [d(x[0]) for x in mg], color=PUMP, lw=2, label='α (напомпване–сигнал)')
a2.plot(lsm*1e3, [d(x[1])/3 for x in mg], color=IDL, lw=2, ls='--', label='Ω/3 (сигнал–допълнителна)')
a2.set_xlabel('λ$_s$ (nm)'); a2.set_ylabel('ъгъл (°)'); a2.legend(frameon=False, fontsize=FS-1, loc='lower center')
a2.set_ylim(0, 5.5); a2.set_title('магически ъгъл', color=NAVY, fontsize=FS)
fig.tight_layout(); save(fig, 'F3')

# ===== Фиг. F4: спектри на усилване (BBO, 400 nm, L = 1 mm, 100 GW/cm²) =====
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.1), gridspec_kw=dict(width_ratios=[1.5, 1]))
ls = np.linspace(0.46, 0.86, 1200); nu = M.c/(ls*1e-6)
for a, col in zip((0, 2.5, 3.7, 4.5), (GREY, GOLD, SIG, NAVY)):
    th = P.theta_pm('BBO', 0.4, 0.6, r(a))
    G = P.gain('BBO', 0.4, ls, th, r(a), 1e-3, 100*GW)
    a1.semilogy(ls*1e3, G, color=col, lw=2.4 if a == 3.7 else 1.5, label=f'α = {a:g}°'.replace('.', ','))
    if a in (0, 3.7):
        tt = np.linspace(-60e-15, 60e-15, 800)
        f = np.linspace(nu.min(), nu.max(), 4000); A = np.sqrt(np.interp(f, nu[::-1], (G-1)[::-1]))
        E = np.array([np.sum(A*np.exp(-2j*np.pi*(f-f.mean())*t)) for t in tt]); I = np.abs(E)**2
        a2.plot(tt*1e15, I/I.max(), color=col, lw=2 if a == 3.7 else 1.4)
a1.set_ylim(1, 1e5); a1.set_xlabel('λ$_s$ (nm)'); a1.set_ylabel('усилване G'); a1.legend(frameon=False, fontsize=FS-1, ncol=2, loc='lower center')
a2.set_xlabel('t (fs)'); a2.set_ylabel('I (отн. ед.)'); a2.set_title('импулс без чирп', color=NAVY, fontsize=FS)
a2.text(8, 0.8, '≈5 fs', color=SIG); a2.text(18, 0.35, '≈40 fs', color=GREY)
fig.tight_layout(); save(fig, 'F4')

# ===== Фиг. F5: магически ъгъл срещу λs при напомпване 400 и 515 nm =====
fig, a1 = plt.subplots(figsize=(5.6, 3.1))
for lp, rng, col in ((0.4, (0.47, 0.76), PUMP), (0.515, (0.6, 1.0), GREEN)):
    l = np.linspace(*rng, 80); mg = np.array([P.magic('BBO', lp, x) for x in l])
    a1.plot(l*1e3, d(mg[:, 0]), color=col, lw=2, label=f'λ$_p$ = {lp*1e3:.0f} nm')
a1.set_xlabel('λ$_s$ (nm)'); a1.set_ylabel('α$_{opt}$ (°, в кристала)'); a1.legend(frameon=False)
a1.set_ylim(0, 4.5)
save(fig, 'F5')

# ===== Фиг. F6: блокова схема на NOPA =====
# directions as in the crystal: the signal continues the seed (horizontal), the pump residual continues the pump
# (down-right), the idler leaves on the pump side, beyond it (Omega > alpha), because k_p = k_s + k_i.
sc = max(1.0, FS/10)                            # keep the text inside the boxes at larger slide fonts
fig, ax = plt.subplots(figsize=(8.4*sc, 3.2*sc)); ax.axis('off'); ax.set_xlim(0, 12.3); ax.set_ylim(0, 4.2)
def box(x, y, w, h, t, col=NAVY):
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec=col, lw=1.5)); ax.text(x+w/2, y+h/2, t, ha='center', va='center', color=col, fontsize=FS-2)
box(0.1, 1.5, 1.9, 0.9, 'Ti:сапфир\n800 nm, 100 fs')
box(2.6, 2.9, 1.9, 0.9, 'ГВХ в BBO\n→ 400 nm', PUMP)
box(2.6, 1.5, 1.9, 0.9, 'бял континуум\n(сапфир, 2 mm)', SIG)
box(4.9, 2.9, 1.6, 0.9, 'линия за\nзакъснение', PUMP)
yS = 1.95                                       # signal (seed) axis
X = np.array([8.55, yS])                        # crossing point in the crystal
ax.add_patch(Polygon([[8.3, 1.35], [8.8, 1.35], [8.95, 2.55], [8.45, 2.55]], fc='#E8EEF8', ec=NAVY, zorder=0))
ax.text(9.05, 2.7, 'BBO, 1 mm, θ ≈ 31°', ha='left', va='bottom', fontsize=FS-2, color=NAVY)
arrow(ax, (2.0, 2.15), (2.6, 3.2), NAVY, lw=1.5); arrow(ax, (2.0, yS), (2.6, yS), NAVY, lw=1.5)
arrow(ax, (4.5, 3.35), (4.9, 3.35), PUMP)
P0 = np.array([6.5, 3.05]); u = (X - P0)/np.linalg.norm(X - P0)          # pump direction (down-right)
arrow(ax, P0, X - 0.05*u, PUMP)
arrow(ax, (4.5, yS), (X[0]-0.05, yS), SIG)
ax.text(5.6, yS+0.12, 'засяване', color=SIG, fontsize=FS-2, ha='center', va='bottom')
ax.text(7.25, 2.25, 'α', color=NAVY, fontsize=FS)                         # angle pump-signal at the crystal
# after the crystal
arrow(ax, X, (10.1, yS), SIG); ax.text(9.45, yS+0.1, 'сигнал', color=SIG, fontsize=FS-2, ha='center', va='bottom')
box(10.1, 1.45, 2.15, 1.0, 'компресор\n(призми или\nогледала с чирп)', SIG)
E1 = X + 1.75*u
arrow(ax, X, E1, PUMP, lw=1.2); ax.text(E1[0]+0.1, E1[1]-0.05, 'остатък от\nнапомпването', color=PUMP, fontsize=FS-2, ha='left', va='top')
ang = np.arctan2(u[1], u[0])*1.6                                        # idler: steeper than the pump (Ω > α)
ui = np.array([np.cos(ang), np.sin(ang)]); E2 = X + 1.45*ui
arrow(ax, X, E2, IDL, ls='--'); ax.text(E2[0]-0.1, E2[1]-0.05, 'допълнителна вълна\n(ъглово диспергирана)', color=IDL, fontsize=FS-2, ha='right', va='top')
save(fig, 'F6')
print('ok')
