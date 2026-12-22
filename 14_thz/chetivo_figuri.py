"""Лекция 14, Терахерцово лъчение. КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F5 в четивото на лекция 14.

Записва ги в fig/. Използва thz14.py.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
import thz14 as T, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import figcomma; figcomma.use()   # decimal comma (locale); comma() below adds the minus sign
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.size': FS, 'axes.formatter.use_locale': True, 'figure.dpi': 150,
                     'axes.spines.top': False, 'axes.spines.right': False})
P, S, I, G, N = '#2A6FDB', '#D9480F', '#7B2CBF', '#2E8B57', '#1B2A41'
COL = {'ZnTe': S, 'GaP': P, 'GaAs': I, 'LN': '#888888'}
def comma(ax):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, p: ('%g' % v).replace('.', ',').replace('-', '−'))
    ax.xaxis.set_major_formatter(f); ax.yaxis.set_major_formatter(f)
def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, 0.9) if fig.legends else None); (OUT == 'fig') and fig.savefig(f'fig/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)

# ===== Фиг. F1: оптично изправяне във времето и по честота =====
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
t = np.linspace(-400, 400, 2000)
for tau, ls in [(100, '-'), (50, '--')]:
    Iq = np.exp(-4*np.log(2)*t**2/tau**2)
    dI = -np.gradient(Iq, t); dI /= np.abs(dI).max()
    ax[0].plot(t, Iq, color=P, ls=ls, lw=1.2)
    ax[0].plot(t, dI, color=G, ls=ls, lw=1.6)
ax[0].set_xlabel('t (fs)'); ax[0].set_ylabel('нормирано')
ax[0].text(-390, 0.85, r'$I(t)$', color=P); ax[0].text(120, -0.8, r'$E_{\mathrm{THz}}\propto-\partial I/\partial t$', color=G)
nu = np.linspace(0, 25, 500)
for tau, ls in [(100, '-'), (50, '--')]:
    W = 2*np.pi*nu*1e12; Sp = W*np.exp(-W**2*(tau*1e-15)**2/(16*np.log(2)))
    nm_ = T.nu_peak_matched(tau); ax[1].plot(nu, Sp/Sp.max(), color=G, ls=ls, label=f'{tau} fs: {nm_:.1f} THz'.replace('.', ','))
ax[1].set_xlabel('ν (THz)'); ax[1].set_ylabel(r'$|E_{\mathrm{THz}}(\nu)|$ (норм.)'); ax[1].legend(frameon=False, fontsize=FS-2, loc='center right', bbox_to_anchor=(1.02, 0.82))
for a in ax: comma(a)
save(fig, 'F1')

# ===== Фиг. F2: групов показател срещу λ и THz показатели =====
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for nm, l0 in [('ZnTe', 0.6), ('GaP', 0.6), ('GaAs', 1.0)]:
    l = np.linspace(l0, 5, 500)
    ax.plot(l, T.n_group(T.NOPT[nm], l), color=COL[nm], lw=1.8, label=f'{nm}: $n_g(\\lambda)$')
    ax.axhline(T.n_thz(nm, 1.0), color=COL[nm], ls='--', lw=1)
    ax.text(4.95, T.n_thz(nm, 1.0)+0.02, f'$n_{{\\mathrm{{THz}}}}$ {nm}, 1 THz', ha='right', va='bottom', color=COL[nm], fontsize=FS-2)
ax.axvspan(2, 4.4, color='#EEF3FA', zorder=0); ax.text(3.2, 2.64, 'OPA 2–4,4 µm', ha='center', fontsize=FS-1, color=N)
for nm, lm in json.load(open('results14.json'))['lam_match_1THz'].items():
    ax.plot(lm, T.n_thz(nm, 1.0), 'o', color=COL[nm], ms=5)
ax.set_ylim(2.6, 4.1); ax.set_xlim(0.6, 5); ax.set_xlabel('λ (µm)'); ax.set_ylabel('показател'); ax.legend(frameon=False, fontsize=FS-2, loc='upper right', bbox_to_anchor=(1, 1.02), ncol=3)
comma(ax); save(fig, 'F2')

# ===== Фиг. F3: дължина на кохерентност срещу ν и спектри при 1 mm =====
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
nu = np.linspace(0.1, 4.5, 600)
cases = [('ZnTe', 0.8, S, '-'), ('GaP', 1.03, P, '-'), ('GaAs', 1.95, I, '-'), ('GaAs', 3.9, I, '--')]
for nm, l, col, ls in cases:
    ax[0].semilogy(nu, T.coh_length(nm, l, nu)*1e3, color=col, ls=ls, label=f'{nm}, {l} µm'.replace('.', ','))
    Sp = T.or_spectrum(nm, l, 100, 1e-3, nu)
    ax[1].plot(nu, Sp/Sp.max(), color=col, ls=ls)
ax[0].set_ylim(0.05, 50); ax[0].set_xlabel('ν (THz)'); ax[0].set_ylabel(r'$l_{\mathrm{c}}$ (mm)')
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=FS-2, loc='upper center', ncol=4)
ax[1].set_xlabel('ν (THz)'); ax[1].set_ylabel(r'$|E_{\mathrm{THz}}(\nu)|^2$, L = 1 mm (норм.)')
ax[1].axvline(5.32, color='#aaa', lw=0.8); ax[1].set_xlim(0, 4.5)
comma(ax[1]); save(fig, 'F3')

# ===== Фиг. F4: ред на многофотонното поглъщане =====
fig, ax = plt.subplots(figsize=(6.6, 2.9))
l = np.linspace(0.7, 4.5, 800)
for (k, Eg), col in zip(T.EG.items(), [S, P, I, '#888888']):
    ax.step(l, T.mpa_order(Eg, l), where='post', color=col, lw=1.8, label=f"{k.replace('GaP (direct)', 'GaP (директна зона)')}, $E_g$ = {Eg} eV".replace('.', ','))
ax.axvspan(2, 4.4, color='#EEF3FA', zorder=0)
ax.set_xlabel('λ на напомпването (µm)'); ax.set_ylabel('ред на поглъщането N'); ax.set_ylim(1, 18 if FS <= 10 else 21)   # място за легендата над кривите
from matplotlib.ticker import MaxNLocator; ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.legend(frameon=False, fontsize=FS-2, loc='upper left', ncol=2); comma(ax); save(fig, 'F4')

# ===== Фиг. F5: двуцветен ток срещу фазата и λ =====
R = json.load(open('results14.json'))['twocolour']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ph = np.array(R['phi']); J8 = np.abs(np.array(R['J']['0.8'])).max()
for lam, col in [('0.8', P), ('1.8', S), ('3.9', I)]:
    ax[0].plot(ph/np.pi, np.array(R['J'][lam])/J8, color=col, label=f'{lam} µm'.replace('.', ','))
ax[0].set_xlabel(r'$\varphi/\pi$'); ax[0].set_ylabel(r'$J_\infty$ (норм. към 0,8 µm)'); ax[0].legend(frameon=False, fontsize=FS-2)
lams = np.array([0.8, 1.2, 1.8, 2.4, 3.0, 3.9]);
Jm = np.array([R['Jmax'][str(L_)] for L_ in lams])   # max over phi (phi ≈ pi/3), same quantity as the left panel and the text
Jm = Jm/Jm[0]
ax[1].plot(lams, Jm, 'o-', color=N, label='модел')
ax[1].plot(lams, lams/0.8, '--', color='#999', label=r'$\propto\lambda$')
ax[1].set_xlabel('λ (µm)'); ax[1].set_ylabel(r'$\max_\varphi|J_\infty|$ (норм.)'); ax[1].legend(frameon=False, fontsize=FS-2)
for a in ax: comma(a)
save(fig, 'F5')
print('ok')
