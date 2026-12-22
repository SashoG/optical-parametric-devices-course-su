"""Лекция 12, Стабилизация на фазата (CEP). КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F5 в четивото на лекция 12.

Записва ги в fig/.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import opa, cep12 as C, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import figcomma; figcomma.use()   # decimal comma on all tick labels
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '9'))

plt.rcParams.update({'font.size': FS, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.8})
P, S, I, NAVY, GREY = '#2A6FDB', '#D9480F', '#7B2CBF', '#1B2A41', '#8A8F98'
R = json.load(open('results12.json'))
_sub = plt.subplots
def _subplots(*a, figsize=None, **k):   # scale figure with font size (slides: FS = 13)
    return _sub(*a, figsize=tuple(np.array(figsize)*FS/9), **k)
plt.subplots = _subplots
c = C.c

def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', dpi=200, bbox_inches='tight')
    if OUT == 'fig': fig.savefig(f'fig/{name}.pdf', bbox_inches='tight')
    plt.close(fig)

# ===== Фиг. F1: поле от малко цикли и гребен =====
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={'width_ratios': [1.15, 1]})
t = np.linspace(-12, 12, 2000)  # fs
T0 = 0.8e-6/c*1e15
tau = 5.0  # FWHM intensity, fs
env = np.exp(-2*np.log(2)*t**2/tau**2)
for ph, col, lab in ((0, NAVY, r'$\varphi_{CE}=0$'), (np.pi/2, S, r'$\varphi_{CE}=\pi/2$')):
    ax[0].plot(t, env*np.cos(2*np.pi*t/T0 + ph), color=col, lw=1.2, label=lab)
ax[0].plot(t, env, color=GREY, lw=0.8, ls='--'); ax[0].plot(t, -env, color=GREY, lw=0.8, ls='--')
ax[0].set_xlabel('t (fs)'); ax[0].set_ylabel('E(t) (отн. ед.)'); ax[0].legend(frameon=False, loc='upper right', fontsize=FS-1)
ax[0].set_title('(а) импулс 5 fs при 800 nm', fontsize=FS)
# comb
n = np.arange(0, 13)
fr, f0 = 1.0, 0.3
for nn in n:
    ax[1].plot([nn*fr+f0]*2, [0, np.exp(-((nn-8)/3.2)**2)], color=NAVY, lw=1.4)
ax[1].plot([0, 0], [0, 0.6], color=GREY, lw=1, ls=':')
ax[1].annotate('', xy=(f0, 0.55), xytext=(0, 0.55), arrowprops=dict(arrowstyle='<->', color=S))
ax[1].text(f0/2, 0.62, r'$f_0$', color=S, ha='center')
ax[1].annotate('', xy=(5*fr+f0, 0.9), xytext=(4*fr+f0, 0.9), arrowprops=dict(arrowstyle='<->', color=P))
ax[1].text(4.5*fr+f0, 0.97, r'$f_{rep}$', color=P, ha='center')
ax[1].text(9.0, 1.12, r'$f_n=n f_{rep}+f_0$', ha='center', fontsize=FS)
ax[1].set_xlim(-0.5, 13); ax[1].set_ylim(0, 1.25); ax[1].set_yticks([])
ax[1].set_xlabel('честота (отн. ед.)'); ax[1].set_title(r'(б) гребен: $\Delta\varphi_{CE}=2\pi f_0/f_{rep}$', fontsize=FS)
for a in ax: a.spines[['top', 'right']].set_visible(False)
save(fig, 'F1')

# ===== Фиг. F2: пасивна стабилизация: схема и аритметика на отместванията =====
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={'width_ratios': [1.25, 1]})
a = ax[0]; a.set_xlim(0, 10); a.set_ylim(0, 5); a.axis('off')
def box(x, y, w, h, txt, col):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.15', fc=col, ec='none', alpha=0.9))
    a.text(x+w/2, y+h/2, txt, ha='center', va='center', color='white', fontsize=FS-1)
def arr(x1, y1, x2, y2, col, lab=None, dy=0.18):
    a.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, color=col, lw=1.3))
    if lab: a.text((x1+x2)/2, (y1+y2)/2+dy, lab, ha='center', fontsize=FS-1.5, color=col)
box(0.1, 2.0, 1.9, 1.0, 'лазер\n$\\varphi$ (шум)', NAVY)
box(2.7, 3.5, 2.4, 1.0, 'бял\nконтинуум', GREY)
box(6.0, 1.9, 1.6, 1.2, 'OPA\n$\\chi^{(2)}$', NAVY)
arr(2.0, 2.8, 2.8, 3.5, GREY)
arr(5.1, 3.9, 6.2, 3.15, S)
a.text(6.4, 3.75, 'сигнал: $\\varphi$', color=S, fontsize=FS-1.5)
arr(2.0, 2.3, 6.0, 2.2, P, 'напомпване: $\\varphi$', dy=-0.38)
arr(7.6, 2.8, 9.9, 3.5, S, '$\\varphi$')
arr(7.6, 2.2, 9.5, 1.5, I, '')
a.text(9.0, 0.55, 'допълнителна:\n$\\varphi-\\varphi-\\pi/2$\n= const', ha='center', fontsize=FS-1, color=I)
a.set_title('(а) конфигурация A: самостабилизация', fontsize=FS)
b = ax[1]
rows = [('напомпване', P, 1.0), ('сигнал', S, 1.0), ('допълнителна', I, 0.0)]
for k, (lab, col, off) in enumerate(rows):
    y = 2 - k
    for nn in range(0, 9):
        b.plot([nn+off*0.35]*2, [y, y+0.6], color=col, lw=1.3)
    b.text(-0.4, y+0.3, lab, ha='right', va='center', color=col, fontsize=FS-1)
    b.text(9.1, y+0.3, ['$f_0$', '$f_0$', '$f_0-f_0=0$'][k], va='center', color=col, fontsize=FS-1)
b.set_xlim(-3.0, 11.5); b.set_ylim(-0.2, 2.9); b.axis('off')
b.set_title('(б) отместванията на гребените', fontsize=FS)
save(fig, 'F2')

# ===== Фиг. F3: фаза на изходите на OPA срещу интензивността =====
lp, ls = 0.8, 1.3
li = opa.idler(lp, ls); th = opa.bbo_typeI_theta(lp, ls)
args = (opa.n_bbo_eth(lp, th), opa.n_bbo_o(ls), opa.n_bbo_o(li)); deff = opa.bbo_deff_I(th)
Ip0, L = 50e13, 2e-3
sc = np.linspace(0.6, 1.4, 41)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for dkL, ls_ in ((-np.pi, '--'), (0.0, '-'), (np.pi, ':')):
    ph_s, ph_i, eta = [], [], []
    for s_ in sc:
        Y = C.opa_complex(lp, ls, *args, deff, Ip0*s_, Ip0*1e-3, L, dk=dkL/L)
        ph_s.append(np.angle(Y[1])); ph_i.append(np.angle(Y[2]))
        eta.append((C.intensity(Y[1], args[1]) + C.intensity(Y[2], args[2]) - Ip0*1e-3)/(Ip0*s_))
    lab = r'$\Delta kL=%s$' % {-1: r'-\pi', 0: '0', 1: r'+\pi'}[int(round(dkL/np.pi))]
    ax[0].plot(sc, np.unwrap(ph_s) - np.unwrap(ph_s)[20], color=S, ls=ls_, lw=1.3, label='сигнал, ' + lab)
    ax[0].plot(sc, np.unwrap(ph_i) - np.unwrap(ph_i)[20], color=I, ls=ls_, lw=1.0, marker='o' if dkL == 0 else None, ms=2.5, markevery=4)
    ax[1].plot(sc, eta, color=NAVY, ls=ls_, lw=1.2, label=lab)
ax[0].annotate('допълнителна вълна (и трите $\\Delta k$)', xy=(1.2, 0.0), xytext=(1.39, -0.095), ha='right', color=I, fontsize=FS-1.5,
               arrowprops=dict(arrowstyle='-', color=I, lw=0.6))
ax[0].set_xlabel(r'$I_p/I_{p0}$'); ax[0].set_ylabel('изменение на фазата (rad)')
ax[0].legend(frameon=False, fontsize=FS-2); ax[0].set_title('(а) фаза на изхода', fontsize=FS)
ax[1].set_xlabel(r'$I_p/I_{p0}$'); ax[1].set_ylabel(r'$\eta_s+\eta_i$'); ax[1].legend(frameon=False, fontsize=FS-2)
ax[1].set_title('(б) ефективност (насищане)', fontsize=FS)
for a_ in ax: a_.spines[['top', 'right']].set_visible(False)
save(fig, 'F3')

# ===== Фиг. F4: интерферограма f–2f и извличане на фазата =====
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={'width_ratios': [1.3, 1]})
for ph, col in ((0, NAVY), (np.pi/2, S), (np.pi, P)):
    lam, Sp = C.f2f_spectrum(ph, tau=250e-15)
    m = (lam > 0.518) & (lam < 0.542)
    ax[0].plot(lam[m]*1e3, Sp[m], color=col, lw=1.0, label=r'$\varphi_{CE}=%s$' % {0: '0', 1: r'\pi/2', 2: r'\pi'}[int(round(ph/(np.pi/2)))])
ax[0].set_xlabel('λ (nm)'); ax[0].set_ylabel('спектър (отн. ед.)'); ax[0].legend(frameon=False, fontsize=FS-2, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))
ax[0].set_title('(а) интерферограма f–2f, τ = 250 fs', fontsize=FS, pad=16); ax[0].set_ylim(0, 3.6)
rng = np.random.default_rng(5)
true = np.linspace(0, 4*np.pi, 60)
ret = np.array([C.ftsi_phase(*C.f2f_spectrum(ph, tau=250e-15, noise=0.02, rng=rng), tau_guess=250e-15) for ph in true])
ret = -(np.unwrap(ret) - np.unwrap(ret)[0])
ax[1].plot(true, true, color=GREY, lw=0.8)
ax[1].plot(true, ret, 'o', ms=2.5, color=S)
ax[1].set_xlabel(r'зададена $\Delta\varphi_{CE}$ (rad)'); ax[1].set_ylabel('възстановена (rad)')
ax[1].set_title('(б) FTSI, шум 2 %', fontsize=FS, pad=16)
for a_ in ax: a_.spines[['top', 'right']].set_visible(False)
save(fig, 'F4')

# ===== Фиг. F5: стабилност на пътищата и шумов бюджет =====
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
dL = np.linspace(0, 40, 200)
for lp_, col in ((0.4, P), (0.8, NAVY), (1.03, S), (2.0, I)):
    ax[0].plot(dL, 2*np.pi*dL/(lp_*1e3)*1e3, color=col, lw=1.2, label=r'$\lambda_p=$' + figcomma.num(lp_) + ' µm')
ax[0].axhline(100, color=GREY, ls='--', lw=0.8); ax[0].text(1, 110, '100 mrad', color=GREY, fontsize=FS-1.5)
ax[0].set_ylim(0, 500); ax[0].set_xlabel(r'$\delta L$ напомпване–засяване (nm, rms)'); ax[0].set_ylabel(r'$\delta\varphi_{CE,i}$ (mrad)')
ax[0].legend(frameon=False, fontsize=FS-2); ax[0].set_title('(а) изискване към пътищата', fontsize=FS)
B = R['budget']
labs = ['бял\nконтинуум', 'път\n5 nm', 'Kerr\nв OPA', 'общо\n(RSS)']
vals = [B['WLC (0.128 rad/%) x 0.5 %'], B['path 5 nm rms @800'], B['Kerr in OPA x 0.5 %'], B['total_rss']]
ax[1].bar(range(4), np.array(vals)*1e3, color=[GREY, NAVY, P, S])
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs, fontsize=FS-2)
ax[1].set_ylabel('mrad rms'); ax[1].set_title('(б) примерен бюджет на шума', fontsize=FS)
for a_ in ax: a_.spines[['top', 'right']].set_visible(False)
save(fig, 'F5')
print('ok')
