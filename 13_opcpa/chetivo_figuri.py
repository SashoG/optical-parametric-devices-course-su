"""Лекция 13, Усилване на чирповани импулси (OPCPA). КЪМ ЧЕТИВОТО: фигури.
Фигури F1–F7 в четивото на лекция 13.

Пуска се след chetivo_chisla.py и chetivo_skan_opcpa.py. Записва ги в fig/.

Пускане (от папката на лекцията): python chetivo_figuri.py
"""
import os, sys, json, numpy as np, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch
import opcpa13 as O, sim13 as S
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
import figcomma; figcomma.use()   # decimal comma (locale); own formatter _c below also adds the minus sign
NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
GREEN, GOLD = '#2B8A3E', '#B08900'
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})
R = json.load(open('results13.json'))
def _c(x, p):
    s = f'{x:g}'; return s.replace('.', ',').replace('-', '−')
def save(fig, name):
    for a in fig.axes:
        if a.axison:
            if a.get_xscale() == 'linear': a.xaxis.set_major_formatter(FuncFormatter(_c))
            if a.get_yscale() == 'linear': a.yaxis.set_major_formatter(FuncFormatter(_c))
    if OUT == 'fig': fig.savefig(f'fig/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)
ONLY = sys.argv[1:]
def want(n): return not ONLY or n in ONLY

def wl_col(l):  # 0.70..1.00 um -> orange-red ramp for chirp colouring
    x = np.clip((l-0.70)/0.30, 0, 1)
    return plt.cm.plasma(0.15+0.7*x)

def pulse(ax, x0, y0, w, h, chirp=False, col=SIG, n=1):
    t = np.linspace(-1, 1, 600)
    if not chirp:
        env = np.exp(-(t/0.12)**2); f = np.cos(2*np.pi*6*t)*env
        ax.plot(x0+w*t/2, y0+h*f, color=col, lw=1.4)
    else:
        env = np.exp(-(t/0.75)**8); ph = 2*np.pi*(9*t+5*t**2)
        f = np.cos(ph)*env
        pts = np.array([x0-w*t/2, y0+h*f]).T   # mirrored: low frequencies (early t) at the front (right), pulses move right
        for k in range(len(t)-1):
            ax.plot(pts[k:k+2, 0], pts[k:k+2, 1], color=wl_col(1.0-0.3*(k/len(t))), lw=1.3)

def box(ax, x, y, w, h, txt, fc='#EEF3FA', ec=NAVY, fs=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1.2))
    ax.text(x+w/2, y+h/2, txt, ha='center', va='center', color=NAVY, fontsize=fs or FS*0.9)

def arrow(ax, x1, y1, x2, y2, col=NAVY, lw=1.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12, color=col, lw=lw))

# ===== Фиг. F1: CPA и OPCPA =====
if want('F1'):
    K = FS/10   # slides (FS = 13): scale the canvas with the font so that the labels stay inside the boxes
    fig, ax = plt.subplots(figsize=(7.6*K, 3.6*K)); ax.axis('off'); ax.set_xlim(0, 10.4); ax.set_ylim(0, 5.0)
    for row, (y, lab, amp) in enumerate(((3.6, 'CPA', 'лазерен\nусилвател\n(Ti:сапфир)'), (1.0, 'OPCPA', 'OPA\n(BBO, LBO,\nDKDP)'))):
        ax.text(0.0, y+0.95, lab, fontsize=FS*1.1, fontweight='bold', color=NAVY)
        box(ax, 0.0, y-0.4, 1.5, 0.8, 'осцилатор')
        pulse(ax, 2.05, y, 0.6, 0.3)
        box(ax, 2.6, y-0.4, 1.5, 0.8, 'стречер\n(+GDD)')
        pulse(ax, 4.75, y, 1.0, 0.3, chirp=True)
        box(ax, 5.4, y-0.55, 1.6, 1.1, amp, fc='#FFF4E6' if row else '#EEF3FA')
        pulse(ax, 7.65, y, 1.0, 0.45, chirp=True)
        box(ax, 8.3, y-0.4, 1.5, 0.8, 'компресор\n(−GDD)')
        pulse(ax, 10.15, y, 0.5, 0.55)
        for x1, x2 in ((1.5, 1.72), (4.1, 4.2), (7.0, 7.1), (9.8, 9.88)):
            arrow(ax, x1, y, x2, y)
    # pump for OPCPA
    ax.add_patch(Polygon([[5.9, 0.0], [6.5, 0.0], [6.2, 0.42]], closed=True, fc=PUMP, ec=PUMP))
    ax.text(6.65, 0.08, 'напомпване (ps/ns, синхронизирано)', color=PUMP, fontsize=FS*0.85)
    ax.text(5.4, 2.55, 'напомпване: непрекъснато\nили ns (енергия се натрупва)', color=GREY, fontsize=FS*0.8)
    ax.text(5.15, 4.55, 'топлина, ASE, стесняване на лентата', color=GREY, fontsize=FS*0.8)
    ax.text(5.15, 1.95, 'без натрупване: топлина ≈ 0, усилване само по време на напомпването', color=GREY, fontsize=FS*0.8)
    save(fig, 'F1')

# ===== Фиг. F2: чирп =====
if want('F2'):
    K = (FS/10)**0.5   # slides: a slightly larger canvas, so that titles and labels do not collide
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6*K, 3.0*K), gridspec_kw=dict(width_ratios=[1.1, 1]))
    # (a) stretched Gaussian, 10 fs -> ~300 fs, coloured by instantaneous wavelength
    tau0 = 10e-15; phi2 = R['phi2_10fs_to_0.3ps_fs2']*1e-30
    nu0 = O.c/0.8e-6; w0 = 2*np.pi*nu0
    t = np.linspace(-450e-15, 450e-15, 6000)
    taus = O.tau_stretched(tau0, phi2)
    env = np.exp(-2*np.log(2)*(t/taus)**2)
    # instantaneous frequency ω(t) ≈ ω0 + t/φ2 (силен чирп); за илюстрация носещата е намалена 25 пъти
    winst = (t/phi2); ph = (w0/25)*t + 0.5*t**2/phi2/25
    f = env*np.cos(ph)
    lam_inst = 2*np.pi*O.c/(w0+winst)*1e6
    for k in range(0, len(t)-1, 3):
        a1.plot(t[k:k+4]*1e15, f[k:k+4], color=wl_col(np.clip(lam_inst[k], 0.7, 1.0)), lw=1.0)
    a1.plot(t*1e15, env, color=NAVY, lw=0.8, ls='--')
    a1.set_xlabel('време t (fs)'); a1.set_yticks([]); a1.set_title('(а) положителен чирп: дългите вълни отпред' if FS <= 10 else '(а) положителен чирп:\nдългите вълни отпред', fontsize=FS*0.9, color=NAVY)
    a1.text(-430, -1.57, f'10 fs → {taus*1e15:.0f} fs при φ₂ = {phi2*1e30:.0f} fs²\n(носещата е разредена за яснота)', fontsize=FS*0.75, color=GREY)
    a1.set_ylim(-1.65, 1.1)
    # (b) τ vs φ2
    p2 = np.logspace(1, 8, 400)*1e-30
    for t0, col in ((5e-15, SIG), (10e-15, IDL), (30e-15, PUMP)):
        a2.loglog(p2*1e30, O.tau_stretched(t0, p2)*1e12, color=col, label=f'τ₀ = {t0*1e15:.0f} fs')
    a2.axvspan(1e2, 3e4, color='#EEF3FA'); a2.axvspan(1e6, 1e8, color='#FFF4E6')
    a2.set_ylim(3e-3, 1e7)   # място за надписите над кривите
    a2.text(1.3e2, 6e6, 'стъкло,\nчирповани\nогледала', fontsize=FS*0.72, color=NAVY, va='top')
    a2.text(1.3e6, 6e6, 'решетки\n(Öffner,\nMartinez)', fontsize=FS*0.72, color=NAVY, va='top')
    a2.axhline(1, color=GREY, lw=0.6, ls=':'); a2.axhline(1e3, color=GREY, lw=0.6, ls=':')
    a2.text(12, 1.25, '1 ps', fontsize=FS*0.7, color=GREY); a2.text(12, 1.25e3, '1 ns', fontsize=FS*0.7, color=GREY)
    a2.set_xlabel('GDD φ₂ (fs²)'); a2.set_ylabel('продължителност (ps)'); a2.legend(frameon=False, fontsize=FS*0.72, loc='lower right', bbox_to_anchor=(1.0, 0.02))
    a2.set_title('(б) разтягане с GDD', fontsize=FS*0.9, color=NAVY)
    fig.tight_layout(); save(fig, 'F2')

# ===== Фиг. F3: неколинеарен синхронизъм =====
if want('F3'):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    lam = np.linspace(0.65, 1.15, 201)
    for a, col in ((0.0, GREY), (1.5, GOLD), (2.5, SIG), (3.5, IDL)):
        th = [np.degrees(O.pm_angle('BBO', 0.515, l, np.radians(a), 0.2, 0.8)) for l in lam]
        a1.plot(lam*1e3, th, color=col, lw=1.6 if a == 2.5 else 1.1, label=f'α = {a:g}°'.replace('.', ','))
    a1.set_xlabel('λs (nm)'); a1.set_ylabel('θ (°)'); a1.legend(frameon=False, fontsize=FS*0.75)
    a1.set_title('(а) BBO, тип I, λp = 515 nm', fontsize=FS*0.9, color=NAVY)
    lam = np.linspace(0.62, 1.20, 581)
    nc = R['nc']
    for key, cr, lp, L, col, lab in (('BBO_0.515', 'BBO', 0.515, 2e-3, SIG, 'BBO, α = 2,5°, 2 mm'),
                                     ('LBO_0.515', 'LBO', 0.515, 4e-3, PUMP, 'LBO, α = 1,4°, 4 mm')):
        d = nc[key]; G = O.gain_spectrum(cr, lp, lam, np.radians(d['angle']), np.radians(d['alpha']), 50e13, L)
        a2.semilogy(lam*1e3, G, color=col, label=lab)
        Gc = O.gain_spectrum(cr, lp, lam, np.radians(d['angle_coll']), 0.0, 50e13, L)
        a2.semilogy(lam*1e3, Gc, color=col, ls=':', lw=1.0)
    a2.set_ylim(1, 1e7); a2.set_xlabel('λs (nm)'); a2.set_ylabel('усилване G')
    a2.plot([], [], color=GREY, ls=':', lw=1.0, label='колинеарно (α = 0)')
    a2.legend(frameon=False, fontsize=FS*0.72, loc='upper right')
    a2.set_title('(б) 50 GW/cm², λp = 515 nm', fontsize=FS*0.9, color=NAVY)
    fig.tight_layout(); save(fig, 'F3')

# ===== Фиг. F4: времеви прозорец на усилване =====
if want('F4'):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    t = np.linspace(-1.2, 1.2, 1201)   # t/τp
    G0L = R['G0L_G1e+06']
    for shape, ls_ in (('gauss', '-'), ('flat', '--')):
        Ip = S.pump_t(t, 1.0, shape)
        G = O.gain(G0L*np.sqrt(Ip), 0, 1.0)
        a1.plot(t, Ip, color=PUMP, ls=ls_, lw=1.2)
        a1.plot(t, G/G.max(), color=SIG, ls=ls_, lw=1.6)
    a1.annotate('', xy=(-R['tauG_over_taup_G1e+06_exact']/2, 0.5), xytext=(R['tauG_over_taup_G1e+06_exact']/2, 0.5),
                arrowprops=dict(arrowstyle='<->', color=NAVY, lw=0.8))
    a1.text(0, 0.55, f"τG ≈ {R['tauG_over_taup_G1e+06_exact']:.2f} τp".replace('.', ','), ha='center', fontsize=FS*0.8, color=NAVY)
    a1.text(0.62, 0.86, 'Ip(t)', color=PUMP, fontsize=FS*0.85); a1.text(0.05, 0.15, 'G(t)/G0', color=SIG, fontsize=FS*0.85)
    a1.set_xlabel('t / τp'); a1.set_ylabel('нормирано'); a1.set_title('(а) G0 = 10⁶; плътно: гаусово, пунктир: плоско', fontsize=FS*0.85, color=NAVY)
    # (b) small-signal output spectra for different seed durations, Gaussian pump
    for T, col in ((0.3e-12, SIG), (0.6e-12, GOLD), (1.0e-12, IDL), (1.6e-12, GREY)):
        r = S.run(shape='gauss', Tseed=T, Is0=1e2, L=2.0e-3, nz=3, N=641)
        lamn = O.c/r['nu']*1e9; s = r['s'][-1]
        a2.plot(lamn, s/s.max(), color=col, label=f'Tseed/τp = {T*1e12:.1f}'.replace('.', ','))
    r = S.run(shape='gauss', Tseed=0.6e-12, Is0=1e2, L=1e-6, nz=2)
    a2.fill_between(O.c/r['nu']*1e9, r['Is']/r['Is'].max(), color='#DCE6F5', zorder=0, label='засяване')
    a2.set_xlim(660, 1060); a2.set_xlabel('λs (nm)'); a2.set_ylabel('нормиран спектър')
    a2.legend(frameon=False, fontsize=FS*0.7, loc='upper right'); a2.set_title('(б) малък сигнал, BBO 2 mm', fontsize=FS*0.85, color=NAVY)
    fig.tight_layout(); save(fig, 'F4')

# ===== Фиг. F5: модел по времеви отрези, насищане =====
if want('F5'):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    rr = {}
    for shape, ls_ in (('gauss', '-'), ('flat', '--')):
        r = S.run(shape=shape, L=3.0e-3, nz=61); rr[shape] = r
        a1.plot(r['zs']*1e3, r['eff']*100, color=SIG, ls=ls_, label='гаусово' if shape == 'gauss' else 'плоско (свръхгаус)')
        Ep = np.trapezoid(r['p'], r['t'], axis=1)/np.trapezoid(r['Ip'], r['t'])
        a1.plot(r['zs']*1e3, (1-Ep)*100, color=PUMP, ls=ls_, lw=0.9)
    a1.set_xlabel('L (mm)'); a1.set_ylabel('%'); a1.legend(frameon=False, fontsize=FS*0.72, loc='upper left')
    a1.text(0.05, 8, 'изчерпване\nна напомпването', color=PUMP, fontsize=FS*0.72)
    a1.text(2.35, 22, 'η = ΔEs/Ep', color=SIG, fontsize=FS*0.8)
    a1.set_title('(а) BBO, 515 nm, 50 GW/cm², 1 ps', fontsize=FS*0.85, color=NAVY)
    r = rr['gauss']; k = int(np.argmax(r['eff'])); t = r['t']*1e12
    a2.plot(t, r['Ip']/r['Ip'].max(), color=PUMP, lw=1.0, label='напомпване, вход')
    a2.plot(t, r['p'][k]/r['Ip'].max(), color=PUMP, ls='--', lw=1.0, label=f'напомпване, L = {r["zs"][k]*1e3:.1f} mm'.replace('.', ','))
    a2.plot(t, r['s'][k]/r['Ip'].max(), color=SIG, lw=1.5, label='сигнал (λs ↔ t)')
    a2.plot(t, r['i'][k]/r['Ip'].max(), color=IDL, lw=1.0, label='допълнителна вълна')
    a2.set_xlabel('t (ps)'); a2.set_ylabel('I / Ip,max'); a2.legend(frameon=False, fontsize=FS*0.66, loc='upper right')
    a2.set_xlim(-1.3, 1.3); a2.set_ylim(0, 1.75); a2.set_yticks([0, 0.5, 1])
    ax3 = a2.secondary_xaxis('top', functions=(lambda x: x, lambda x: x))
    tk = np.array([-0.3, 0, 0.3]); ax3.set_xticks(tk)
    ax3.set_xticklabels([f'{O.c/(S.nu0+x*1e-12/(2*np.pi*r["phi2"]))*1e9:.0f}' for x in tk], fontsize=FS*0.7)
    ax3.set_xlabel('λs (nm)', fontsize=FS*0.75)
    a2.set_title('(б) гаусово напомпване, оптимум', fontsize=FS*0.85, color=NAVY, pad=4, y=1.2)
    fig.tight_layout(); save(fig, 'F5')

# ===== Фиг. F6: схема на контраста =====
if want('F6'):
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    t = np.concatenate([-np.logspace(4, -3, 3000), np.logspace(-3, 4, 3000)])   # ps
    main = np.exp(-4*np.log(2)*(t/0.02)**2)
    sg = lambda T, m=8: np.exp(-np.log(2)*np.abs(2*t/T)**m)
    floor = 1e-12
    ax.plot(t, np.maximum(main, 1e-8*sg(6000)) + floor, color=GREY, lw=1.0, label='CPA с лазерен усилвател: ASE (ns пиедестал)')
    ax.plot(t, np.maximum(main, 3e-7*sg(2000)) + floor, color=PUMP, lw=1.0, ls='--', label='OPCPA, ns напомпване: суперфлуоресценция ~ ns')
    ax.plot(t, np.maximum(main, 3e-9*sg(1.0)) + floor, color=SIG, lw=1.5, label='OPCPA, ps напомпване: суперфлуоресценция само ~1 ps')
    ax.set_yscale('log'); ax.set_xscale('symlog', linthresh=1)
    ax.set_ylim(1e-12, 1e5); ax.set_xlim(-1e4, 1e4); ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax.set_xticks([-1e4, -1e3, -1e2, -10, -1, 0, 1, 10, 1e2, 1e3, 1e4])
    ax.set_xticklabels(['−10 ns', '−1 ns', '−100', '−10', '−1', '0', '1', '10', '100', '1 ns', '10 ns'], fontsize=FS*0.75)
    ax.set_xlabel('време спрямо главния импулс (ps; логаритмично от двете страни)'); ax.set_ylabel('нормирана интензивност')
    ax.legend(frameon=False, fontsize=FS*0.72, loc='upper left'); ax.text(1.5e3, 3e-11, 'схематично', color=GREY, fontsize=FS*0.75)
    save(fig, 'F6')

# ===== Фиг. F7: карта на постиженията =====
if want('F7'):
    # (λ-регион, пикова мощност [W], средна мощност [W], етикет) — по данните, събрани в Dubietis & Matijošius (2023)
    D = [('NIR', 0.94*2.7e-3/5.5e-15, 2.7, '5,5 fs, 1 kHz'), ('NIR', 0.94*11.3e-3/12.1e-15, 11.3, '12 fs, 1 kHz'),
         ('NIR', 0.94*30e-3/15e-15, 30, '15 fs, 30 mJ'), ('NIR', 160e9, 10.8, '7,2 fs, 6 kHz'),
         ('NIR', 5.5e12, 53, '8,8 fs, 5,5 TW'), ('NIR', 4.4e12, 4.4e12*8.3e-15/0.94*100, '8,3 fs, 100 Hz'),
         ('NIR', 0.94*22e-6/5e-15, 22, '5 fs, 1 MHz'), ('NIR', 20e9, 22.5, '100 kHz'),
         ('NIR', 0.94*0.88e-3/20e-15, 88.6, '88,6 W, 100 kHz'), ('NIR', 0.94*3.5e-6/30e-15, 11.4, '3,25 MHz'),
         ('NIR', 5e12, 0.42, 'LBO, 5 TW, 10 Hz'),
         ('SWIR', 0.94*2.7e-3/30e-15, 27, '2,1 µm, 10 kHz'), ('SWIR', 0.94*1.06e-3/100e-15, 106, '1,75 µm, 100 kHz'),
         ('SWIR', 0.94*0.43e-3/51e-15, 43, '1,55 µm'), ('SWIR', 2.3e12, 1.0, '1,7 µm, 2,3 TW'),
         ('MIR', 0.94*131e-6/97e-15, 21, '3,25 µm'), ('MIR', 0.94*2.7e-3/125e-15, 27, '3 µm, 27 W')]
    cols = {'NIR': SIG, 'SWIR': GOLD, 'MIR': IDL}
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for reg in cols:
        x = [d[2] for d in D if d[0] == reg]; y = [d[1] for d in D if d[0] == reg]
        ax.loglog(x, y, 'o', color=cols[reg], ms=6, label={'NIR': '≈ 0,8 µm', 'SWIR': '1,4–2,1 µm', 'MIR': '3–3,3 µm'}[reg])
    off = {'100 kHz': (-42, -3), '3 µm, 27 W': (-12, -12), '1,55 µm': (6, -4), '5 fs, 1 MHz': (5, -9)}
    for d in D:
        ax.annotate(d[3], (d[2], d[1]), xytext=off.get(d[3], (4, 3)), textcoords='offset points', fontsize=FS*0.62, color=NAVY)
    ax.set_xlabel('средна мощност (W)'); ax.set_ylabel('пикова мощност (W)')
    ax.set_xlim(0.2, 400); ax.set_ylim(5e7, 3e13); ax.legend(frameon=False, fontsize=FS*0.75, loc='lower right')
    save(fig, 'F7')
