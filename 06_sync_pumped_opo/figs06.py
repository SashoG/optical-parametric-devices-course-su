# Figures F1-F8 for lecture 06 (python3 figs06.py after calc06.py and sims06.py; works from any directory)
import json, glob, os, sys, numpy as np, matplotlib
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
matplotlib.use('Agg')
import figcomma; figcomma.use()
import matplotlib.pyplot as plt
import os as _os; _os.makedirs('fig', exist_ok=True)
from matplotlib.patches import Rectangle, Arc, FancyArrowPatch, Ellipse
NAVY, PUMP, SIG, IDL, GREY = '#1B2A41', '#2A6FDB', '#D9480F', '#7B2CBF', '#8A8F98'
OUT = os.environ.get('FIGOUT', 'fig'); FS = float(os.environ.get('FIGFS', '10'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'savefig.bbox': 'tight'})
R = json.load(open('results06.json'))
S = {}
for f in glob.glob('sims06_*.json'): S.update(json.load(open(f)))
def save(fig, name):
    if OUT == 'fig': fig.savefig(f'fig/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)

# ---------------- F1: scheme + timing --------------------------------------
fig = plt.figure(figsize=(7.4, 5.0))
ax = fig.add_axes([0, 0.42, 1, 0.58]); ax.set_xlim(0, 10); ax.set_ylim(-1.6, 1.9); ax.axis('off')
def mir(x, y, ang=0, curved=False, c=NAVY, h=0.7):
    d = h/2; ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    ax.plot([x - d*sa, x + d*sa], [y - d*ca, y + d*ca], color=c, lw=3.2, solid_capstyle='round')
# pump laser box
ax.add_patch(Rectangle((0.1, 0.65), 1.9, 0.6, fc=PUMP, ec=NAVY)); ax.text(1.05, 0.95, 'лазер с\nсинхр. модове', ha='center', va='center', color='w', fontsize=FS*0.8)
ax.annotate('', xy=(3.15, 0.95), xytext=(2.0, 0.95), arrowprops=dict(arrowstyle='->', color=PUMP, lw=2))
ax.text(2.5, 1.15, 'f$_{rep}$', color=PUMP, fontsize=FS*0.9, ha='center')
# cavity: M1 (curved, dichroic) - crystal - M2 (curved) ; fold M3 ; OC M4
xM1, xM2 = 3.3, 6.7; y0 = 0.95
mir(xM1, y0, curved=True); mir(xM2, y0, curved=True)
ax.add_patch(Rectangle((4.5, y0 - 0.22), 1.0, 0.44, fc='#E8EDF5', ec=NAVY)); ax.text(5.0, y0 - 0.45, 'PPLN, $L$', ha='center', va='top', fontsize=FS*0.8, color=NAVY)
for k in range(6): ax.plot([4.5 + k/6 + 1/12]*2, [y0 - 0.22, y0 + 0.22], color=GREY, lw=0.6)
ax.plot([xM1, xM2], [y0, y0], color=SIG, lw=1.6)
ax.plot([3.15, 6.7], [y0 + 0.05, y0 + 0.05], color=PUMP, lw=1.6)
ax.annotate('', xy=(8.4, y0 + 0.05), xytext=(6.7, y0 + 0.05), arrowprops=dict(arrowstyle='->', color=IDL, lw=1.6))
ax.text(8.5, y0 + 0.05, 'допълнителна\nвълна', color=IDL, va='center', fontsize=FS*0.8)
# folded arms
ax.plot([xM2, 8.9], [y0, -0.9], color=SIG, lw=1.6); mir(8.95, -0.95, ang=60); ax.text(9.15, -1.05, 'M4 (OC)', fontsize=FS*0.8, color=NAVY)
ax.plot([xM1, 1.4], [y0, -0.9], color=SIG, lw=1.6); mir(1.35, -0.95, ang=-60); ax.text(0.2, -1.3, 'M3 (HR)\nна транслатор', fontsize=FS*0.8, color=NAVY)
ax.annotate('', xy=(9.9, -1.35), xytext=(9.1, -1.15), arrowprops=dict(arrowstyle='->', color=SIG, lw=1.6)); ax.text(9.25, -1.55, 'сигнал', color=SIG, fontsize=FS*0.8)
ax.annotate('', xy=(1.0, -0.4), xytext=(1.7, -1.4), arrowprops=dict(arrowstyle='<->', color=GREY, lw=1))
ax.text(3.3, y0 + 0.5, 'M1', ha='center', fontsize=FS*0.8, color=NAVY); ax.text(6.7, y0 + 0.5, 'M2', ha='center', fontsize=FS*0.8, color=NAVY)
ax.text(5.0, -1.45, r'обиколка $L_{\mathrm{rt}}=c/f_{\mathrm{rep}}$', ha='center', fontsize=FS*0.9, color=NAVY)
ax.text(0.05, 1.75, '(а)', fontsize=FS*1, color=NAVY)
# (b) timing
ax2 = fig.add_axes([0.07, 0.06, 0.9, 0.3])
t = np.linspace(-0.6, 4.6, 4000); Tr = 1.0
for n in range(5):
    ax2.fill_between(t, 0, np.exp(-((t - n*Tr)/0.035)**2), color=PUMP, alpha=0.8, lw=0)
    ax2.plot(t, 0.6*(1 - 0.7*np.exp(-n))*np.exp(-((t - n*Tr - 0.01)/0.05)**2) * (n > 0) - 0*t, color=SIG, lw=1.6)
ax2.set_yticks([]); ax2.set_xticks(range(5)); ax2.set_xticklabels(['0', '$T_{rep}$', '$2T_{rep}$', '$3T_{rep}$', '$4T_{rep}$'])
ax2.spines['left'].set_visible(False); ax2.set_xlabel('време в кристала')
ax2.text(-0.55, 0.85, '(б)', fontsize=FS*1, color=NAVY)
ax2.text(4.15, 0.9, 'напомпване', color=PUMP, fontsize=FS*0.8); ax2.text(4.15, 0.55, 'сигнал', color=SIG, fontsize=FS*0.8)
save(fig, 'F1_scheme')

# ---------------- F2: quantum noise -> OPG -------------------------------
x = np.linspace(0.01, 14, 800)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.semilogy(x, np.sinh(x)**2, color=SIG, lw=2.2, label=r'$\langle n_s\rangle=\sinh^2\Gamma L$')
ax.semilogy(x[x < 2], x[x < 2]**2, '--', color=PUMP, lw=1.4, label=r'$(\Gamma L)^2$ (спонтанно разсейване)')
ax.semilogy(x[x > 1], np.exp(2*x[x > 1])/4, ':', color=NAVY, lw=1.4, label=r'$e^{2\Gamma L}/4$')
ax.axhline(1, color=GREY, lw=0.8); ax.text(0.2, 1.5, '1 фотон на мод', color=GREY, fontsize=FS*0.8)
ax.axhspan(1e8, 1e12, color=SIG, alpha=0.08); ax.text(0.3, 3e9, 'макроскопична OPG\n(~1 µJ от $10^4$ мода)', fontsize=FS*0.8, color=SIG, va='center')
ax.axvline(R['GL_n1'], color=GREY, lw=0.8, ls='--')
ax.set_xlabel(r'$\Gamma L$'); ax.set_ylabel('среден брой фотони на мод'); ax.set_ylim(1e-4, 1e12); ax.set_xlim(0, 14)
ax.legend(frameon=False, fontsize=FS*0.85, loc='lower right')
save(fig, 'F2_quantum')

# ---------------- F3: OPG from noise: spectra and fluctuations ------------
A = np.load('sims06_A.npz'); o = S['opg']
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
lam = A['lam']; m = (lam > 1.35) & (lam < 1.8)
for k, cc in zip(range(3), [SIG, NAVY, PUMP]):
    axs[0].plot(lam[m]*1e3, A[f'10_{k}'][m] + 1.1*k, color=cc, lw=1)
axs[0].set_xlabel('дължина на вълната на сигнала, nm'); axs[0].set_yticks([]); axs[0].set_title('3 импулса (реализации), 10 GW/cm$^2$', fontsize=FS*0.9, color=NAVY)
axs[0].spines['left'].set_visible(False)
ax = axs[1]; I = np.array(o['I_GWcm2'])
ax.semilogy(I, o['eta'], 'o-', color=SIG, ms=4, label=r'$\langle E_s\rangle/E_p$')
ax.set_xlabel('интензивност на напомпването, GW/cm$^2$'); ax.set_ylabel(r'$\langle E_s\rangle/E_p$', color=SIG)
ax2 = ax.twinx(); ax2.plot(I, np.array(o['rel'])*100, 's--', color=NAVY, ms=4); ax2.set_ylabel(r'$\sigma_E/\langle E\rangle$, %', color=NAVY)
ax2.spines['right'].set_visible(True); ax2.spines['top'].set_visible(False); ax2.set_ylim(0, 100)
fig.tight_layout(); save(fig, 'F3_opg')

# ---------------- F4: GVM -------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
for ax, key, lab in ((axs[0], 'curve_ppln', 'MgO:PPLN, $\\lambda_p$ = 1,04 µm, 100 °C'), (axs[1], 'curve_bibo', 'BIBO, $\\lambda_p$ = 415 nm, тип I (y–z)')):
    d = R[key]; x = np.array(d['ls'])*1e3
    ax.plot(x, d['sp'], color=SIG, lw=2, label='сигнал – напомпване'); ax.plot(x, d['ip'], color=IDL, lw=2, label='допълнителна – напомпване')
    ax.axhline(0, color=GREY, lw=0.7); ax.set_xlabel(r'$\lambda_s$, nm'); ax.set_title(lab, fontsize=FS*0.9, color=NAVY)
axs[0].set_ylabel(r'$1/v_{gj}-1/v_{gp}$, fs/mm'); axs[0].legend(frameon=False, fontsize=FS*0.8)
fig.tight_layout(); save(fig, 'F4_gvm')

# ---------------- F5: build-up and pulses --------------------------------
B = np.load('sims06_B.npz')
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
for P, cc in ((0.05, NAVY), (0.1, PUMP), (0.3, SIG)):
    E = B[f'Es_{P}']; axs[0].semilogy(np.arange(1, len(E) + 1), E*0.08*80e6*1e3, color=cc, lw=1.6, label=f'{int(P*1e3)} mW')
axs[0].set_xlabel('номер на обиколката'); axs[0].set_ylabel('изходна мощност на сигнала, mW'); axs[0].legend(frameon=False, fontsize=FS*0.8, title='$P_p$', title_fontsize=FS*0.8)
axs[0].set_ylim(1e-12, 1e3)
t = B['t']*1e15; n = lambda a: np.abs(a)**2/np.max(np.abs(B['Ap_in'])**2)
axs[1].plot(t, n(B['Ap_in']), color=PUMP, lw=1, ls='--', label='напомпване, вход')
axs[1].plot(t, n(B['Ap_out']), color=PUMP, lw=1.8, label='напомпване, изход')
axs[1].plot(t, n(B['As']), color=SIG, lw=1.8, label='сигнал (вътре)')
axs[1].set_xlim(-600, 600); axs[1].set_xlabel('време спрямо напомпването, fs'); axs[1].set_ylabel('интензивност, отн. ед.')
axs[1].legend(frameon=False, fontsize=FS*0.75)
fig.tight_layout(); save(fig, 'F5_buildup')

# ---------------- F6: detuning -------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1), sharex=True)
for key, cc, lab in (('C', NAVY, 'GDD = 0'), ('C2', SIG, 'GDD = 1000 fs$^2$')):
    C = S[key]; dL = np.array(C['dT_fs'])*1e-15*299792458/2*1e6
    P = np.array(C['Pout_mW']); P[P < 1] = 0
    axs[0].plot(dL, P, 'o-', color=cc, ms=3.5, label=lab); axs[1].plot(dL, np.array(C['lam_um'])*1e3, 'o-', color=cc, ms=3.5)
axs[0].set_xlabel(r'$\Delta L$, µm'); axs[0].set_ylabel('мощност на сигнала, mW'); axs[0].legend(frameon=False, fontsize=FS*0.8)
axs[1].set_xlabel(r'$\Delta L$, µm'); axs[1].set_ylabel(r'$\lambda_s$ (център), nm')
fig.tight_layout(); save(fig, 'F6_detuning')

# ---------------- F7: tuning (QPM period) ---------------------------------
from mgoln import qpm_period, idler
xs = np.linspace(1.35, 2.07, 200); Ls = [qpm_period(1.04, x, 100.0) for x in xs]
fig, ax = plt.subplots(figsize=(6.0, 3.3))
ax.plot(Ls, xs, color=SIG, lw=2, label='сигнал'); ax.plot(Ls, [idler(1.04, x) for x in xs], color=IDL, lw=2, label='допълнителна вълна')
ax.set_xlabel(r'период на QPM $\Lambda$, µm (100 °C)'); ax.set_ylabel('дължина на вълната, µm'); ax.legend(frameon=False)
save(fig, 'F7_tuning')

# ---------------- F8: crystal length --------------------------------------
if 'D' in S:
    D = S['D']; L = np.array(D['L_mm'])
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
    axs[0].loglog(L, D['Pth_mW'], 'o-', color=SIG, label='модел (с GVM)'); axs[0].loglog(L, D['Ppw_mW'], 's--', color=GREY, label='без GVM, $\\propto 1/L^2$')
    axs[0].axvline(R['l_sp_mm'], color=NAVY, lw=0.8, ls=':'); axs[0].text(R['l_sp_mm']*1.05, max(D['Pth_mW'])*0.6, '$l_{sp}$', color=NAVY)
    from matplotlib.ticker import FixedLocator, NullLocator
    axs[0].xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 5])); axs[0].xaxis.set_minor_locator(NullLocator())
    axs[0].set_xticklabels(['0,25', '0,5', '1', '2', '5'])
    axs[0].set_xlabel('$L$, mm'); axs[0].set_ylabel('праг (средна мощност), mW'); axs[0].legend(frameon=False, fontsize=FS*0.8)
    D2 = S['D2']; axs[1].plot(L, D2['ts_fs'], 'o-', color=SIG); axs[1].axhline(200, color=PUMP, lw=0.8, ls='--'); axs[1].text(L[0], 210, 'напомпване 200 fs', color=PUMP, fontsize=FS*0.8)
    axs[1].set_ylim(0, 300); axs[1].set_xlabel('$L$, mm'); axs[1].set_ylabel('сигнал, FWHM, fs')
    fig.tight_layout(); save(fig, 'F8_length')
print('ok')
