"""Draw the explanatory figures fig1-fig5 with code (no generative-AI imagery).

fig1  end-to-end detection framework
fig2  threat model and additive signal model (right panel from the generator)
fig3  raw streams vs Morlet scalograms (real benchmark data)
fig4  WaveTCN architecture
fig5  dilated causal receptive field

Run:  python src/make_schematics.py   (writes figures/fig1.png ... fig5.png)
"""
import os, sys, math
import numpy as np
import pywt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures')
DATA = os.path.join(HERE, '..', 'data')
os.makedirs(FIG, exist_ok=True)

TEAL, BLUE, AMBER = '#0F766E', '#1E3A8A', '#D97706'
GRAY, LIGHT, INK, RED, GREEN = '#6B7280', '#E5E7EB', '#111827', '#B91C1C', '#047857'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
MU, DEL = 0.664, 0.332


def gen_with_periods(N, seed=42, n=4000):
    """Mirror of experiments.gen_dataset that also returns each stream's period."""
    rng = np.random.default_rng(seed)
    half = n // 2; A = 0.8 * DEL; JIT = DEL; extra = A / math.sqrt(2.0)
    y = np.zeros(n, dtype=np.int64); y[half:] = 1
    X = rng.gamma(4.0, MU / 4.0, size=(n, N)); t = np.arange(N); per = np.zeros(n, int)
    for i in range(n):
        base = rng.normal(0, JIT, size=N)
        if y[i] == 1:
            p = rng.choice([10, 14, 18]); ph = rng.uniform(0, 2 * math.pi); per[i] = p
            mod = A * np.sin(2 * math.pi * t / p + ph) + base
        else:
            mod = rng.normal(0, extra, size=N) + base
        X[i] = np.abs(X[i] + mod)
    perm = rng.permutation(n)
    return X[perm], y[perm], per[perm]


def box(ax, x, y, w, h, text, fc='white', ec=INK, fs=9, lw=1.2, weight='normal',
        color=INK, rounding=0.02, ha='center'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.004,rounding_size={rounding}',
                                fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == 'center' else x + 0.01
    ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=fs, color=color,
            weight=weight, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.4, style='-|>', ms=12, ls='-'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------------------
# fig3: real streams and scalograms
# ---------------------------------------------------------------------------
def fig3():
    N = 256
    X, y, per = gen_with_periods(N)
    shipped = np.load(os.path.join(DATA, 'wavetcn_N256.npz'))['X']
    assert np.array_equal(X, shipped), 'generator mirror does not match shipped data'
    mu, sd = X.mean(), X.std()
    scales = np.geomspace(1, N / 2, 32)
    cf = pywt.central_frequency('morl')
    band = (cf * 10, cf * 18)                     # scales of the encoding periods

    def cwt(x):
        c, _ = pywt.cwt((x - mu) / sd, scales, 'morl')
        return c
    ib = int(np.where(y == 0)[0][0])
    ic = int(np.where((y == 1) & (per == 14))[0][0])
    Sb, Sc = np.log1p(np.abs(cwt(X[ib]))), np.log1p(np.abs(cwt(X[ic])))
    Eb = np.mean([(cwt(x) ** 2).mean(1) for x in X[y == 0]], 0)
    Ec = np.mean([(cwt(x) ** 2).mean(1) for x in X[y == 1]], 0)

    fig = plt.figure(figsize=(12, 5.6))
    gs = GridSpec(2, 5, figure=fig, width_ratios=[1.05, 1.2, 0.045, 0.28, 1.0], wspace=0.3, hspace=0.42)
    t = np.arange(N)
    for r, (idx, lab, col) in enumerate([(ib, '(a) Benign stream', BLUE),
                                         (ic, '(b) Covert stream (period 14)', RED)]):
        ax = fig.add_subplot(gs[r, 0])
        ax.plot(t, X[idx], color=col, lw=0.8)
        ax.set_title(lab, fontsize=10, loc='left')
        ax.set_ylabel('IPD (s)'); ax.set_ylim(0, 2.6)
        if r == 1:
            ax.set_xlabel('Sample index n')
        ax.text(0.98, 0.93, f'mean {X[idx].mean():.2f} s, sd {X[idx].std():.2f} s',
                transform=ax.transAxes, ha='right', va='top', fontsize=8, color=GRAY)
    vmax = max(Sb.max(), Sc.max()); sc_axes = []
    for r, (S, lab) in enumerate([(Sb, '(c) Scalogram of (a)'), (Sc, '(d) Scalogram of (b)')]):
        ax = fig.add_subplot(gs[r, 1]); sc_axes.append(ax)
        im = ax.pcolormesh(t, scales, S, shading='nearest', cmap='magma', vmin=0, vmax=vmax)
        ax.set_yscale('log'); ax.set_ylabel('Scale a')
        ax.axhline(band[0], color='white', ls='--', lw=0.9); ax.axhline(band[1], color='white', ls='--', lw=0.9)
        ax.set_title(lab, fontsize=10, loc='left')
        if r == 1:
            ax.set_xlabel('Sample index n')
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 2]))
    cb.set_label('log(1 + |W|)', fontsize=8)
    ax = fig.add_subplot(gs[:, 4])
    ax.axvspan(band[0], band[1], color=AMBER, alpha=0.15, lw=0)
    ax.plot(scales, Eb, color=BLUE, lw=2, label='Benign (2000 streams)')
    ax.plot(scales, Ec, color=RED, lw=2, label='Covert (2000 streams)')
    ax.set_xscale('log'); ax.set_xlabel('Scale a'); ax.set_ylabel('Mean wavelet energy')
    ax.set_title('(e) Energy per scale', fontsize=10, loc='left')
    ax.text(band[1] * 1.25, ax.get_ylim()[1] * 0.97, 'shaded: scales of the\nencoding periods\n(10 to 18 samples)',
            ha='left', va='top', fontsize=8, color=AMBER)
    ax.legend(fontsize=8, loc='lower center', frameon=False)
    fig.savefig(os.path.join(FIG, 'fig3.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    print('fig3: ratio covert/benign at encoding scales up to', round(float((Ec / Eb).max()), 2))


# ---------------------------------------------------------------------------
# fig2: threat model (left) and additive signal model from the generator (right)
# ---------------------------------------------------------------------------
def fig2():
    fig = plt.figure(figsize=(12, 4.8))
    gs = GridSpec(4, 2, figure=fig, width_ratios=[1.0, 1.15], hspace=0.55, wspace=0.12)
    ax = fig.add_subplot(gs[:, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.01, 0.20), 0.40, 0.64, boxstyle='round,pad=0.01,rounding_size=0.03',
                                fc='#F3F4F6', ec=GRAY, lw=1))
    ax.text(0.21, 0.79, 'Protected network', ha='center', fontsize=9, color=GRAY, weight='bold')
    box(ax, 0.035, 0.47, 0.35, 0.20, 'Compromised sender\nencodes hidden bits\nin packet timing',
        fc='white', ec=RED, fs=8.3)
    box(ax, 0.62, 0.47, 0.36, 0.20, 'External receiver\ndecodes bits from\ninter-packet delays',
        fc='white', ec=RED, fs=8.3)
    ax.plot([0.50, 0.50], [0.13, 0.90], ls='--', color=TEAL, lw=1.6)
    ax.text(0.50, 0.935, 'Passive on-path detector', ha='center', fontsize=9, color=TEAL, weight='bold')
    ax.text(0.50, 0.035, 'observes timestamps only;\ndoes not delay or drop traffic', ha='center',
            fontsize=8, color=TEAL)
    arrow(ax, 0.385, 0.57, 0.618, 0.57, color=INK, lw=1.6)
    for xk in [0.405, 0.425, 0.455, 0.53, 0.545, 0.585]:
        ax.add_patch(Rectangle((xk - 0.005, 0.59), 0.010, 0.04, fc=BLUE, ec='none'))
    ax.text(0.50, 0.715, 'overt packets\n(encrypted payload)', ha='center', fontsize=7.8, color=BLUE, bbox=dict(fc='white', ec='none', pad=1.5))
    ax.text(0.21, 0.31, 'covert timing matches the\nmean and variance of\nbenign timing',
            ha='center', fontsize=7.8, color=INK)
    ax.set_title('(a) Threat model', fontsize=10, loc='left')

    N = 128; rng = np.random.default_rng(3); t = np.arange(N)
    b = rng.gamma(4.0, MU / 4.0, size=N)
    s = 0.8 * DEL * np.sin(2 * math.pi * t / 14 + 0.7)
    w = rng.normal(0, DEL, size=N)
    x = np.abs(b + s + w)
    rows = [(b, 'b[n]  benign baseline (Gamma)', BLUE), (s, 's[n]  covert modulation', AMBER),
            (w, 'w[n]  masking jitter', GRAY), (x, 'x[n] = |b + s + w|  observed delays', INK)]
    for r, (sig, lab, col) in enumerate(rows):
        a = fig.add_subplot(gs[r, 1])
        a.plot(t, sig, color=col, lw=1.4 if r == 1 else 0.9)
        a.set_xlim(0, N - 1); a.set_yticks([]); a.text(0.0, 1.06, lab, transform=a.transAxes, fontsize=9, color=col)
        if r < 3:
            a.set_xticklabels([])
        else:
            a.set_xlabel('Sample index n')
        if r == 0:
            a.set_title('(b) Additive signal model of a covert stream, Eq. (1)', fontsize=10, loc='left', pad=16)
    fig.savefig(os.path.join(FIG, 'fig2.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    print('fig2 done')


# ---------------------------------------------------------------------------
# fig5: dilated causal receptive field
# ---------------------------------------------------------------------------
def fig5():
    n_in = 32; dil = [1, 2, 4, 8]; k = 3; gap = 1.6
    fig, ax = plt.subplots(figsize=(11, 5.2)); ax.axis('off')
    levels = len(dil) + 1
    top = n_in - 1
    active = [set() for _ in range(levels)]; active[levels - 1] = {top}
    for lv in range(levels - 1, 0, -1):
        d = dil[lv - 1]
        for j in active[lv]:
            for m in range(k):
                if j - m * d >= 0:
                    active[lv - 1].add(j - m * d)
    for lv in range(1, levels):
        d = dil[lv - 1]
        for j in active[lv]:
            for m in range(k):
                if j - m * d >= 0:
                    ax.plot([j, j - m * d], [lv * gap - 0.3, (lv - 1) * gap + 0.3], color=AMBER, lw=1.1, zorder=1)
    for lv in range(levels):
        for j in range(n_in):
            on = j in active[lv]
            ax.add_patch(Circle((j, lv * gap), 0.3, fc=(AMBER if on else 'white'),
                                ec=(AMBER if on else GRAY), lw=1, zorder=2))
        lab = 'Input x[n]' if lv == 0 else f'Block {lv}, dilation d = {dil[lv - 1]}'
        ax.text(-1.0, lv * gap, lab, ha='right', va='center', fontsize=10)
    span = sorted(active[0]); r = span[-1] - span[0] + 1
    ax.annotate('', xy=(span[0] - 0.4, -1.0), xytext=(span[-1] + 0.4, -1.0),
                arrowprops=dict(arrowstyle='<->', color=TEAL, lw=1.4))
    ax.text((span[0] + span[-1]) / 2, -1.55, f'receptive field of the top node: {r} input steps',
            ha='center', va='top', fontsize=10, color=TEAL)
    ax.text((span[0] + span[-1]) / 2, -2.5, 'one causal convolution (k = 3) per block is drawn; '
            'with two per block, Eq. (5) gives R = 61', ha='center', va='top', fontsize=9, color=GRAY)
    ax.text(top, (levels - 1) * gap + 0.65, 'output', ha='center', fontsize=9.5)
    ax.annotate('', xy=(n_in + 1.6, -0.0), xytext=(n_in + 0.4, 0.0),
                arrowprops=dict(arrowstyle='-|>', color=GRAY, lw=1.2))
    ax.text(n_in + 1.0, 0.45, 'time', ha='center', fontsize=9, color=GRAY)
    ax.set_xlim(-12, n_in + 2.2); ax.set_ylim(-3.1, (levels - 1) * gap + 1.0); ax.set_aspect('equal')
    fig.savefig(os.path.join(FIG, 'fig5.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    print('fig5: drawn receptive field =', r)


# ---------------------------------------------------------------------------
# fig1: end-to-end framework
# ---------------------------------------------------------------------------
def fig1():
    fig, ax = plt.subplots(figsize=(13, 3.8)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    Y, H = 0.10, 0.62
    xs = [0.005, 0.205, 0.405, 0.605, 0.835]; W = [0.17, 0.17, 0.17, 0.2, 0.16]
    titles = ['1. Timing capture', '2. Preprocessing', '3. Wavelet transform', '4. WaveTCN', '5. Decision']
    for x, w, tt in zip(xs, W, titles):
        ax.add_patch(FancyBboxPatch((x, Y), w, H, boxstyle='round,pad=0.004,rounding_size=0.02',
                                    fc='white', ec=INK, lw=1.2))
        ax.text(x + w / 2, Y + H - 0.075, tt, ha='center', fontsize=10, weight='bold', color=INK)
    # 1: packet ticks and one inter-packet delay
    x0 = xs[0] + 0.015; ticks = [0.0, 0.022, 0.05, 0.063, 0.098, 0.115, 0.14]
    ax.plot([x0, x0 + 0.145], [0.47, 0.47], color=GRAY, lw=1)
    for tk in ticks:
        ax.plot([x0 + tk, x0 + tk], [0.47, 0.55], color=BLUE, lw=2)
    ax.annotate('', xy=(x0 + ticks[2], 0.42), xytext=(x0 + ticks[1], 0.42),
                arrowprops=dict(arrowstyle='<->', color=AMBER, lw=1))
    ax.text(x0 + 0.036, 0.345, 'IPD x[n]', fontsize=8.5, color=AMBER, ha='center')
    ax.text(xs[0] + W[0] / 2, 0.17, 'timestamps on a\nmonitored link', ha='center', fontsize=8, color=GRAY)
    # 2: preprocessing
    ax.text(xs[1] + W[1] / 2, 0.39, 'per-flow windows\nof N delays\n\nstandardize with\ntraining mean and sd',
            ha='center', va='center', fontsize=8.5, color=INK, linespacing=1.3)
    # 3: scalogram thumbnail computed from a real covert stream
    X, y, per = gen_with_periods(128)
    mu, sd = X.mean(), X.std(); scales = np.geomspace(1, 64, 32)
    idx = int(np.where((y == 1) & (per == 10))[0][0])
    c, _ = pywt.cwt((X[idx] - mu) / sd, scales, 'morl')
    inset = ax.inset_axes([0.43, 0.30, 0.12, 0.30])
    inset.imshow(np.log1p(np.abs(c)), aspect='auto', cmap='magma', origin='lower')
    inset.set_xticks([]); inset.set_yticks([])
    inset.set_xlabel('time', fontsize=7, labelpad=1); inset.set_ylabel('scale', fontsize=7, labelpad=1)
    ax.text(xs[2] + W[2] / 2, 0.135, 'Morlet CWT, J = 32 scales', ha='center', fontsize=8, color=GRAY)
    # 4: network summary
    ax.text(xs[3] + W[3] / 2, 0.39, 'scale-attention gate\n↓\n4 dilated residual TCN blocks\n↓\n'
            'dual pooling + dense head', ha='center', va='center', fontsize=8.5, color=INK, linespacing=1.2)
    # 5: decision
    box(ax, xs[4] + 0.015, 0.42, W[4] - 0.03, 0.12, 'Overt (benign)', fc='#ECFDF5', ec=GREEN, fs=8.5, color=GREEN)
    box(ax, xs[4] + 0.015, 0.22, W[4] - 0.03, 0.12, 'Covert (CTC)', fc='#FEF2F2', ec=RED, fs=8.5, color=RED)
    for i in range(4):
        arrow(ax, xs[i] + W[i] + 0.004, Y + H / 2, xs[i + 1] - 0.004, Y + H / 2, lw=1.6)
    ax.plot([xs[0], xs[4] + W[4]], [0.84, 0.84], color=TEAL, lw=1)
    for xx in (xs[0], xs[4] + W[4]):
        ax.plot([xx, xx], [0.80, 0.84], color=TEAL, lw=1)
    ax.text(0.5, 0.88, 'passive, window-based detector that can run inline as security middleware',
            ha='center', fontsize=9, color=TEAL)
    fig.savefig(os.path.join(FIG, 'fig1.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    print('fig1 done')


def fig4():
    fig, ax = plt.subplots(figsize=(14, 7.0)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    yc = 0.52                                         # centre line of the main path
    ty = 0.90                                         # row of panel titles
    # (a) input tensor
    for j in range(8):
        ax.add_patch(Rectangle((0.015 + j * 0.004, yc - 0.10 + j * 0.008), 0.065, 0.15,
                               fc=plt.cm.magma(0.25 + j * 0.08), ec='white', lw=0.5))
    ax.text(0.06, ty, '(a) CWT tensor', ha='center', fontsize=9.5, weight='bold')
    ax.text(0.06, yc - 0.17, 'J × N\n(32 × N)', ha='center', fontsize=8.5, color=GRAY)
    # (b) scale-attention gate: branch above the main path, multiply node on it
    mx = 0.215
    ax.plot(mx, yc, 'o', ms=17, mfc='white', mec=AMBER, mew=1.6, zorder=3)
    ax.text(mx, yc, '×', ha='center', va='center', fontsize=12, color=AMBER, zorder=4)
    arrow(ax, 0.11, yc, mx - 0.017, yc)
    gx = [0.115, 0.185, 0.255]; gw, gy, gh = 0.062, 0.66, 0.10
    for i, g in enumerate(['avg pool\nover time', 'FC 32→8\nReLU', 'FC 8→32\nsigmoid']):
        box(ax, gx[i], gy, gw, gh, g, fc='#FFFBEB', ec=AMBER, fs=7.8)
        if i < 2:
            arrow(ax, gx[i] + gw, gy + gh / 2, gx[i + 1], gy + gh / 2, color=AMBER, lw=1.1, ms=8)
    ax.plot([0.13, 0.13], [yc, gy], color=AMBER, lw=1.1)                     # tap of the input
    arrow(ax, 0.13, gy - 0.02, 0.13, gy, color=AMBER, lw=1.1, ms=8)
    ax.add_patch(FancyArrowPatch((gx[2] + gw / 2, gy), (mx + 0.008, yc + 0.015), arrowstyle='-|>',
                                 mutation_scale=9, color=AMBER, lw=1.1, connectionstyle='arc3,rad=-0.2'))
    ax.text(0.21, ty, '(b) Scale-attention gate', ha='center', fontsize=9.5, weight='bold')
    ax.text(0.21, ty - 0.045, 'reweights the J scale channels', ha='center', fontsize=8, color=AMBER)
    # (c) TCN backbone
    bx = [0.30 + i * 0.095 for i in range(4)]; bw = 0.078
    arrow(ax, mx + 0.017, yc, bx[0], yc)
    for i, x in enumerate(bx):
        box(ax, x, yc - 0.065, bw, 0.13, f'TCN block {i + 1}\nd = {2 ** i}', fc='#ECFDF5', ec=TEAL, fs=8.5)
        if i < 3:
            arrow(ax, x + bw, yc, bx[i + 1], yc)
    cxm = (bx[0] + bx[3] + bw) / 2
    ax.text(cxm, ty, '(c) Dilated residual TCN backbone', ha='center', fontsize=9.5, weight='bold')
    ax.text(cxm, ty - 0.045, 'C = 32 channels; receptive field R = 61 steps, Eq. (5)', ha='center',
            fontsize=8, color=TEAL)
    ax.text(cxm, yc - 0.105, 'C × N', ha='center', fontsize=8.5, color=GRAY)
    # (d) dual pooling
    px = 0.69; pw = 0.08
    arrow(ax, bx[3] + bw, yc, px, yc)
    box(ax, px, yc + 0.012, pw, 0.055, 'global avg pool', fc='#EFF6FF', ec=BLUE, fs=7.6)
    box(ax, px, yc - 0.067, pw, 0.055, 'global max pool', fc='#EFF6FF', ec=BLUE, fs=7.6)
    ax.text(px + pw / 2, ty, '(d) Dual pooling', ha='center', fontsize=9.5, weight='bold')
    ax.text(px + pw / 2, yc - 0.15, 'concatenate\n→ 2C = 64', ha='center', fontsize=8, color=BLUE)
    # (e) classifier head
    hx = 0.825; hw = 0.09
    arrow(ax, px + pw, yc, hx, yc)
    box(ax, hx, yc - 0.06, hw, 0.12, 'FC 64, ReLU\ndropout 0.3\nFC 2, softmax', fc='#EFF6FF', ec=BLUE, fs=7.8)
    ax.text(hx + hw / 2, ty, '(e) Classifier head', ha='center', fontsize=9.5, weight='bold')
    arrow(ax, hx + hw, yc + 0.02, 0.94, yc + 0.06, lw=1.1, ms=9)
    arrow(ax, hx + hw, yc - 0.02, 0.94, yc - 0.06, lw=1.1, ms=9)
    ax.text(0.945, yc + 0.06, 'Overt', va='center', fontsize=9, color=GREEN, weight='bold')
    ax.text(0.945, yc - 0.06, 'Covert', va='center', fontsize=9, color=RED, weight='bold')
    # zoom-in of one TCN block
    zx, zy, zw, zh = 0.10, 0.02, 0.72, 0.29
    ax.add_patch(FancyBboxPatch((zx, zy), zw, zh, boxstyle='round,pad=0.004,rounding_size=0.02',
                                fc='#F9FAFB', ec=TEAL, lw=1, ls='--'))
    ax.plot([bx[1], zx + 0.01], [yc - 0.065, zy + zh], color=TEAL, lw=0.8, ls=':')
    ax.plot([bx[1] + bw, zx + zw - 0.01], [yc - 0.065, zy + zh], color=TEAL, lw=0.8, ls=':')
    ax.text(zx + 0.012, zy + zh - 0.035, 'Inside one TCN block (dilation d)', fontsize=9, weight='bold', color=TEAL)
    steps = ['causal conv\nk = 3, dilation d', 'batch\nnorm', 'ReLU', 'dropout\n0.2',
             'causal conv\nk = 3, dilation d', 'batch\nnorm', 'ReLU', 'dropout\n0.2']
    sw = [0.085, 0.048, 0.04, 0.05, 0.085, 0.048, 0.04, 0.05]; gap = 0.012
    ys, rh = zy + 0.125, 0.08
    in_x = zx + 0.02                                   # block input point
    ax.add_patch(Circle((in_x, ys + rh / 2), 0.004, fc=INK, ec=INK))
    sx = in_x + 0.012
    arrow(ax, in_x, ys + rh / 2, sx, ys + rh / 2, lw=1, ms=7)
    for i, (st, w) in enumerate(zip(steps, sw)):
        box(ax, sx, ys, w, rh, st, fc=('#ECFDF5' if 'conv' in st else 'white'), ec=TEAL, fs=7.3)
        if i < len(steps) - 1:
            arrow(ax, sx + w, ys + rh / 2, sx + w + gap, ys + rh / 2, lw=1, ms=7)
        sx += w + gap
    plus_x = sx + 0.012
    ax.plot(plus_x, ys + rh / 2, 'o', ms=15, mfc='white', mec=INK, mew=1.2, zorder=3)
    ax.text(plus_x, ys + rh / 2, '+', ha='center', va='center', fontsize=11, zorder=4)
    arrow(ax, sx - gap, ys + rh / 2, plus_x - 0.014, ys + rh / 2, lw=1, ms=7)
    box(ax, plus_x + 0.03, ys, 0.04, rh, 'ReLU', fc='white', ec=TEAL, fs=7.3)
    arrow(ax, plus_x + 0.014, ys + rh / 2, plus_x + 0.03, ys + rh / 2, lw=1, ms=7)
    low = zy + 0.045
    ax.plot([in_x, in_x, plus_x], [ys + rh / 2, low, low], color=GRAY, lw=1.2)
    arrow(ax, plus_x, low, plus_x, ys + rh / 2 - 0.016, color=GRAY, lw=1.2, ms=8)
    ax.text((in_x + plus_x) / 2, low + 0.012, 'residual connection: identity, or 1 × 1 conv when the channel count changes',
            ha='center', va='bottom', fontsize=7.8, color=GRAY)
    fig.savefig(os.path.join(FIG, 'fig4.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    print('fig4 done')


if __name__ == '__main__':
    which = sys.argv[1:] or ['1', '2', '3', '4', '5']
    for w in which:
        {'1': fig1, '2': fig2, '3': fig3, '4': fig4, '5': fig5}[w]()
