"""
Render the data figures (fig6-fig11) of the WaveTCN paper from results.json.

fig6  accuracy vs stream length
fig7  ROC AUC vs stream length
fig8  component ablation (dot chart)
fig9  sensitivity to wavelet scales J and depth L
fig10 efficiency (latency + model size)
fig11 confusion matrix (N=128)

Figures fig1-fig5 are drawn by src/make_schematics.py (see docs/FIGURES.md).
Run:  python src/make_figures.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.grid': True, 'grid.alpha': 0.3, 'axes.axisbelow': True})
TEAL, BLUE, AMBER = '#0F766E', '#1E3A8A', '#D97706'
PURPLE, GRAY, GREEN = '#7C3AED', '#6B7280', '#059669'

HERE = os.path.dirname(__file__)
D = json.load(open(os.path.join(HERE, '..', 'results', 'results.json')))
FIG = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)
PL = D['per_length']
L = ['32', '64', '128', '256', '512']


def acc(m): return [PL[n].get(m, {}).get('acc') for n in L]
def met(m, k): return [PL[n].get(m, {}).get(k) for n in L]
def _xy(ys):
    xs = [int(n) for n in L]
    return ([x for x, y in zip(xs, ys) if y is not None],
            [y for y in ys if y is not None])


# fig6 - accuracy vs length
fig, ax = plt.subplots(figsize=(7, 4.6))
series = [('WaveTCN', TEAL, 'o', '-', 2.6), ('1D-CNN', BLUE, 's', '-', 1.6),
          ('LSTM-CNN', PURPLE, '^', '-', 1.6), ('LSTM', GRAY, 'D', '--', 1.4),
          ('SVM', AMBER, 'x', '-', 1.4), ('RF', GREEN, 'P', '--', 1.3)]
for name, c, mk, ls, lw in series:
    xs, ys = _xy(acc(name))
    ax.plot(xs, ys, marker=mk, color=c, ls=ls, lw=lw, ms=7, label=name,
            zorder=5 if name == 'WaveTCN' else 3)
ax.set_xscale('log', base=2); ax.set_xticks([32, 64, 128, 256, 512])
ax.set_xticklabels(['32', '64', '128', '256', '512'])
ax.set_xlabel('Stream length N (inter-packet delays per window)'); ax.set_ylabel('Detection accuracy (%)')
ax.set_ylim(45, 100); ax.legend(ncol=2, fontsize=9, framealpha=0.9)
ax.set_title('Detection accuracy versus stream length', fontsize=11)
plt.tight_layout(); plt.savefig(f'{FIG}/fig6.png', dpi=300); plt.close()

# fig7 - AUC vs length
fig, ax = plt.subplots(figsize=(7, 4.6))
for name, c, mk, ls, lw in series[:4] + [('SVM', AMBER, 'x', '-', 1.4)]:
    xs, ys = _xy(met(name, 'auc'))
    ax.plot(xs, ys, marker=mk, color=c, ls=ls, lw=lw, ms=7, label=name,
            zorder=5 if name == 'WaveTCN' else 3)
ax.set_xscale('log', base=2); ax.set_xticks([32, 64, 128, 256, 512])
ax.set_xticklabels(['32', '64', '128', '256', '512'])
ax.set_xlabel('Stream length N (inter-packet delays per window)'); ax.set_ylabel('ROC AUC (%)')
ax.set_ylim(45, 101); ax.legend(ncol=2, fontsize=9)
ax.set_title('Discriminative power (AUC) versus stream length', fontsize=11)
plt.tight_layout(); plt.savefig(f'{FIG}/fig7.png', dpi=300); plt.close()

# fig8 - ablation as a dot chart. Dots (not bars) because the axis does not
# start at zero; bar lengths on a truncated axis would exaggerate the gaps.
AB = D['ablation']
order = [('full', 'Full WaveTCN'), ('cwt_rf', 'CWT energy + RF (no TCN)'),
         ('no_cwt', 'w/o CWT (raw TCN)'), ('no_se', 'w/o scale attention'),
         ('no_res', 'w/o residual connections')]
labels = [o[1] for o in order]; vals = [AB[o[0]]['acc'] for o in order]
colors = [TEAL] + [GRAY] * 4
fig, ax = plt.subplots(figsize=(7, 3.6))
yp = np.arange(len(labels))[::-1]
ax.scatter(vals, yp, s=90, color=colors, zorder=3)
for yv, v in zip(yp, vals):
    ax.text(v + 0.12, yv, f'{v:.2f}', va='center', fontsize=9)
ax.axvline(AB['full']['acc'], color=TEAL, lw=0.8, ls=':', zorder=1)
ax.set_yticks(yp); ax.set_yticklabels(labels, fontsize=9)
ax.set_xlim(84, 89); ax.set_ylim(-0.6, len(labels) - 0.4)
ax.set_xlabel('Detection accuracy (%) at N = 128 (single training seed)')
ax.set_title('Component ablation', fontsize=11); ax.grid(axis='y', alpha=0)
plt.tight_layout(); plt.savefig(f'{FIG}/fig8.png', dpi=300); plt.close()

# fig9 - J and L sensitivity
fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
Js = [8, 16, 32]; Ja = [AB['J8']['acc'], AB['J16']['acc'], AB['full']['acc']]
axs[0].plot(Js, Ja, '-o', color=TEAL, ms=8, lw=2)
axs[0].set_xticks(Js); axs[0].set_xlabel('Number of wavelet scales J')
axs[0].set_ylabel('Accuracy (%)'); axs[0].set_title('(a) Scale count')
Ls = [2, 3, 4, 6]; La = [AB['L2']['acc'], AB['L3']['acc'], AB['full']['acc'], AB['L6']['acc']]
axs[1].plot(Ls, La, '-s', color=BLUE, ms=8, lw=2)
axs[1].set_xticks(Ls); axs[1].set_xlabel('TCN depth L (dilated blocks)')
axs[1].set_title('(b) Network depth')
for a in axs:
    a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f'{FIG}/fig9.png', dpi=300); plt.close()

# fig10 - latency + params
LAT, PAR = D['latency_ms'], D['params']
models = ['WaveTCN', '1D-CNN', 'LSTM-CNN', 'LSTM']
lat = [LAT[m] for m in models]; par = [PAR[m] / 1000 for m in models]
cols = [TEAL, BLUE, PURPLE, GRAY]
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8))
axs[0].bar(models, lat, color=cols)
axs[0].bar(['WaveTCN'], [LAT['CWT_stage']], bottom=[LAT['WaveTCN']], color=AMBER, label='CWT stage')
for i, v in enumerate(lat):
    axs[0].text(i, v + 0.05, f'{v:.2f}', ha='center', fontsize=8)
axs[0].set_ylabel('Latency per window (ms)'); axs[0].set_title('(a) Inference latency')
axs[0].legend(fontsize=8); axs[0].tick_params(axis='x', rotation=20)
axs[1].bar(models, par, color=cols)
for i, v in enumerate(par):
    axs[1].text(i, v + 2, f'{v:.0f}k', ha='center', fontsize=8)
axs[1].set_ylabel('Trainable parameters (thousands)'); axs[1].set_title('(b) Model size')
axs[1].tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.savefig(f'{FIG}/fig10.png', dpi=300); plt.close()

# fig11 - confusion matrix
cm = np.array(D['cm_wavetcn_128'])
fig, ax = plt.subplots(figsize=(4.6, 4.2))
im = ax.imshow(cm, cmap='Greens')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Overt', 'Covert']); ax.set_yticklabels(['Overt', 'Covert'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
for i in range(2):
    for j in range(2):
        c = 'white' if cm[i, j] > cm.max() / 2 else 'black'
        ax.text(j, i, f'{cm[i, j]}\n({100 * cm[i, j] / cm[i].sum():.1f}%)',
                ha='center', va='center', color=c)
ax.set_title('WaveTCN confusion matrix (N=128)', fontsize=11)
plt.colorbar(im, fraction=0.046); plt.tight_layout()
plt.savefig(f'{FIG}/fig11.png', dpi=300); plt.close()

print('Rendered fig6-fig11 into', FIG)
