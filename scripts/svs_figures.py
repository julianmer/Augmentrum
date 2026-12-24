####################################################################################################
#                                          svs_figures.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-09-23                                                                              #
#                                                                                                  #
# Purpose: The figures of the single-voxel augmentation ablation (svs_ablation.py): the paper's,   #
#          from the augmentation screen, the fitting tools and the in-vivo fits, and the earlier   #
#          ones.                                                                                   #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import argparse
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import svs_ablation as S


#***********#
#   style   #
#***********#
INK = '#333333'                  # phantom_ablation.py's line colour
ACCENT = '#1f8a93'               # Augmentrum, the one thing in colour
ACCENT_LIGHT = '#8fc4c9'         # the same teal, lighter: fewer training subjects
INK_LIGHT = '#999999'
MID = '#7a7a7a'
REF = '#a6a6a6'                  # every reference level
REF_TEXT = '#666666'
TOTALS = ('tNAA', 'tCr', 'tCho', 'Glx', 'mI')
LABELS = {'mI': 'mIns', 'sI': 'sIns'}
TOOLS = {'fsl_default': 'FSL-MRS', 'fsl_pb': 'FSL-MRS PB', 'lcmodel': 'LCModel',
         'osprey': 'Osprey'}
NAMES = {'none': 'No augmentation', 'coil_sampling': 'Coil sampling',
         'average_sampling': 'Transient sampling', 'sampling': 'Coil + transient sampling',
         'line_broadening': 'Line broadening', 'frequency_shift': 'Frequency shift',
         'phase_shift': 'Phase shift', 'macromolecules': 'Macromolecules',
         'residual_water': 'Residual water', 'baseline': 'Baseline',
         'artificial_peaks': 'Artificial peaks', 'eddy_current': 'Eddy currents',
         'spurious_echoes': 'Spurious echoes', 'noise': 'Noise', 'all': 'All'}


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 8, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.titlesize': 9, 'axes.linewidth': 0.8, 'axes.edgecolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.6,
        'lines.markersize': 4.5, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    return plt


def grid(ax, axis='both'):
    ax.grid(True, axis=axis, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


SMALL_WORDS = {'a', 'an', 'the', 'and', 'but', 'or', 'nor', 'for', 'so', 'yet', 'as', 'at', 'by',
               'in', 'of', 'off', 'on', 'per', 'to', 'up', 'via', 'vs'}
LOWER_WORDS = {'ppm', 'min', 'mm', 'ms', 'px', 'deg', 'xy', 'xz', 'yz'}
WORDS = re.compile(r"(\$[^$]*\$|\[[^\]]*\])|(?<![^\W_])[^\W\d_]+(?:['’][^\W\d_]+)*")


def title(text):
    """*text* in title case: every word capitalised but the small ones inside it, single letters,
    unit symbols, words that carry a capital already, and what stands in brackets or in maths."""
    def word(match):
        w = match.group()
        first = not any(c.isalnum() for c in text[:match.start()])
        if (match.group(1) or w != w.lower() or w in LOWER_WORDS
                or len(w) == 1 and w not in SMALL_WORDS
                or w in SMALL_WORDS and not first):
            return w
        return w[0].upper() + w[1:]
    return WORDS.sub(word, text)


def title_case(fig):
    """Every text of *fig* in title case, the tick labels that are words included."""
    from matplotlib.axis import Axis
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter, FuncFormatter
    for text in fig.findobj(Text):
        text.set_text(title(text.get_text()))
    for axis in fig.findobj(Axis):
        named = axis.get_major_formatter()
        if isinstance(named, (FixedFormatter, FuncFormatter)):
            axis.set_major_formatter(FuncFormatter(lambda x, pos, f=named: title(str(f(x, pos)))))


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    title_case(fig)
    fig.savefig(os.path.join(out, f'{name}.png'), dpi=200, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(out, f'{name}.pdf'), dpi=600, bbox_inches='tight', facecolor='white')
    print(os.path.join(out, f'{name}.png'))


def label(name):
    return LABELS.get(name, name)


def subjects(n):
    return f'{n} subject' + ('' if n == 1 else 's')


def num(x, digits=2):
    """A number for figure text: no negative zero, a typographic minus."""
    text = f'{x + 0.0:.{digits}f}'
    return '0.' + '0' * digits if float(text) == 0 else text.replace('-', '−')


def end_labels(ax, items, x, gap):
    """Direct labels (y, text, colour) in one column at *x*, nudged apart where they meet."""
    items = sorted(items)
    placed = []
    for y, _, _ in items:
        placed.append(y if not placed or y - placed[-1] >= gap else placed[-1] + gap)
    for (_, text, color), yl in zip(items, placed):
        ax.text(x, yl, text, va='center', ha='left', fontsize=7.5, color=color, clip_on=False)


def mean_se(values):
    v = np.asarray(values, float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


#**************************************************************************************************#
#                                           Class Results                                          #
#**************************************************************************************************#
#                                                                                                  #
# An experiment's runs, a test set, and the tools' fits of it.                                     #
#                                                                                                  #
#**************************************************************************************************#
class Results:
    """An experiment's runs, a test set, and the tools' fits of it."""

    def __init__(self, args):
        self.args = args
        self.ts = S.TestSet(args.testset) if args.testset else None
        self._pred = {}

    def run_dir(self, cond, n, fold=0, seed=0):
        return os.path.join(self.args.exp, 'runs',
                            f'{cond}__n{n}__f{fold}__{self.args.variant}__s{seed}')

    def runs(self):
        """(condition, n, fold, seed) of every finished run."""
        out = []
        for path in glob.glob(os.path.join(self.args.exp, 'runs', '*', 'result.json')):
            with open(path) as f:
                c = json.load(f)['config']
            if c['variant'] == self.args.variant and not c['dropout'] and not c['weight_decay']:
                out.append((c['condition'], c['n_subjects'], c['fold'], c['seed']))
        return out

    def net(self, cond, n, fold=0, seed=0):
        """A network's test-set concentrations (computed from its checkpoint)."""
        key = (cond, n, fold, seed)
        if key not in self._pred:
            import torch
            _, _, net = S.load_run(self.run_dir(*key), self.args.weights, 'cpu')
            self._pred[key] = self.ts.predict(net, torch.device('cpu'))[:, :len(self.ts.names)]
        return self._pred[key]

    def tool(self, method):
        z = np.load(os.path.join(self.args.bench, f'{self.ts.name}_{method}.npz'))
        if str(z['testset_hash']) != self.ts.hash:
            raise ValueError(f'{method} was fitted on another version of {self.ts.name}')
        order = [list(map(str, z['names'])).index(n) for n in self.ts.names]
        return np.asarray(z['con'], float)[:, order]

    def on_scale(self, pred):
        """(truth, estimate): macromolecules zeroed, the estimate at each spectrum's scale."""
        mm = [i for i, nm in enumerate(self.ts.names) if nm in S.MM_NAMES]
        y, y_hat = self.ts.concentrations.copy(), np.asarray(pred, float).copy()
        y[:, mm] = 0
        y_hat[:, mm] = 0
        return y, S.optimal_scale(y, y_hat) * y_hat

    def spectrum_mosae(self, pred):
        y, y_hat = self.on_scale(pred)
        metab = [i for i, nm in enumerate(self.ts.names) if nm not in S.MM_NAMES]
        return np.abs(y - y_hat)[:, metab].mean(1)

    def metric(self, pred, metric):
        m = S.concentration_metrics(pred, self.ts.concentrations, self.ts.names)
        return m['mosae'] if metric == 'mosae' else m['ccc_mean']

    def complete(self, conditions, ns):
        """The (fold, seed) pairs that every (condition, n) cell has finished."""
        done = self.runs()
        keys = None
        for c in conditions:
            for n in ns:
                k = {(f, s) for cc, nn, f, s in done if cc == c and nn == n}
                keys = k if keys is None else keys & k
        return sorted(keys or [])


#*************#
#   figures   #
#*************#
def against_subjects(R, conditions, metric, ylabel, name, tools=True):
    """A metric against the number of in-vivo training subjects, one line per condition."""
    plt = style()
    ns = list(range(1, 9))
    keys = R.complete(list(conditions), ns)
    if not keys:
        print(f'{name}: no (fold, seed) has every cell yet')
        return
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ends = []
    for cond, (color, marker, text) in conditions.items():
        stats = [mean_se([R.metric(R.net(cond, n, *k), metric) for k in keys]) for n in ns]
        mean, se = np.array(stats).T
        if len(keys) > 1:
            ax.fill_between(ns, mean - se, mean + se, color=color, alpha=0.15, lw=0)
        ax.plot(ns, mean, '-', marker=marker, color=color, zorder=3, mfc=color, mec=color)
        ends.append((mean[-1], text, INK))
    if tools:
        for method, text in (TOOLS if tools is True else tools).items():
            if os.path.isfile(os.path.join(R.args.bench, f'{R.ts.name}_{method}.npz')):
                y = R.metric(R.tool(method), metric)
                ax.hlines(y, 0.6, 8.15, color=REF, lw=0.9, zorder=1)
                ends.append((y, text, REF_TEXT))
    lo, hi = ax.get_ylim()
    end_labels(ax, ends, 8.3, 0.045 * (hi - lo))
    ax.set_xlim(0.6, 8.2)
    ax.set_xticks(ns)
    ax.set_xlabel('In vivo training subjects')
    ax.set_ylabel(ylabel)
    top = ax.secondary_xaxis('top', functions=(lambda n: 12.5 * n, lambda p: p / 12.5))
    top.set_xticks([25, 50, 75, 100])
    top.set_xlabel('Share of the training data (%)', fontsize=8)
    top.tick_params(labelsize=7.5)
    grid(ax, 'y')
    save(fig, R.args.out, name)
    plt.close(fig)


def fig_scaling(R):
    """MOSAE and the mean CCC against the training subjects, without and with Augmentrum."""
    conds = {'none': (INK, 'o', 'No augmentation'), 'all': (ACCENT, 'o', 'Augmentrum')}
    against_subjects(R, conds, 'mosae', 'MOSAE', 'fig_scaling')
    against_subjects(R, conds, 'ccc', "Lin's CCC (mean over metabolites)", 'fig_scaling_ccc')


def fig_samplers(R):
    against_subjects(R, {'none': (INK, 'o', 'No augmentation'),
                         'coil_sampling': (MID, 's', 'Coil sampling'),
                         'average_sampling': (MID, '^', 'Transient sampling'),
                         'sampling': (ACCENT, 'o', 'Coil + transient')},
                     'mosae', 'MOSAE', 'fig_samplers', tools=False)


def fig_modules(R):
    """The change in MOSAE of every condition against no augmentation, paired by fold and seed."""
    from matplotlib.lines import Line2D
    plt = style()
    groups = [('Samplers', ['coil_sampling', 'average_sampling', 'sampling']),
              ('Modules', list(S.MODULES)), ('Combined', ['all'])]
    deltas = {}
    for _, members in groups:
        for m in members:
            deltas[m] = {}
            for n in (1, 8):
                keys = R.complete(['none', m], [n])
                if keys:
                    d = [100 * (R.metric(R.net(m, n, *k), 'mosae')
                                - R.metric(R.net('none', n, *k), 'mosae'))
                         / R.metric(R.net('none', n, *k), 'mosae') for k in keys]
                    deltas[m][n] = (*mean_se(d), len(d))
    fig, ax = plt.subplots(figsize=(4.6, 0.9 + 0.23 * sum(len(g) + 1 for _, g in groups)))
    ypos, y = {}, 0.0
    for head, members in groups:
        ax.text(0.0, y, head, transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontsize=7.5, color=REF_TEXT, style='italic')
        y += 1.0
        for m in members:
            ypos[m], y = y, y + 1.0
        y += 0.3
    ax.axvline(0, color=REF, lw=0.9, zorder=1)
    for m, by_n in deltas.items():
        color = ACCENT if m == 'all' else INK
        for n, (mean, se, k) in by_n.items():
            yy = ypos[m] + (-0.16 if n == 1 else 0.16)
            if k > 1:
                ax.errorbar(mean, yy, xerr=se, color=color, lw=0.8, capsize=0, zorder=2)
            ax.plot(mean, yy, 'o', color=color, mfc='white' if n == 1 else color, mew=1.0, ms=4.5,
                    zorder=3)
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels([NAMES[m] for m in ypos])
    ax.set_ylim(y - 0.5, -0.8)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Change in MOSAE against no augmentation (%)')
    handles = [Line2D([], [], ls='none', marker='o', ms=4.5, color=INK, mfc='white', mew=1.0,
                      label='1 subject (12.5 %)'),
               Line2D([], [], ls='none', marker='o', ms=4.5, color=INK, label='8 subjects (100 %)')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2,
              handletextpad=0.2, columnspacing=1.6, borderaxespad=0.3)
    grid(ax, 'x')
    save(fig, R.args.out, 'fig_modules')
    plt.close(fig)


def methods(R, n):
    """(name, concentrations, colour) of the networks at *n* subjects and the main tools."""
    out = [('No augmentation', R.net('none', n), INK), ('Augmentrum', R.net('all', n), ACCENT)]
    return out + [(TOOLS[m], R.tool(m), INK) for m in ('fsl_default', 'lcmodel')]


def regression(true, est):
    """The OoD paper's est = alpha true + beta, R^2, sigma (RMSE of est - true), and Lin's CCC."""
    alpha, beta = np.polyfit(true, est, 1)
    return dict(alpha=alpha, beta=beta, r2=np.corrcoef(true, est)[0, 1] ** 2,
                sigma=np.sqrt(np.mean((est - true) ** 2)), ccc=S.lin_ccc(est, true))


def fig_bias(R):
    """Estimated against true totals on the MOSAE scale, with the regression numbers."""
    plt = style()
    meths = methods(R, R.args.n)
    fig, axes = plt.subplots(len(TOTALS), len(meths), figsize=(7.0, 1.62 * len(TOTALS) + 0.4),
                             sharex='row', sharey='row')
    for c, (name, con, color) in enumerate(meths):
        y, y_hat = R.on_scale(con)
        tt, tp = S.totals(y, R.ts.names), S.totals(y_hat, R.ts.names)
        for r, met in enumerate(TOTALS):
            ax = axes[r, c]
            lo, hi = np.percentile(tt[met], [0.5, 99.5])
            lim = (lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
            s = regression(tt[met], tp[met])
            ax.plot(lim, lim, color=REF, lw=0.9, zorder=1)
            ax.scatter(tt[met], tp[met], s=2, color=color, alpha=0.25, lw=0, rasterized=True,
                       zorder=2)
            ax.plot(lim, [s['alpha'] * lim[0] + s['beta'], s['alpha'] * lim[1] + s['beta']],
                    color=color, lw=1.3, zorder=3)
            ax.text(0.04, 0.97, f"α {num(s['alpha'])}   β {num(s['beta'])}\n"
                                f"R² {num(s['r2'])}   σ {num(s['sigma'])}\nCCC {num(s['ccc'])}",
                    transform=ax.transAxes, ha='left', va='top', fontsize=6.3, linespacing=1.25)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect('equal')
            ax.locator_params(nbins=4)
            ax.tick_params(labelsize=7)
            grid(ax)
            if r == 0:
                ax.set_title(name if name in TOOLS.values() else f'{name}\n{subjects(R.args.n)}',
                             fontsize=8.5, pad=5)
            if c == 0:
                ax.set_ylabel(f'Estimated {label(met)}', fontsize=8)
            if r == len(TOTALS) - 1:
                ax.set_xlabel('True', fontsize=8)
    fig.tight_layout(h_pad=0.9, w_pad=0.5)
    save(fig, R.args.out, f'fig_bias_n{R.args.n}')
    plt.close(fig)


def series(R):
    return [('FSL-MRS', R.tool('fsl_default'), REF_TEXT, 's', 'white'),
            ('LCModel', R.tool('lcmodel'), REF_TEXT, 'D', 'white'),
            ('No augmentation', R.net('none', R.args.n), INK, 'o', INK),
            ('Augmentrum', R.net('all', R.args.n), ACCENT, 'o', ACCENT)]


def fig_metabolites(R):
    """Lin's CCC per metabolite and method; the networks at --n subjects."""
    from matplotlib.lines import Line2D
    plt = style()
    ts = R.ts
    order = [i for i in np.argsort(-ts.concentrations.mean(0)) if ts.names[i] not in S.MM_NAMES]
    ser = series(R)
    fig, ax = plt.subplots(figsize=(4.4, 0.2 * len(order) + 0.9))
    for (name, con, color, marker, face), dy in zip(ser, np.linspace(-0.24, 0.24, len(ser))):
        y, y_hat = R.on_scale(con)
        ax.plot([S.lin_ccc(y_hat[:, i], y[:, i]) for i in order], np.arange(len(order)) + dy,
                ls='none', marker=marker, ms=3.8, color=color, mfc=face, mew=0.9, zorder=3)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([label(ts.names[i]) for i in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(-0.1, 1.02)
    ax.axvline(0, color=REF, lw=0.8, zorder=1)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel("Lin's CCC, estimated against true")
    ax.text(1.0, 1.0, f'Networks: {subjects(R.args.n)}; metabolites by mean concentration',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color=REF_TEXT)
    grid(ax, 'x')
    handles = [Line2D([], [], ls='none', marker=m, ms=3.8, color=c, mfc=f, mew=0.9, label=n)
               for n, _, c, m, f in ser]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.45, 1.04), ncol=4,
              handletextpad=0.1, columnspacing=1.2, borderaxespad=0.0)
    save(fig, R.args.out, f'fig_metabolites_n{R.args.n}')
    plt.close(fig)


def binned(R, x, xlabel, name, bins=6):
    """Mean MOSAE per spectrum (± SE) in equal-count bins of *x*, one line per method."""
    plt = style()
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, bins - 1)
    centres = np.array([np.median(x[idx == b]) for b in range(bins)])
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ends = []
    for text, con, color, marker, face in series(R):
        err = R.spectrum_mosae(con)
        stats = np.array([mean_se(err[idx == b]) for b in range(bins)])
        ax.errorbar(centres, stats[:, 0], yerr=stats[:, 1], color=color, lw=1.2, capsize=0,
                    marker=marker, ms=4, mfc=face, mew=0.9, zorder=3)
        ends.append((stats[-1, 0], text, REF_TEXT if color == REF_TEXT else INK))
    lo, hi = ax.get_ylim()
    end_labels(ax, ends, centres[-1] + 0.04 * (centres[-1] - centres[0]), 0.05 * (hi - lo))
    ax.set_xlabel(xlabel)
    ax.set_ylabel('MOSAE per spectrum')
    ax.text(0.0, 1.02, f'Networks: {subjects(R.args.n)}; {bins} equal-count bins, mean ± SE',
            transform=ax.transAxes, ha='left', va='bottom', fontsize=7, color=REF_TEXT)
    grid(ax, 'y')
    save(fig, R.args.out, f'{name}_n{R.args.n}')
    plt.close(fig)


def fig_snr(R):
    binned(R, np.asarray(R.ts.snr, float), 'SNR (NAA)', 'fig_snr')


def fig_linewidth(R):
    """MOSAE against the NAA linewidth (FWHM of the simulated NAA singlet, Hz)."""
    ts = R.ts
    i = ts.names.index('NAA')
    gamma = ts.params['gamma'][:, i]
    sigma = np.asarray(ts.params['sigma']).reshape(len(gamma), -1)[:, 0]
    t = np.arange(8192) / 4000.0
    f = np.fft.fftshift(np.fft.fftfreq(8192, 1 / 4000.0))
    fwhm = []
    for g, s in zip(gamma, sigma):
        line = np.fft.fftshift(np.fft.fft(np.exp(-(g + s ** 2 * t) * t))).real
        above = f[line >= line.max() / 2]
        fwhm.append(above.max() - above.min())
    binned(R, np.array(fwhm), 'NAA linewidth (Hz)', 'fig_linewidth')


def fig_curves(R):
    """
    The selection-set MOSAE over training of every condition against no augmentation, at 1
    (light) and 8 (dark) subjects, one figure per condition (fold 0, seed 0).
    """
    import pandas as pd
    plt = style()
    curves = {}
    for cond, n, fold, seed in R.runs():
        if fold == 0 and seed == 0:
            c = pd.read_csv(os.path.join(R.run_dir(cond, n), 'curve.csv'))
            c = c[c.step % int(c.step.diff().mode().iloc[-1] or 1) == 0]
            curves[(cond, n)] = c
    for cond in [c for c in NAMES if c != 'none' and any(k[0] == c for k in curves)]:
        fig, ax = plt.subplots(figsize=(4.4, 2.8))
        for c, color_1, color_8 in ((cond, ACCENT_LIGHT, ACCENT), ('none', INK_LIGHT, INK)):
            for n, color in ((1, color_1), (8, color_8)):
                if (c, n) in curves:
                    d = curves[(c, n)]
                    ax.plot(d.step / 1e6, d.sel_mosae, color=color, lw=1.1)
        ax.set_xlabel('Training steps (millions)')
        ax.set_ylabel('MOSAE, selection set')
        ax.text(0.0, 1.02, f'{NAMES[cond]} (teal) against no augmentation (grey); light 1 '
                           'subject, dark 8', transform=ax.transAxes, ha='left', va='bottom',
                fontsize=7, color=REF_TEXT)
        grid(ax, 'y')
        save(fig, R.args.out, f'fig_curves_{cond}')
        plt.close(fig)


#***********#
#   paper   #
#***********#
# The paper's figures, from the augmentation screen (svs_ablation.py screen): stage B for the
# results, stage A for the strength ladders. Each figure stands on its own at the full A4 text width (MRM
# 6.92 in), text >= 7 pt, data lines > 1 pt. One colour per method, the same in every figure,
# COWS and Deep-ER (train_deep_er.py --figures) alike: Paul Tol's colour-blind-safe colours
# (https://sronpersonalpages.nl/~pault/), Augmentrum cool, the fitting tools warm, no
# augmentation grey. Every pair stays apart for normal vision (OKLab dE >= 15.7) and under the
# three colour-vision deficiencies (>= 6.0; there markers and dashes separate them too).
# Tools dashed, networks solid, labels at the lines rather than in legends.
AUGMENTRUM = '#009988'                        # all augmentations, at the picked strengths
BEST_SINGLE_COLOR = '#332288'                 # the best single augmentation (selection set)
NONE_COLOR = '#4D4D4D'
#: (condition, label, colour, marker): the networks of the figures that hold only a few (fits,
#: estimated against true, in vivo, SNR); every stage-B condition is at its picked strength
#: (the old 'all', never picked, is left out)
COILS_TRANSIENTS = ('sampling-best', 'Coils + transients', BEST_SINGLE_COLOR, 's')
PAPER_NETS = (('none', 'No augmentation', NONE_COLOR, 'o'), COILS_TRANSIENTS)
ALL_BEST = ('all-full', 'All augmentations', AUGMENTRUM, 'o')
FEATURED = COILS_TRANSIENTS[0]                # the network whose errors pick the example fits
#: the main paper's conditions (the user's selection, 2026-09-30), grouped by what they model,
#: each with its label, colour and marker: one cool hue per group (the tools are warm), darker
#: for the better on the selection set
MAIN_GROUPS = (
    ('Sampling and noise', (('average_sampling-min1', 'Transients', '#00665E', 'o'),
                            ('coil_sampling-min1', 'Coils', '#009988', 's'),
                            ('noise-snr15', 'Noise', '#5DBFB3', '^'))),
    ('Frequency, phase and lineshape', (('phase-both-x4', 'Phase shift', '#221A6E', 'o'),
                                        ('eddy_current-x2', 'Eddy currents', '#4B3FA0', 's'),
                                        ('broadening-voigt-x4', 'Voigt broadening', '#7F75C4',
                                         '^'),
                                        ('frequency_shift-x4', 'Frequency shift', '#AFA8DE',
                                         'D'))),
    ('Artefacts', (('spurious_echoes-echo-amp0p1', 'Spurious echo', '#0077BB', 'o'),
                   ('baseline-bspline-x2', 'B-spline baseline', '#6CB0E0', 's'))))
MAIN = [c for _, members in MAIN_GROUPS for c, _, _, _ in members]
#: the variants of one module family, in order (one panel each): colours and markers
VARIANT_STYLE = (('#009988', 'o'), ('#332288', 's'), ('#33BBEE', '^'), ('#999933', 'D'),
                 ('#117733', 'v'))
TOOL_BAND = '#E6E6E6'
BURD = ['#2166AC', '#4393C3', '#92C5DE', '#D1E5F0', '#F7F7F7', '#FDDBC7', '#F4A582', '#D6604D',
        '#B2182B']                            # Tol's diverging BuRd
PAPER_TOOLS = (('fsl_default', 'FSL-MRS', '#EE7733', 's'),
               ('lcmodel', 'LCModel', '#997700', 'D'),
               ('osprey', 'Osprey', '#AA3377', '^'))
COL1, COL2 = 3.42, 6.92                      # MRM single and double column (inches)
DASH = (0, (3.5, 2))
PAPER_TOTALS = ('tNAA', 'tCho', 'Glx', 'mI')
SHORT = {
    'none': 'No augmentation', 'all': 'All, in-vivo ranges', 'all-best': 'All augmentations',
    'sampling-best': 'Coils + transients',
    'average_sampling-min1': 'Transients, random (1–32 of 32)',
    'average_sampling-consecutive-min4': 'Transients, consecutive (4–32)',
    'coil_sampling-min1': 'Coils (1–32 of 32)', 'noise-snr15': 'SNR 15–330',
    'spurious_echoes-echo-amp0p1': 'Echo (amplitude ≤ 0.1)',
    'spurious_echoes-replica-amp0p2': 'Delayed replica (≤ 0.2)',
    'baseline-bspline-x2': 'B-spline (2×)', 'baseline-randomwalk-x2': 'Random walk (2×)',
    'baseline-polynomial-x2': 'Polynomial (2×)', 'phase_shift-x4': 'Zero and first order (4×)',
    'phase-both-x4': 'Zero and first order (4×)',
    'eddy_current-x2': 'Synthetic (2×)', 'broadening-voigt-x4': 'Voigt (4×)',
    'broadening-voigt-narrowing-x4': 'Voigt with narrowing (4×)',
    'broadening-gaussian-x4': 'Gaussian (4×)', 'broadening-lorentzian-x4': 'Lorentzian (4×)',
    'broadening-kernel-spread4': 'Lineshape kernel (4 Hz)',
    'artificial_peaks-voigt-phase-x4': 'Voigt, random phase (4×)',
    'artificial_peaks-x4': 'Lorentzian (4×)', 'frequency_shift-x4': 'Global (4×)',
    'apodization-truncate-keep0p25': 'Keep 25–100 % of the FID',
    'residual_water-turco-x2': 'Turco (2×)', 'residual_water-lobes-x2': 'Three lobes (2×)',
    'macromolecules-measured-x2': 'Measured (2×)',
    'macromolecules-semiparametrized-x1': 'Semi-parametric (1×)',
    'macromolecules-parametrized-x1': 'Parametric (1×)'}
#: the stage B conditions in a few words, for labels inside a family's panel
TERSE = {
    'none': 'No augmentation', 'all-best': 'All', 'sampling-best': 'Coils + transients',
    'average_sampling-min1': 'Transients 1–32', 'average_sampling-consecutive-min4':
    'Consecutive 4–32', 'coil_sampling-min1': 'Coils 1–32', 'noise-snr15': 'SNR 15–330',
    'spurious_echoes-echo-amp0p1': 'Echo', 'spurious_echoes-replica-amp0p2': 'Replica',
    'baseline-bspline-x2': 'B-spline', 'baseline-randomwalk-x2': 'Random walk',
    'baseline-polynomial-x2': 'Polynomial', 'phase_shift-x4': 'Zero + first order',
    'eddy_current-x2': 'Synthetic', 'broadening-voigt-x4': 'Voigt',
    'broadening-voigt-narrowing-x4': 'Voigt, narrowing', 'broadening-gaussian-x4': 'Gaussian',
    'broadening-lorentzian-x4': 'Lorentzian', 'broadening-kernel-spread4': 'Kernel',
    'artificial_peaks-voigt-phase-x4': 'Voigt + phase', 'artificial_peaks-x4': 'Lorentzian',
    'frequency_shift-x4': 'Global', 'apodization-truncate-keep0p25': 'Keep 25–100 %',
    'residual_water-turco-x2': 'Turco', 'residual_water-lobes-x2': 'Three lobes',
    'macromolecules-measured-x2': 'Measured', 'macromolecules-semiparametrized-x1':
    'Semi-parametric', 'macromolecules-parametrized-x1': 'Parametric'}
#: stage A: each variant's panel title and what its ladder steps through
LADDERS = {
    'coil_sampling': ('Coils', 'Fewest coils (of 32)'),
    'average_sampling': ('Transients', 'Fewest transients (of 32)'),
    'average_sampling-consecutive': ('Transients, consecutive', 'Fewest transients (of 32)'),
    'noise': ('Noise', 'Lowest SNR'),
    'broadening-voigt': ('Voigt broadening', '× in-vivo range'),
    'broadening-lorentzian': ('Lorentzian broadening', '× in-vivo range'),
    'broadening-gaussian': ('Gaussian broadening', '× in-vivo range'),
    'broadening-voigt-narrowing': ('Voigt with narrowing', '× in-vivo range'),
    'broadening-kernel': ('Lineshape kernel', 'Spread [Hz]'),
    'frequency_shift': ('Frequency shift', '× in-vivo range'),
    'phase_shift': ('Phase shift', '× in-vivo range'),
    'macromolecules-semiparametrized': ('MM, semi-parametric', '× in-vivo range'),
    'macromolecules-parametrized': ('MM, parametric', '× in-vivo range'),
    'macromolecules-measured': ('MM, measured', '× in-vivo range'),
    'residual_water-lobes': ('Water, three lobes', '× in-vivo range'),
    'residual_water-turco': ('Water, Turco', '× in-vivo range'),
    'baseline-bspline': ('Baseline, B-spline', '× in-vivo range'),
    'baseline-polynomial': ('Baseline, polynomial', '× in-vivo range'),
    'baseline-randomwalk': ('Baseline, random walk', '× in-vivo range'),
    'artificial_peaks': ('Peaks, Lorentzian', '× in-vivo range'),
    'artificial_peaks-voigt-phase': ('Peaks, Voigt + phase', '× in-vivo range'),
    'eddy_current': ('Eddy currents', '× in-vivo range'),
    'spurious_echoes-echo': ('Spurious echo', 'Largest amplitude'),
    'spurious_echoes-replica': ('Delayed replica', 'Largest amplitude'),
    'apodization-truncate': ('Truncation', 'Least of the FID kept')}


def paper_style():
    plt = style()
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7.5,
        'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'legend.frameon': True, 'legend.fancybox': False,
        'legend.framealpha': 0.9, 'legend.edgecolor': '#cccccc', 'legend.borderpad': 0.4,
        'legend.handlelength': 1.4, 'legend.handletextpad': 0.5, 'legend.labelspacing': 0.3,
        'legend.columnspacing': 1.2, 'axes.linewidth': 0.8, 'xtick.major.width': 0.8,
        'ytick.major.width': 0.8, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'lines.linewidth': 1.5, 'lines.markersize': 4, 'savefig.pad_inches': 0.02})
    return plt


def stored(R, cond, n):
    """A run's test-set scores as svs_ablation.py train stored them (at --weights)."""
    with open(os.path.join(R.run_dir(cond, n), 'result.json')) as f:
        return json.load(f)['test'][R.args.weights]


def tool_score(R, method, metric):
    """A tool's score on the test set; *metric* a key of svs_ablation.concentration_metrics."""
    return S.concentration_metrics(R.tool(method), R.ts.concentrations, R.ts.names)[metric]


def side_labels(ax, items, x, gap, x_from=None):
    """Direct labels (y, text, colour) in one column at data x, spread apart where they meet;
    with *x_from*, a thin connector from each line's end to its label."""
    items = sorted(items)
    for (y0, text, color), y in zip(items, spread_labels([y for y, _, _ in items], gap)):
        ax.text(x, y, text, color=color, va='center', ha='left', clip_on=False)
        if x_from is not None:
            ax.plot([x_from, x_from + 0.6 * (x - x_from), x - 0.04 * (x - x_from)], [y0, y, y],
                    color=color, lw=0.6, clip_on=False, zorder=2)


def family_panels(R, draw, xlabel, ylabel, name, label_x, band=None, xlog=False, ylim=None,
                  xlim=None, xticks=None, label_from=None, xticklabels=None, *, groups):
    """
    One panel per module family, every condition in it, labelled at the line ends:
    draw(ax, cond, colour, marker) -> the line's last y, for no augmentation (grey) and each
    condition of *groups* [(title, [(cond, label, colour, marker)])]; *band* (lo, hi) shaded:
    the tools' range; *label_from*: the lines' last x, to connect each to its label.
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    plt = paper_style()
    cols = 3
    rows = -(-len(groups) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(COL2, 1.4 * rows + 0.45),
                             sharex=True, sharey=True, squeeze=False)
    flat = axes.ravel()
    if xlog:
        flat[0].set_xscale('log')
    if ylim is not None:
        flat[0].set_ylim(ylim)
    if xlim is not None:
        flat[0].set_xlim(xlim)
    if xticks is not None:
        flat[0].set_xticks(xticks, xticklabels)
    labels = []
    for ax, (family, members) in zip(flat, groups):
        if band is not None:
            ax.axhspan(*band, color=TOOL_BAND, lw=0, zorder=0)
        items = [(draw(ax, 'none', NONE_COLOR, 'o'), TERSE['none'], NONE_COLOR)]
        for c, text, color, marker in members:
            items.append((draw(ax, c, color, marker), text, color))
        labels.append((ax, items))
        ax.set_title(family, pad=3)
        grid(ax, 'y')
    lo, hi = flat[0].get_ylim()
    for ax, items in labels:                      # after every panel set the shared limits
        side_labels(ax, items, label_x, 0.1 * (hi - lo), label_from)
    handles = [Line2D([], [], color=NONE_COLOR, lw=1.1, label='No augmentation')]
    if band is not None:
        handles.append(Patch(color=TOOL_BAND, label='Fitting tools'))
    fig.legend(handles=handles, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0))
    for i, ax in enumerate(flat):
        if i >= len(groups):
            ax.axis('off')
        if i < len(groups) and i + cols >= len(groups):
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / fig.get_figheight()), h_pad=0.7, w_pad=0.3)
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_series(R, n):
    """(label, concentrations, colour, marker, filled) of the tools and the networks at *n*."""
    return ([(text, R.tool(m), color, mk, False) for m, text, color, mk in PAPER_TOOLS]
            + [(text, R.net(c, n), color, mk, True) for c, text, color, mk in PAPER_NETS])


def paper_metabolite_grid(R, n, metric, name, conds, names):
    """
    Every stage-B condition (rows, as in the screen figure) and tool per metabolite (columns, by
    mean concentration) at *n* subjects, mean over the folds: the value in the cell, the colour
    its difference from the best of the three tools on that metabolite (blue better, red worse;
    Tol's BuRd); *names* the rows' labels.
    """
    from matplotlib.colors import LinearSegmentedColormap
    plt = paper_style()
    ts = R.ts
    mets = [ts.names[i] for i in np.argsort(-ts.concentrations.mean(0))
            if ts.names[i] not in S.MM_NAMES]
    tools = {text: S.concentration_metrics(R.tool(m), ts.concentrations, ts.names)
             for m, text, _, _ in PAPER_TOOLS}
    conds = ['none'] + conds
    rows = [(t, [tools[t][f'{metric}_{m}'] for m in mets]) for t in tools]
    rows += [(names[c], [fold_scores(R, c, n, f'{metric}_{m}').mean() for m in mets])
             for c in conds]
    v = np.array([r[1] for r in rows])
    best = v[:len(tools)].min(0) if metric == 'mosae' else v[:len(tools)].max(0)
    diff = (np.log2(v / best) if metric == 'mosae' else best - v)
    lim = 1.0 if metric == 'mosae' else 0.5
    cmap = LinearSegmentedColormap.from_list('BuRd', BURD)
    fig, ax = plt.subplots(figsize=(COL2 - 1.2, 0.15 * len(rows) + 0.9))
    image = ax.imshow(diff, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(mets)):
            text = num(v[i, j]).replace('0.', '.', 1) if v[i, j] < 1 else f'{v[i, j]:.1f}'
            ax.text(j, i, text, ha='center', va='center', fontsize=5.8,
                    color='white' if abs(diff[i, j]) > 0.75 * lim else INK)
    ax.axhline(len(tools) - 0.5, color='white', lw=2.5)
    ax.set_xticks(range(len(mets)))
    ax.set_xticklabels([label(m) for m in mets], rotation=90)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    for tick, (m, text, color, _) in zip(ax.get_yticklabels(), PAPER_TOOLS):
        tick.set_color(color)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    what = 'MOSAE' if metric == 'mosae' else "Lin's CCC"
    ax.set_xlabel(f'{what} per metabolite, networks at {subjects(n)}')
    bar = fig.colorbar(image, ax=ax, fraction=0.018, pad=0.012, ticks=[-lim, 0, lim])
    bar.ax.set_yticklabels(['Better', 'Best tool', 'Worse'])
    bar.ax.tick_params(length=0)
    bar.outline.set_visible(False)
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_bias(R, n, name):
    """Estimated against true totals on the MOSAE scale, with the regression numbers."""
    from matplotlib.patheffects import withStroke
    plt = paper_style()
    ser = paper_series(R, n)
    fig, axes = plt.subplots(len(PAPER_TOTALS), len(ser),
                             figsize=(COL2, 1.36 * len(PAPER_TOTALS) + 0.3),
                             sharex='row', sharey='row')
    for c, (text, con, color, _, _) in enumerate(ser):
        y, y_hat = R.on_scale(con)
        tt, tp = S.totals(y, R.ts.names), S.totals(y_hat, R.ts.names)
        for r, met in enumerate(PAPER_TOTALS):
            ax = axes[r, c]
            lo, hi = np.percentile(tt[met], [0.5, 99.5])
            lim = (lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
            s = regression(tt[met], tp[met])
            ax.plot(lim, lim, color=REF, lw=0.8, zorder=1)
            ax.scatter(tt[met], tp[met], s=1.5, color=color, alpha=0.3, lw=0, rasterized=True,
                       zorder=2)
            ax.plot(lim, [s['alpha'] * lim[0] + s['beta'], s['alpha'] * lim[1] + s['beta']],
                    color=color, lw=1.3, zorder=3)
            ax.text(0.04, 0.97, f"CCC {num(s['ccc'])}\nα {num(s['alpha'])}  β {num(s['beta'])}"
                                f"\nR² {num(s['r2'])}  σ {num(s['sigma'])}",
                    transform=ax.transAxes, ha='left', va='top', fontsize=6.5, linespacing=1.2,
                    zorder=4, path_effects=[withStroke(linewidth=1.8, foreground='white')])
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect('equal')
            ax.locator_params(nbins=3)
            if r == 0:
                ax.set_title(text if c < len(PAPER_TOOLS) else f'{text}\n{subjects(n)}',
                             fontsize=7.5, pad=4)
            if c == 0:
                ax.set_ylabel(f'Estimated {label(met)}')
            if r == len(PAPER_TOTALS) - 1:
                ax.set_xlabel('True')
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_fits(R, n, name, percentiles=(10, 50, 90)):
    """
    Test spectra at percentiles of the featured network's per-spectrum MOSAE: both networks'
    fits and baselines (left; residuals above), their concentrations against the truth on the
    MOSAE scale (right).
    """
    import torch
    from matplotlib.lines import Line2D
    plt = paper_style()
    ts = R.ts
    nets = [(c, text, color) for c, text, color, _ in PAPER_NETS]
    err = {c: R.spectrum_mosae(R.net(c, n)) for c, _, _ in nets}
    order = np.argsort(err[FEATURED])
    picks = [int(order[int(round(p / 100 * (len(order) - 1)))]) for p in percentiles]
    fits = {}
    for c, _, _ in nets:
        _, model, net = S.load_run(R.run_dir(c, n), R.args.weights, 'cpu')
        with torch.no_grad():
            spec, base = model(net.predict(ts.spectra[picks]).to(model.basis_ri.dtype),
                               baseline_out=True)
        fits[c] = (spec.real.numpy(), base.real.numpy())
    w = slice(model.first, model.last)
    ppm = S.load_basis(S.BASIS_DIR).ppm[w]
    show = [ts.names.index(m) for m in ('NAA', 'Cr', 'PCr', 'GPC', 'Glu', 'Gln', 'mI', 'GSH',
                                        'Tau', 'NAAG')]
    fig, axes = plt.subplots(len(picks), 2, figsize=(COL2, 1.75 * len(picks) + 0.45),
                             gridspec_kw=dict(width_ratios=(2.5, 1.0)))
    for r, (i, p) in enumerate(zip(picks, percentiles)):
        ax = axes[r, 0]
        d = ts.spectra[i, 0, w].numpy()
        s = np.abs(d).max()
        ax.plot(ppm, d / s, color='black', lw=0.8, zorder=2)
        for k, (c, _, color) in enumerate(nets):
            f, b = fits[c][0][r, w] / s, fits[c][1][r, w] / s
            ax.plot(ppm, f, color=color, lw=1.1, alpha=0.9, zorder=3 + k)
            ax.plot(ppm, b, color=color, lw=0.9, ls=DASH, zorder=3 + k)
            ax.plot(ppm, d / s - f + 1.2 + 0.28 * k, color=color, lw=0.8, zorder=2)
        ax.set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(f'{p}th percentile', loc='left', fontsize=7.5, pad=2)
        ax2 = axes[r, 1]
        ax2.text(0.0, 1.0, 'MOSAE', transform=ax2.transAxes, ha='left', va='bottom')
        for x, (c, _, color) in zip((0.36, 0.68), nets):
            ax2.text(x, 1.0, num(err[c][i], 3), color=color, transform=ax2.transAxes,
                     ha='left', va='bottom')
        for dy, (c, _, color) in zip((-0.15, 0.15), nets):
            y, y_hat = R.on_scale(R.net(c, n))
            ax2.plot(y_hat[i, show], np.arange(len(show)) + dy, 'o', color=color, ms=3.6,
                     mec='white', mew=0.3, zorder=3)
        ax2.plot(y[i, show], np.arange(len(show)), '|', color='black', ms=8, mew=1.5, zorder=4)
        ax2.set_yticks(np.arange(len(show)))
        ax2.set_yticklabels([label(ts.names[k]) for k in show])
        ax2.set_ylim(len(show) - 0.5, -0.5)
        ax2.tick_params(axis='y', length=0)
        ax2.spines['left'].set_visible(False)
        grid(ax2, 'x')
        if r == len(picks) - 1:
            ax.set_xlabel('Chemical shift [ppm]')
            ax2.set_xlabel('Concentration [MOSAE scale]')
    handles = ([Line2D([], [], color='black', lw=1.0, label='Data')]
               + [Line2D([], [], color=color, lw=1.4, label=text) for _, text, color in nets]
               + [Line2D([], [], color=INK, lw=1.0, ls=DASH, label='Baseline'),
                  Line2D([], [], color=INK, lw=0.8, label='Residual'),
                  Line2D([], [], color='black', ls='', marker='|', ms=7, mew=1.5, label='Truth'),
                  Line2D([], [], color=INK, ls='', marker='o', ms=3.6, label='Estimate')])
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.4, w_pad=1.2)
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_ladders(R, name):
    """Stage A: every variant's strength ladder, selection-set MOSAE at 1 and 8 subjects."""
    from matplotlib.lines import Line2D
    plt = paper_style()
    with open(os.path.join(S.SCREEN, 'plan.json')) as f:
        plan = json.load(f)
    with open(os.path.join(S.SCREEN, 'picks.json')) as f:
        picks = json.load(f)
    ladders = {}
    for j in plan:
        ladders.setdefault(j['variant'], []).append(j)
    cols = 5
    rows = -(-len(ladders) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(COL2, 1.42 * rows + 0.3), sharey=True)
    for ax, (variant, jobs) in zip(axes.ravel(), ladders.items()):
        x = np.arange(len(jobs))
        k = [j['label'] for j in jobs].index(picks[variant]['label'])
        ax.axvspan(k - 0.35, k + 0.35, color=AUGMENTRUM, alpha=0.2, lw=0)
        for n, face in ((1, 'white'), (8, INK)):
            y = []
            for j in jobs:
                p = S.result_path(os.path.join(S.SCREEN, 'A'), j['name'], n)
                if os.path.isfile(p):
                    with open(p) as f:
                        y.append(json.load(f)['selected_mosae'])
                else:
                    y.append(np.nan)
            ax.plot(x, y, '-o', color=INK, mfc=face, ms=3.2, mew=0.9, lw=1.0)
        title, xlabel = LADDERS[variant]
        ax.set_xticks(x)
        ax.set_xticklabels([re.sub(r'^[a-z]+', '', j['label']).replace('p', '.') for j in jobs])
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_xlabel(xlabel, fontsize=6.5, labelpad=1)
        grid(ax, 'y')
    for ax in axes.ravel()[len(ladders):]:
        ax.axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('Selection MOSAE')
    handles = [Line2D([], [], color=INK, marker='o', mfc='white', ms=3.2, mew=0.9, lw=1.0,
                      label=subjects(1)),
               Line2D([], [], color=INK, marker='o', mfc=INK, ms=3.2, lw=1.0, label=subjects(8)),
               plt.Rectangle((0, 0), 1, 1, color=AUGMENTRUM, alpha=0.2, lw=0,
                             label='Picked')]
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.9, w_pad=0.5)
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_binned(R, x, xlabel, name, ns=(1, 8), bins=6):
    """Mean per-spectrum MOSAE (± SE) in equal-count bins of *x*, the networks at 1 and at 8
    subjects side by side: tools dashed, networks solid."""
    plt = paper_style()
    idx = np.empty(len(x), int)
    idx[np.argsort(x, kind='stable')] = np.arange(len(x)) * bins // len(x)
    centres = np.array([np.median(x[idx == b]) for b in range(bins)])
    fig, axes = plt.subplots(1, len(ns), figsize=(COL2 + 0.55, 2.8), sharey=True)
    fig.subplots_adjust(right=0.84, wspace=0.55)
    for ax, n in zip(axes, ns):
        items = []
        for text, con, color, marker, filled in paper_series(R, n):
            err = R.spectrum_mosae(con)
            m = np.array([mean_se(err[idx == b]) for b in range(bins)])
            ax.errorbar(centres, m[:, 0], yerr=m[:, 1], color=color, lw=1.2, capsize=0,
                        marker=marker, ms=3.4, mfc=color if filled else 'white', mew=0.9,
                        ls='-' if filled else DASH, zorder=3)
            items.append((m[-1, 0], text, color))
        lo, hi = ax.get_ylim()
        side_labels(ax, items, centres[-1] + 0.06 * (centres[-1] - centres[0]), 0.065 * (hi - lo))
        ax.set_title(subjects(n), loc='left')
        ax.set_xlabel(xlabel)
        grid(ax, 'y')
    axes[0].set_ylabel('MOSAE per spectrum')
    save(fig, R.args.out, name)
    plt.close(fig)


def naa_linewidth(ts, points=2 ** 16, chunk=50):
    """
    The FWHM (Hz) of each test spectrum's NAA singlet as simulated: its Lorentzian, the shared
    Gaussian and Osprey's lineshape kernel (svs_ablation.simulate_rows), the FID continued to
    *points* for a fine frequency grid.
    """
    basis = S.load_basis(S.BASIS_DIR)
    dt = float(basis.t[1] - basis.t[0])
    t = np.arange(points) * dt
    f = np.fft.fftshift(np.fft.fftfreq(points, d=dt))
    i = ts.names.index('NAA')
    gamma, sigma = ts.params['gamma'][:, i], np.asarray(ts.params['sigma']).ravel()
    kernel = np.load(ts.path)['kernel']
    j = (kernel.shape[1] - 1) // 2 - np.arange(kernel.shape[1])
    shift = np.exp(-2j * np.pi * basis.bw / (2 * len(basis.t)) * np.outer(j, t))
    fwhm = []
    for s in range(0, len(gamma), chunk):
        fid = (np.exp(-(gamma[s:s + chunk, None] + sigma[s:s + chunk, None] ** 2 * t) * t)
               * (kernel[s:s + chunk] @ shift))
        lines = np.fft.fftshift(np.fft.fft(fid, axis=-1), axes=-1).real
        for line in lines:
            above = f[line >= line.max() / 2]
            fwhm.append(above.max() - above.min())
    return np.array(fwhm)


def paper_invivo(R, n, name, invivo='results/cows/invivo',
                 processed='results/cows/processed_scans.npz'):
    """
    One held-out in-vivo scan (fold 0's validation subjects, the median of FSL-MRS's residual /
    noise) fitted by each tool and by the headline networks at *n* subjects: data black, fit in
    the method's colour, residual above; residual / noise as svs_ablation.py invivo computes it.
    """
    import pandas as pd
    import torch
    plt = paper_style()
    with open(os.path.join(R.run_dir(FEATURED, n), 'result.json')) as f:
        held_out = json.load(f)['data']['val_subjects']
    q = pd.read_csv(os.path.join(invivo, 'invivo_quality.csv')).set_index('stem')
    q = q[[s.split('_')[0] in held_out for s in q.index]]
    stem = q.fsl_default.sort_values().index[len(q) // 2]
    z = np.load(processed)
    fid = z['fids'][[str(s) for s in z['stems']].index(stem)]
    basis = S.load_basis(S.BASIS_DIR)
    w = (basis.ppm >= S.PPM_WINDOW[0]) & (basis.ppm <= S.PPM_WINDOW[1])
    spec = np.fft.fft(fid)
    noise = S.spec_noise_sd(spec, basis.ppm)
    panels = []
    for m, text, color, _ in PAPER_TOOLS:
        t = np.load(os.path.join(invivo, f'invivo_{m}.npz'), allow_pickle=True)
        i = [str(x) for x in t['stems']].index(stem)
        d = np.asarray(t['curve_data'][i], complex).real
        f = np.asarray(t['curve_fit'][i], complex).real
        x = np.asarray(t['curve_ppm'][i], float) if 'curve_ppm' in t else basis.ppm
        k = (x >= S.PPM_WINDOW[0]) & (x <= S.PPM_WINDOW[1])
        panels.append((text, color, x[k], d[k], f[k], q.loc[stem, m]))
    x_in = torch.as_tensor(np.stack((spec.real, spec.imag))[None], dtype=torch.float32)
    for c, text, color, _ in PAPER_NETS + (ALL_BEST,):
        _, model, net = S.load_run(R.run_dir(c, n), R.args.weights, 'cpu')
        with torch.no_grad():
            fit = model(net.predict(x_in).to(model.basis_ri.dtype))[0].real.numpy()
        ratio = np.sqrt(np.mean((spec.real[w] - fit[w]) ** 2)) / noise
        panels.append((f'{text}, {subjects(n)}', color, basis.ppm[w], spec.real[w], fit[w], ratio))
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 3.7), sharex=True)
    for ax, (text, color, x, d, f, ratio) in zip(axes.ravel(), panels):
        o = np.argsort(x)
        x, d, f = x[o], d[o], f[o]
        s_ = np.abs(d).max()
        ax.plot(x, d / s_, color='black', lw=0.8)
        ax.plot(x, f / s_, color=color, lw=1.2, alpha=0.9)
        ax.plot(x, (d - f) / s_ + 1.2, color=color, lw=0.8)
        ax.set_title(text, loc='left', pad=2)
        ax.text(0.99, 0.99, f'Residual / noise {ratio:.2f}', transform=ax.transAxes, ha='right',
                va='top')
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_ylim(-0.15, 1.62)
    axes[0, 0].set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
    for ax in axes[1]:
        ax.set_xlabel('Chemical shift [ppm]')
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    save(fig, R.args.out, name)
    plt.close(fig)
    return stem


def paper_augmentations(R, name, stem='sub-01_acq-01_vapor7_metab_PFL', draws=6):
    """
    What each main-paper augmentation does to one held-out in-vivo scan: the scan as processed
    without augmentation (grey, thick) and *draws* augmented versions (the condition's colour),
    each drawn through the training pipeline itself (sampling on the raw coils and transients,
    processing, modules). Real part over the network's window, each spectrum over its own
    maximum magnitude, as the network normalises its input.
    """
    import torch
    plt = paper_style()
    data, water, names, _ = S.load_scans([stem.split('_')[0]])
    i = list(names).index(stem)
    basis = S.load_basis(S.BASIS_DIR)
    first, last = basis.window()
    ppm = basis.ppm[first:last]

    def spectrum(cond, seed):
        fid = S.process_scans(data[i:i + 1], water[i:i + 1], S.pipeline_spec(cond), 'cpu',
                              seed=seed).numpy()[0]
        spec = np.fft.fft(fid)[first:last]
        return spec.real / np.abs(spec).max()
    torch.set_num_threads(8)
    ref = spectrum('none', 0)
    panels = [x for _, m in MAIN_GROUPS for x in m]
    cols = 3
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(COL2, 1.55 * rows + 0.35), sharex=True)
    for ax, (cond, text, color, _) in zip(axes.ravel(), panels):
        S.register_augment(os.path.join(R.args.exp, 'specs', f'{cond}.json'))
        ax.plot(ppm, ref, color=REF, lw=2.2, zorder=1)
        for k in range(draws):
            ax.plot(ppm, spectrum(cond, 100 + k), color=color, lw=0.6, alpha=0.8, zorder=2)
        ax.set_title(text, fontsize=7.5, loc='left', pad=2)
        ax.set_title(strength(cond), fontsize=7, loc='right', pad=2)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
    for ax in axes.ravel()[len(panels):]:
        ax.axis('off')
    axes[0, 0].set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
    for ax in axes[-1]:
        ax.set_xlabel('Chemical shift [ppm]')
    fig.legend(handles=[plt.Line2D([], [], color=REF, lw=2.2, label='Unaugmented'),
                        plt.Line2D([], [], color=INK, lw=0.6, label='Augmented')],
               loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.9, w_pad=0.8)
    save(fig, R.args.out, name)
    plt.close(fig)


def _fixed(where, module, key, **more):
    """A gallery row's builder: the module with *key* fixed at a value, in 'samplers' (on the raw
    acquisition) or 'modules' (on the processed spectrum)."""
    return where, lambda v: [{module: dict(more, **{key: [v, v]})}]


def _echo(mode, **more):
    return 'modules', lambda a: [{'spurious_echoes': {'mode': mode, 'echoes': [dict(
        more, amp=[a, a], phase_deg=[0.0, 360.0])]}}]


def _peaks(**more):
    return 'modules', lambda a: [{'artificial_peaks': {'peaks': [dict(
        more, ppm=[0.5, 4.2], amp=[a, a], lb_hz=[5.0, 20.0]) for _ in range(3)]}}]


#: the gallery: (key, colour, ppm range, rows); a row is (label, (where, build), its three
#: strengths weak to strong, their text, imaginary part drawn too). Strengths are chosen to show
#: what a module does and are printed in the panels; the ablation's ranges are in svs_ablation.py
GALLERY = (
    ('sampling', '#00665E', (0.5, 4.2), (
        ('Transients', _fixed('samplers', 'average_sampling', 'n_averages', per_sample=True),
         (16, 4, 1), '{} of 32', False),
        ('Transients,\nconsecutive', _fixed('samplers', 'average_sampling', 'n_averages',
                                             per_sample=True, scheme='consecutive'),
         (16, 4, 1), '{} of 32', False),
        ('Coils', _fixed('samplers', 'coil_sampling', 'n_coils', per_sample=True),
         (16, 4, 1), '{} of 32', False),
        ('Noise', _fixed('modules', 'noise', 'snr'), (60.0, 30.0, 15.0), 'SNR {:.0f}', False),
        ('Noise on the\nraw coils', _fixed('samplers', 'noise', 'snr', covariance='data'),
         (14.0, 7.0, 3.4), 'SNR {:g} per coil', False),
        ('Amplitude\nscaling', ('modules', lambda a: [{'amplitude_scaling': {'scale_factor': a}}]),
         (0.85, 1.2, 1.6), '× {:g}', False),
        ('Transient synthesis,\ndrift', _fixed('modules', 'transient_synthesis',
                                               'drift_hz_per_min'),
         (0.3, 3.0, 10.0), '32 transients, {:g} Hz/min', False),
        ('Transient synthesis,\nmotion events', _fixed('modules', 'transient_synthesis',
                                                       'events_per_min'),
         (0.5, 2.0, 6.0), '32 transients, {:g} events/min', False))),
    ('lineshape', '#332288', (0.5, 4.2), (
        ('Frequency\nshift', _fixed('modules', 'frequency_shift', 'shift_hz'),
         (2.0, 6.0, 12.0), '{:g} Hz', True),
        ('Zero-order\nphase', _fixed('modules', 'phase_shift', 'zero_order_deg'),
         (10.0, 35.0, 75.0), '{:g}°', True),
        ('First-order\nphase', _fixed('modules', 'phase_shift', 'first_order_deg'),
         (60.0, 180.0, 360.0), '{:g}°', True),
        ('Eddy\ncurrents', _fixed('modules', 'eddy_current', 'strength', mode='synthetic'),
         (2.0, 4.0, 8.0), 'strength {:g}', True),
        ('Lorentzian\nbroadening', _fixed('modules', 'line_broadening', 'lb_hz',
                                          mode='lorentzian'), (2.0, 6.0, 12.0), '{:g} Hz', False),
        ('Gaussian\nbroadening', _fixed('modules', 'line_broadening', 'gb_hz', mode='gaussian'),
         (2.0, 6.0, 12.0), '{:g} Hz', False),
        ('Lineshape\nkernel', _fixed('modules', 'line_broadening', 'kernel_spread_hz',
                                     mode='voigt', lb_hz=0.0, gb_hz=0.0, kernel='random'),
         (1.0, 2.0, 4.0), 'spread {:g} Hz', False),
        ('Line\nnarrowing', _fixed('modules', 'line_broadening', 'lb_hz', mode='lorentzian',
                                   narrow_cap_s=0.2), (-0.25, -0.5, -0.78), '{:g} Hz', False),
        ('Truncation', ('modules', lambda k: [{'apodization': {'mode': 'truncate',
                                                               'frac_pts': [k, k]}},
                                              {'zero_fill': {'target_pts': S.POINTS}}]),
         (0.5, 0.25, 0.1), '{:.0%} of the FID', False))),
    ('background', '#0077BB', (0.2, 5.4), (
        ('B-spline\nbaseline', _fixed('modules', 'baseline', 'baseline_frac', mode='bspline',
                                      phase_deg=[-180.0, 180.0]),
         (0.05, 0.1, 0.2), 'amplitude {:g}', True),
        ('Polynomial\nbaseline', _fixed('modules', 'baseline', 'baseline_frac',
                                        mode='polynomial', phase_deg=[-180.0, 180.0]),
         (0.05, 0.1, 0.2), 'amplitude {:g}', True),
        ('Random-walk\nbaseline', _fixed('modules', 'baseline', 'baseline_frac',
                                         mode='random_walk', phase_deg=[-180.0, 180.0]),
         (0.05, 0.1, 0.2), 'amplitude {:g}', True),
        ('Macromolecules,\nmeasured', _fixed('modules', 'macromolecules', 'mm_scale',
                                             mm_source='measured'),
         (0.1, 0.2, 0.4), 'amplitude {:g}', False),
        ('Macromolecules,\nsemi-parametric', _fixed('modules', 'macromolecules', 'mm_scale',
                                                    mm_source='semi_parametrized'),
         (0.1, 0.2, 0.4), 'amplitude {:g}', False),
        ('Macromolecules,\nparametric', _fixed('modules', 'macromolecules', 'mm_scale',
                                               mm_source='parametrized'),
         (0.1, 0.2, 0.4), 'amplitude {:g}', False),
        ('Residual water,\nTurco', _fixed('modules', 'residual_water', 'amplitude_scale',
                                          model='turco', phase_deg=0.0),
         (0.2, 0.5, 1.0), 'amplitude {:g}', True),
        ('Residual water,\nthree lobes', _fixed('modules', 'residual_water', 'amplitude_scale',
                                                model='lobes', phase_deg=0.0),
         (0.2, 0.5, 1.0), 'amplitude {:g}', True))),
    ('artefacts', '#0077BB', (0.2, 5.4), (
        ('Spurious\necho', _echo('echo', t_echo_frac=[0.1, 0.9], T2=[0.01, 0.05],
                                 ppm=[0.0, 8.0]), (0.03, 0.1, 0.2), 'amplitude {:g}', True),
        ('Delayed\nreplica', _echo('replica', delay_s=[0.02, 0.3], decay_hz=[2.0, 10.0]),
         (0.05, 0.1, 0.2), 'amplitude {:g}', True),
        ('Hybrid\necho', _echo('hybrid', delay_s=[0.005, 0.03], t_echo_frac=[0.02, 0.1],
                               T2=[0.02, 0.05]), (0.1, 0.3, 0.6), 'amplitude {:g}', True),
        ('Artificial peaks,\nLorentzian', _peaks(gb_hz=0.0, phase_deg=0.0),
         (0.05, 0.1, 0.2), 'amplitude {:g}', False),
        ('Artificial peaks,\nVoigt + phase', _peaks(gb_hz=[0.0, 10.0],
                                                    phase_deg=[-180.0, 180.0]),
         (0.05, 0.1, 0.2), 'amplitude {:g}', True))))


def paper_gallery(R, name, groups=GALLERY, shown_ms=None, stem='sub-01_acq-01_vapor7_metab_PFL'):
    """
    What every augmentation does, weak to strong, on one in-vivo scan: a figure per group of
    *groups* (<name>_<key>), a row per augmentation, the scan as processed without augmentation
    (grey, thick) and augmented with the strength fixed at the printed value, the same draw of
    everything else in the three columns. Each goes through the training pipeline itself; all
    modules are on the unaugmented scan's scale (its largest magnitude in the network's window),
    the draws of coils and transients each on their own, as the network normalises its input.
    Transient synthesis (not in the ablation) makes a train of transients of the processed scan:
    every transient of it is drawn. With *shown_ms* the FID's magnitude over that long, on a
    logarithmic scale, instead of the spectrum.
    """
    import torch
    plt = paper_style()
    data, water, names, _ = S.load_scans([stem.split('_')[0]])
    i = list(names).index(stem)
    basis = S.load_basis(S.BASIS_DIR)
    first, last = basis.window()
    ms = 1e3 * np.asarray(basis.t)
    torch.set_num_threads(8)

    def signal(cond):
        fid = S.process_scans(data[i:i + 1], water[i:i + 1], S.pipeline_spec(cond), 'cpu',
                              seed=100).numpy()[0].reshape(S.POINTS, -1)
        return fid, np.fft.fft(fid, axis=0)
    ref_fid, ref = signal('none')
    scale = np.abs(ref[first:last]).max()
    for key, color, window, rows in groups:
        if shown_ms:
            shown = np.where(ms <= shown_ms)[0]
            x, grey = ms[shown], np.abs(ref_fid[shown]) / np.abs(ref_fid).max()
        else:
            shown = np.where((basis.ppm >= window[0]) & (basis.ppm <= window[1]))[0]
            shown = shown[np.argsort(basis.ppm[shown])]
            x, grey = basis.ppm[shown], ref[shown].real / scale
        fig, axes = plt.subplots(len(rows), 3, figsize=(COL2, 0.78 * len(rows) + 0.75),
                                 sharex=True, sharey='row',
                                 gridspec_kw=dict(wspace=0.04, hspace=0.14))
        for r, (text, (where, build), values, fmt, imag) in enumerate(rows):
            for c, value in enumerate(values):
                cond = S.register_augment({'name': f'gallery-{key}-{r}-{c}', where: build(value)})
                fid, spec = signal(cond)
                ax = axes[r, c]
                ax.plot(x, grey, color=REF, lw=1.9, zorder=1)
                lw = 0.75 if spec.shape[1] == 1 else 0.3
                if shown_ms:
                    ax.plot(x, np.abs(fid[shown]) / np.abs(fid if where == 'samplers'
                                                           else ref_fid).max(),
                            color=color, lw=lw, zorder=3)
                else:
                    spec = spec[shown] / (np.abs(spec[first:last]).max() if where == 'samplers'
                                          else scale)
                    if imag:
                        ax.plot(x, spec.imag, color=color, lw=0.5, ls=DASH, alpha=0.55, zorder=2)
                    ax.plot(x, spec.real, color=color, lw=lw, zorder=3)
                ax.text(0.985, 0.95, fmt.format(value), transform=ax.transAxes, ha='right',
                        va='top', fontsize=7, zorder=4,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.5))
                ax.set_yticks([])
                ax.spines['left'].set_visible(False)
            ymin, ymax = axes[r, 0].get_ylim()
            if shown_ms:
                axes[r, 0].set_yscale('log')
                axes[r, 0].set_ylim(2e-4, 20)
                for ax in axes[r]:
                    ax.tick_params(axis='y', which='both', left=False, labelleft=False)
            else:
                axes[r, 0].set_ylim(max(ymin, -0.75),
                                    min(ymax, 1.6) + 0.3 * (min(ymax, 1.6) - ymin))
            axes[r, 0].set_ylabel(text, rotation=0, ha='right', va='center', labelpad=4)
        for ax, text in zip(axes[0], ('Weak', 'Medium', 'Strong')):
            ax.set_title(text, pad=3)
        if shown_ms:
            axes[0, 0].set_xlim(0, shown_ms)
            axes[0, 0].set_xticks(np.arange(0, shown_ms, 100))
        else:
            axes[0, 0].set_xlim(window[1], window[0])
            axes[0, 0].set_xticks(range(int(np.ceil(window[0])), int(window[1]) + 1))
        for ax in axes[-1]:
            ax.set_xlabel('Time [ms]' if shown_ms else 'Chemical shift [ppm]')
        handles = [plt.Line2D([], [], color=REF, lw=1.9, label='Unaugmented'),
                   plt.Line2D([], [], color=color, lw=0.9, label='Augmented')]
        if not shown_ms and any(row[-1] for row in rows):
            handles.append(plt.Line2D([], [], color=color, lw=0.6, ls=DASH, alpha=0.55,
                                      label='Imaginary part'))
        box = axes[0, 1].get_position()
        fig.legend(handles=handles, loc='lower center', ncol=3,
                   bbox_to_anchor=(0.5 * (box.x0 + box.x1), box.y1 + 0.3 / fig.get_figheight()))
        save(fig, R.args.out, f'{name}_{key}')
        plt.close(fig)


def gallery_rows(*labels):
    """Rows of "GALLERY" by their label, its line breaks as spaces."""
    rows = {row[0].replace('\n', ' '): row for _, _, _, group in GALLERY for row in group}
    return tuple(rows[text] for text in labels)


#: the gallery in the time domain: the rows of "GALLERY" whose effect shows in the FID's magnitude
GALLERY_TIME = (('time', '#332288', None, gallery_rows(
    'Transients', 'Noise', 'Lorentzian broadening', 'Gaussian broadening', 'Truncation',
    'Spurious echo', 'Delayed replica')),)
#: a recipe's modules in the groups the pipeline figure adds them: (label, module names, colour)
STAGES = (('Lineshape and phase', ('frequency_shift', 'phase_shift', 'line_broadening',
                                   'eddy_current'), '#4B3FA0'),
          ('Background', ('macromolecules', 'baseline', 'residual_water'), '#0077BB'),
          ('Artefacts', ('artificial_peaks', 'spurious_echoes'), '#6CB0E0'),
          ('Noise', ('noise',), AUGMENTRUM))


def staged(R, samplers=None, recipe='all-two-thirds'):
    """
    A grid recipe built up group by group of "STAGES", each group's modules after the ones
    before (so that a draw's earlier steps stay as they were): [(condition, label, colour)],
    first its samplers alone (or *samplers*).
    """
    with open(os.path.join(R.args.exp, 'specs', f'{recipe}.json')) as f:
        spec = json.load(f)
    samplers = spec['samplers'] if samplers is None else samplers
    rows, modules = [(S.register_augment({'name': 'stage-0', 'samplers': samplers}),
                      'Coils and transients', BEST_SINGLE_COLOR)], []
    for k, (text, names, color) in enumerate(STAGES, 1):
        modules += [m for m in spec['modules'] if next(iter(m)) in names]
        rows.append((S.register_augment({'name': f'stage-{k}', 'samplers': samplers,
                                         'modules': list(modules)}), text, color))
    return rows


def paper_recipes(R, name, rows, draws=4, stem='sub-01_acq-01_vapor7_metab_PFL'):
    """
    Whole recipes on one in-vivo scan: a row per condition of *rows* (condition, label, colour),
    a column per random draw through its training pipeline; the scan as processed without
    augmentation grey, the draw's real part solid and its imaginary part dashed, each over its
    own maximum magnitude in the network's window.
    """
    import torch
    plt = paper_style()
    data, water, names, _ = S.load_scans([stem.split('_')[0]])
    i = list(names).index(stem)
    basis = S.load_basis(S.BASIS_DIR)
    first, last = basis.window()
    ppm = basis.ppm[first:last]
    torch.set_num_threads(8)

    def spectrum(cond, seed):
        path = os.path.join(R.args.exp, 'specs', f'{cond}.json')
        if os.path.isfile(path):
            S.register_augment(path)
        spec = np.fft.fft(S.process_scans(data[i:i + 1], water[i:i + 1], S.pipeline_spec(cond),
                                          'cpu', seed=seed).numpy()[0])[first:last]
        return spec / np.abs(spec).max()
    ref = spectrum('none', 0).real
    fig, axes = plt.subplots(len(rows), draws, figsize=(COL2, 0.85 * len(rows) + 0.75),
                             sharex=True, sharey=True, squeeze=False,
                             gridspec_kw=dict(wspace=0.04, hspace=0.14))
    for r, (cond, text, color) in enumerate(rows):
        for c in range(draws):
            spec, ax = spectrum(cond, 100 + c), axes[r, c]
            ax.plot(ppm, ref, color=REF, lw=1.9, zorder=1)
            ax.plot(ppm, spec.imag, color=color, lw=0.5, ls=DASH, alpha=0.55, zorder=2)
            ax.plot(ppm, spec.real, color=color, lw=0.75, zorder=3)
            ax.set_yticks([])
            ax.spines['left'].set_visible(False)
        axes[r, 0].set_ylabel(text, rotation=0, ha='right', va='center', labelpad=4)
    for c, ax in enumerate(axes[0]):
        ax.set_title(f'Draw {c + 1}', pad=3)
    axes[0, 0].set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
    axes[0, 0].set_ylim(-1.05, 1.25)
    for ax in axes[-1]:
        ax.set_xlabel('Chemical shift [ppm]')
    fig.legend(handles=[plt.Line2D([], [], color=REF, lw=1.9, label='Unaugmented'),
                        plt.Line2D([], [], color=INK, lw=0.9, label='Augmented'),
                        plt.Line2D([], [], color=INK, lw=0.6, ls=DASH, alpha=0.55,
                                   label='Imaginary part')],
               loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, axes[0, 0].get_position().y1 + 0.24 / fig.get_figheight()))
    save(fig, R.args.out, name)
    plt.close(fig)


#: the voxel positions of the in-vivo scans (code in the scan's name, label, colour) and ten
#: colours for the subjects (Tol's bright and muted)
REGIONS = (('PFL', 'Prefrontal cortex', '#4477AA'), ('PAR', 'Posterior frontal lobe', '#EE6677'),
           ('OCC', 'Occipital lobe', '#228833'))
MUTED = ('#332288', '#88CCEE', '#44AA99', '#117733', '#999933', '#DDCC77', '#CC6677', '#882255',
         '#AA4499', '#BBBBBB')
#: the strengths of a gallery row in an embedding: weak, medium, strong
SHADES = ('#A5D9D2', '#5DBFB3', '#00665E')


def scan_inputs(R, cond, seed, rows=None):
    """
    The network's input (real and imaginary part over its window, each spectrum over its own
    maximum magnitude) of the in-vivo scans (all, or those at *rows*) drawn through the training
    pipeline of *cond* with *seed*, each scan with its own parameters (one pass over several
    scans would give them all the same), (N, 2F); held in R for the figures that share draws.
    """
    import torch
    if not hasattr(R, 'scans'):
        R.scans, R.inputs = S.load_scans(), {}
    key = (cond, seed, rows)
    if key not in R.inputs:
        data, water = R.scans[:2]
        first, last = S.load_basis(S.BASIS_DIR).window()
        torch.set_num_threads(8)
        fids = [S.process_scans(data[i:i + 1], water[i:i + 1], S.pipeline_spec(cond), 'cpu',
                                seed=1000 * seed + i).numpy()
                for i in (range(len(data)) if rows is None else rows)]
        spec = np.fft.fft(np.concatenate(fids))[:, first:last]
        spec = spec / np.abs(spec).max(1, keepdims=True)
        R.inputs[key] = np.concatenate([spec.real, spec.imag], 1)
    return R.inputs[key]


def scan_draws(R, conds, draws, rows=None):
    """
    Every in-vivo scan (or those at *rows*) as processed without augmentation and *draws*
    augmented versions of it under each of *conds*, each drawn through the training pipeline
    itself: (scan names, (N, 2F) array, {condition: (draws, N, 2F) array}).
    """
    for cond in conds:
        path = os.path.join(R.args.exp, 'specs', f'{cond}.json')
        if os.path.isfile(path):
            S.register_augment(path)
    scans = scan_inputs(R, 'none', 0, rows)
    names = list(R.scans[2])
    return ([names[i] for i in rows] if rows is not None else names, scans,
            {c: np.stack([scan_inputs(R, c, 100 + k, rows) for k in range(draws)]) for c in conds})


def embed(features, perplexity=30):
    """t-SNE of the principal components that hold 95 % of the variance."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    return TSNE(perplexity=perplexity, init='pca', random_state=0).fit_transform(
        PCA(0.95).fit_transform(features))


def cloud(ax, xy, color, size=9, **kw):
    """Generated spectra in an embedding: filled, a thin dark edge."""
    ax.scatter(*xy.T, s=size, color=color, edgecolors=INK, linewidths=0.2, rasterized=True,
               **dict(dict(zorder=3), **kw))


def measured(ax, xy, size=17):
    """The scans as measured in an embedding: white, a dark edge, on top."""
    ax.scatter(*xy.T, s=size, color='white', edgecolors='black',
               linewidths=0.7 if size > 10 else 0.45, zorder=5)


def dots(plt, entries, scans=3.2):
    """Legend handles of an embedding: (label, colour), no colour for the measured scans (their
    marker *scans* points wide)."""
    return [plt.Line2D([], [], ls='', marker='o', ms=scans if c is None else 4.2,
                       mfc=c or 'white', mec='black' if c is None else INK,
                       mew=0.7 if c is None else 0.3, label=text) for text, c in entries]


def boxed(ax):
    """An embedding's panel among others: no ticks, a thin frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(REF)
        side.set_linewidth(0.6)
    ax.margins(0.06)


def strength(cond):
    """A condition's strength as SHORT words it: the bracket, or the whole label."""
    return SHORT[cond].rsplit('(', 1)[-1].rstrip(')') if '(' in SHORT[cond] else SHORT[cond]


def tsne_panels(titles, draw, entries, out, name, cols=5):
    """A boxed panel per title: draw(ax, k) puts its points; *entries* the legend above
    ("dots")."""
    plt = paper_style()
    rows = -(-len(titles) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(COL2, COL2 / cols * rows + 0.2 * rows + 0.35),
                             squeeze=False)
    for k, (ax, title) in enumerate(zip(axes.ravel(), titles)):
        draw(ax, k)
        ax.set_title(title, pad=3)
        boxed(ax)
    for ax in axes.ravel()[len(titles):]:
        ax.axis('off')
    fig.legend(handles=dots(plt, entries), loc='upper center', ncol=len(entries),
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()), h_pad=0.8, w_pad=0.5)
    save(fig, out, name)
    plt.close(fig)


def tsne_conditions(R, name, panels, draws=4, perplexity=30, each=False, cols=5):
    """
    Where the generated spectra lie among the in-vivo scans: one t-SNE embedding of every scan
    as processed without augmentation and of *draws* augmented versions of it under each
    condition of *panels* (condition, label, colour, marker), a panel per condition with its
    draws in its colour, the other panels' in light grey, the scans on top (<name>); with
    *each*, an embedding per condition of the scans and its own draws alone (<name>_each) and
    the joint embedding in one panel, a colour per condition (<name>_joint), too.
    """
    names, scans, aug = scan_draws(R, [c for c, *_ in panels], draws)
    n = len(names)
    flat = {c: a.reshape(-1, a.shape[-1]) for c, a in aug.items()}
    xy = embed(np.concatenate([scans] + [flat[c] for c, *_ in panels]), perplexity)
    titles = [text for _, text, *_ in panels]

    def joint(ax, k):
        own = slice(n * (1 + k * draws), n * (1 + (k + 1) * draws))
        ax.scatter(*xy[n:].T, s=1.5, color='#DDDDDD', linewidths=0, rasterized=True, zorder=1)
        cloud(ax, xy[own], panels[k][2], size=10)
        measured(ax, xy[:n], size=3.5)

    def alone(ax, k):
        own = embed(np.concatenate([scans, flat[panels[k][0]]]), perplexity)
        cloud(ax, own[n:], panels[k][2], size=10)
        measured(ax, own[:n], size=3.5)
    tsne_panels(titles, joint, [('Unaugmented', None), ('Augmented', MID),
                                ('Other panels', '#DDDDDD')], R.args.out, name, cols)
    if each:
        tsne_panels(titles, alone, [('Unaugmented', None), ('Augmented', MID)], R.args.out,
                    f'{name}_each', cols)
        tsne_single(R, f'{name}_joint', [
            (text, color, slice(n * (1 + k * draws), n * (1 + (k + 1) * draws)))
            for k, (_, text, color, _) in enumerate(panels)], xy, n)


def tsne_single(R, name, groups, xy, n, columns=1):
    """One embedding *xy* with the first *n* points the measured scans: the generated spectra
    in *groups* (label, colour, their rows of xy), the legend beside it."""
    plt = paper_style()
    fig, ax = plt.subplots(figsize=(COL2, 3.9))
    fig.subplots_adjust(left=0.07, right=0.66, bottom=0.11, top=0.98)
    for _, color, rows in groups:
        cloud(ax, xy[rows], color, size=12)
    measured(ax, xy[:n], size=6)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    grid(ax)
    ax.legend(handles=dots(plt, [('Unaugmented', None)] + [(t, c) for t, c, _ in groups]),
              loc='center left', bbox_to_anchor=(1.03, 0.5), ncol=columns)
    save(fig, R.args.out, name)
    plt.close(fig)


def tsne_augmented(R, name, cond, subjects_=('sub-01', 'sub-05', 'sub-09'), draws=30,
                   perplexity=10):
    """
    The generated spectra around the scans they come from: a t-SNE embedding of a scan per voxel
    position of each of *subjects_* as processed without augmentation and of *draws* versions
    of each drawn through the training pipeline of *cond* (condition, label, colour, marker);
    beside it the first subject's three scans (numbered in the embedding) with their draws as
    spectra, real part over the network's window.
    """
    from matplotlib import patheffects
    plt = paper_style()
    cond, _, color, _ = cond
    scan_inputs(R, 'none', 0)
    every = list(R.scans[2])
    rows = tuple(next(i for i, s in enumerate(every) if s.startswith(sub) and s.endswith(code))
                 for sub in subjects_ for code, _, _ in REGIONS)
    names, scans, aug = scan_draws(R, [cond], draws, rows)
    aug = aug[cond]
    n, half = len(names), scans.shape[1] // 2
    xy = embed(np.concatenate([scans, aug.reshape(-1, aug.shape[-1])]), perplexity)
    ppm = S.load_basis(S.BASIS_DIR).ppm[slice(*S.load_basis(S.BASIS_DIR).window())]
    fig = plt.figure(figsize=(COL2, 3.6))
    cells = fig.add_gridspec(len(REGIONS), 2, width_ratios=(1, 1.05), wspace=0.1, hspace=0.12,
                             left=0.07, right=0.98, bottom=0.115, top=0.93)
    ax = fig.add_subplot(cells[:, 0])
    cloud(ax, xy[n:], color, size=13)
    measured(ax, xy[:n], size=30)
    for k in range(len(REGIONS)):
        ax.annotate(str(k + 1), xy[k], xytext=(5, 5), textcoords='offset points', fontsize=8,
                    zorder=6,
                    path_effects=[patheffects.withStroke(linewidth=2, foreground='white')])
        sx = fig.add_subplot(cells[k, 1])
        for d in range(draws):
            sx.plot(ppm, aug[d, k, :half], color=color, lw=0.4, alpha=0.5, zorder=2)
        sx.plot(ppm, scans[k, :half], color='black', lw=0.9, zorder=3)
        sx.set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
        sx.set_yticks([])
        sx.spines['left'].set_visible(False)
        sx.text(0.01, 0.94, f'{k + 1}  {REGIONS[k][1]}', transform=sx.transAxes, ha='left',
                va='top')
        if k == 0:
            sx.set_title('Selected spectra', pad=3)
        if k < len(REGIONS) - 1:
            sx.tick_params(labelbottom=False)
    sx.set_xlabel('Chemical shift [ppm]')
    ax.set_title('t-SNE', pad=3)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    grid(ax)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.16 * np.ptp(ax.get_ylim()))
    ax.legend(handles=dots(plt, [('Unaugmented', None), ('Augmented', color)], scans=5.2),
              loc='upper right')
    save(fig, R.args.out, name)
    plt.close(fig)


def tsne_strength(R, name, labels, draws=3, perplexity=30, cols=5):
    """
    What a module's strength does to where its spectra lie: per row of "GALLERY" named in
    *labels* one t-SNE embedding of every in-vivo scan as processed without augmentation and of
    *draws* versions at each of the row's three strengths, weak to strong in "SHADES".
    """
    rows = gallery_rows(*labels)
    scan_inputs(R, 'none', 0)
    n = len(R.scans[2])
    found = []
    for r, (_, (where, build), values, _, _) in enumerate(rows):
        conds = [S.register_augment({'name': f'strength-{r}-{c}', where: build(value)})
                 for c, value in enumerate(values)]
        _, scans, aug = scan_draws(R, conds, draws)
        found.append(embed(np.concatenate([scans] + [aug[c].reshape(-1, scans.shape[1])
                                                     for c in conds]), perplexity))

    def draw(ax, k):
        for c, color in enumerate(SHADES):
            cloud(ax, found[k][n * (1 + c * draws):n * (1 + (c + 1) * draws)], color, size=10)
        measured(ax, found[k][:n], size=3.5)
    tsne_panels(labels, draw, [('Unaugmented', None)] + list(zip(('Weak', 'Medium', 'Strong'),
                                                                 SHADES)), R.args.out, name, cols)


def tsne_views(R, out, cond=COILS_TRANSIENTS, draws=8, perplexities=(5, 15, 30, 50)):
    """
    One set of generated spectra seen several ways: every in-vivo scan as processed without
    augmentation and *draws* versions of it under *cond*, embedded by t-SNE and coloured by the
    voxel position (<out>/regions) and by the subject (<out>/subjects) of the scan they come
    from, embedded at each of *perplexities* (<out>/perplexity), and by the first two principal
    components beside t-SNE (<out>/pca).
    """
    from sklearn.decomposition import PCA
    cond, _, color, _ = cond
    names, scans, aug = scan_draws(R, [cond], draws)
    n = len(names)
    features = np.concatenate([scans, aug[cond].reshape(-1, scans.shape[1])])
    scan = np.concatenate([np.arange(n)] * (draws + 1))
    drawn = np.arange(len(scan)) >= n
    xy = {p: embed(features, p) for p in perplexities}
    tsne_single(R, 'regions', [(text, c, drawn & np.array([names[i].endswith(code)
                                                           for i in scan]))
                               for code, text, c in REGIONS], xy[30], n)
    people = sorted({s.split('_')[0] for s in names})
    tsne_single(R, 'subjects', [(f'Subject {k + 1}', c, drawn & np.array(
        [names[i].startswith(sub) for i in scan])) for k, (sub, c) in enumerate(
            zip(people, MUTED))], xy[30], n)

    def draw(found):
        def put(ax, k):
            cloud(ax, found[k][n:], color, size=10)
            measured(ax, found[k][:n], size=3.5)
        return put
    entries = [('Unaugmented', None), ('Augmented', color)]
    tsne_panels([f'Perplexity {p}' for p in perplexities], draw([xy[p] for p in perplexities]),
                entries, out, 'perplexity', cols=len(perplexities))
    tsne_panels(['PCA', 't-SNE'], draw([PCA(2).fit_transform(features), xy[30]]), entries, out,
                'pca', cols=2)


def paper_pipeline(R, name, stem='sub-01_acq-01_vapor7_metab_PFL', coils=12, transients=8,
                   recipe='all-full', seed=119):
    """
    One in-vivo scan followed through the training pipeline, a panel per step with the step
    before it in grey: one coil's spectrum of one transient as acquired, the scan with every
    coil and transient combined, the two samplers (*coils* of the coils, then *transients* of
    the transients too), then the modules of the grid's *recipe* group by group ("staged"), the
    same draw (*seed*) throughout. Real part over the network's window, each spectrum over its own maximum
    magnitude, as the network normalises its input.
    """
    plt = paper_style()
    data, water, names, _ = S.load_scans([stem.split('_')[0]])
    i = list(names).index(stem)
    basis = S.load_basis(S.BASIS_DIR)
    first, last = basis.window()
    ppm = basis.ppm[first:last]

    def spectrum(cond):
        spec = np.fft.fft(S.process_scans(data[i:i + 1], water[i:i + 1], S.pipeline_spec(cond),
                                          'cpu', seed=seed).numpy()[0])[first:last]
        return spec.real / np.abs(spec).max()
    raw = np.fft.fft(np.asarray(data[i][:]).reshape(len(basis.t), -1, 32)[:, :, 0],
                     axis=0)[first:last]
    raw = raw[:, np.abs(raw).max(0).argmax()]
    peak = raw[np.abs(raw).argmax()]
    draw = [{'coil_sampling': {'per_sample': True, 'n_coils': [coils, coils]}}]
    both = draw + [{'average_sampling': {'per_sample': True,
                                         'n_averages': [transients, transients]}}]
    steps = [('Raw coil', 'One coil, one transient',
              (raw * np.conj(peak)).real / np.abs(peak) ** 2, NONE_COLOR),
             ('Combined scan', '32 coils, 32 transients', spectrum('none'), NONE_COLOR),
             ('Coil sampling', f'{coils} of 32 coils',
              spectrum(S.register_augment({'name': 'pipeline-coils', 'samplers': draw})),
              BEST_SINGLE_COLOR)]
    for (cond, _, _), (text, note) in zip(staged(R, both, recipe), (
            ('Transient sampling', f'{transients} of 32 transients'),
            ('Lineshape, phase', 'Frequency, phase,\nbroadening, eddy currents'),
            (STAGES[1][0], 'Macromolecules,\nbaseline, residual water'),
            (STAGES[2][0], 'Peaks, echoes'), (STAGES[3][0], 'The network\'s input'))):
        steps.append((text, note, spectrum(cond),
                      BEST_SINGLE_COLOR if cond == 'stage-0' else AUGMENTRUM))
    fig, axes = plt.subplots(2, 4, figsize=(COL2, 3.3), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.06, hspace=0.3))
    for k, (ax, (text, note, spec, color)) in enumerate(zip(axes.ravel(), steps)):
        if k:
            ax.plot(ppm, steps[k - 1][2], color=REF, lw=1.6, zorder=1)
        ax.plot(ppm, spec, color=color, lw=0.75, zorder=2)
        ax.set_title(f'{k + 1}  {text}', loc='left', pad=3)
        ax.text(0.98, 0.97, note, transform=ax.transAxes, ha='right', va='top')
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
    axes[0, 0].set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
    axes[0, 0].set_ylim(top=1.55)
    for ax in axes[-1]:
        ax.set_xlabel('Chemical shift [ppm]')
    fig.legend(handles=[plt.Line2D([], [], color=REF, lw=1.6, label='Step before'),
                        plt.Line2D([], [], color=NONE_COLOR, lw=0.9, label='Acquired'),
                        plt.Line2D([], [], color=BEST_SINGLE_COLOR, lw=0.9, label='Samplers'),
                        plt.Line2D([], [], color=AUGMENTRUM, lw=0.9, label='Modules')],
               loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, axes[0, 0].get_position().y1 + 0.24 / fig.get_figheight()))
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_spectra(R, name):
    """
    Every in-vivo scan as processed without augmentation, with their mean: the real part over
    the network's window, each spectrum over its own maximum magnitude, as in "paper_pipeline".
    """
    plt = paper_style()
    data, water, _, _ = S.load_scans()
    basis = S.load_basis(S.BASIS_DIR)
    first, last = basis.window()
    spec = np.fft.fft(np.concatenate([
        S.process_scans(data[i:i + 1], water[i:i + 1], S.pipeline_spec('none'), 'cpu').numpy()
        for i in range(len(data))]))[:, first:last]
    spec = spec.real / np.abs(spec).max(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(2.6, 1.7))
    ax.plot(basis.ppm[first:last], spec.T, color=REF, lw=0.4, alpha=0.6)
    ax.plot(basis.ppm[first:last], spec.mean(0), color='black', lw=1.0)
    ax.set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
    ax.set_xlabel('Chemical shift [ppm]', fontsize=6)
    ax.tick_params(labelsize=6)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.legend(handles=[plt.Line2D([], [], color=REF, lw=0.8, label=f'{len(spec)} scans'),
                       plt.Line2D([], [], color='black', lw=1.0, label='Mean')], loc='upper right',
              fontsize=6)
    save(fig, R.args.out, name)
    plt.close(fig)


def naa_peak(fids, basis, points=2 ** 15):
    """Each processed scan's NAA singlet, the FID zero-filled to *points*: its position (ppm) and
    its linewidth (Hz): twice the half width at half height on the upfield side, where no other
    peak leans on it, the real part phased at the peak; nan where it never falls to half height."""
    dt = float(basis.t[1] - basis.t[0])
    hz = np.fft.fftfreq(points, d=dt)
    ppm = basis.ppm[0] + hz * (basis.ppm[1] - basis.ppm[0]) * len(basis.t) * dt
    near = np.where((ppm >= S.PPM_NAA[0] - 0.3) & (ppm <= S.PPM_NAA[1]))[0]
    near = near[np.argsort(ppm[near])]
    spec, ppm = np.fft.fft(fids, n=points, axis=-1)[:, near], ppm[near]
    first = int(np.searchsorted(ppm, S.PPM_NAA[0]))
    out = []
    for s in spec:
        k = first + np.abs(s[first:]).argmax()
        high = (s * np.exp(-1j * np.angle(s[k]))).real >= np.abs(s[k]) / 2
        half = np.argmin(high[k::-1])
        out.append((ppm[k], (2 * half - 1) / (points * dt) if half else np.nan))
    return np.array(out).T


def paper_coverage(R, name, draws=8, least=20.0):
    """
    What the augmented spectra cover: the NAA SNR, linewidth ("naa_peak") and peak position of
    every in-vivo scan as processed without augmentation and of *draws* augmented
    versions of it under the grid's combinations, each drawn through the training pipeline
    itself with its own parameters. Box: quartiles, line: median, whiskers: 5th to 95th
    percentile; shaded: the range of the in-vivo scans. Each draw is measured with the
    amplitudes of its added baseline and spurious echo at zero (ranged zeros keep every other
    draw): the noise estimate would count the baseline as noise and an echo beside the peak
    would be measured in its place. Linewidth and position only where the SNR is at least
    *least* (below it the peak is lost in the noise).
    """
    plt = paper_style()
    data, water, _, _ = S.load_scans()
    basis = S.load_basis(S.BASIS_DIR)
    zero = {'baseline': lambda v: dict(v, baseline_frac=[0.0, 0.0]),
            'spurious_echoes': lambda v: dict(v, echoes=[dict(e, amp=[0.0, 0.0])
                                                         for e in v['echoes']])}

    def measure(cond, seed):
        fids = np.concatenate([S.process_scans(data[i:i + 1], water[i:i + 1],
                                               S.pipeline_spec(cond), 'cpu', seed=seed + i).numpy()
                               for i in range(len(data))])
        snr = S.scan_snr(fids, basis.ppm)
        where, width = naa_peak(fids, basis)
        seen = np.where(snr >= least, 1.0, np.nan)
        return np.array([snr, width * seen, where * seen])
    rows = [('Unaugmented', NONE_COLOR, measure('none', 0))]
    for cond, text, color, _ in (GRID_NETS[1], GRID_NETS[2], GRID_NETS[4]):
        with open(os.path.join(R.args.exp, 'specs', f'{cond}.json')) as f:
            spec = json.load(f)
        plain = S.register_augment(dict(spec, name=cond + '-plain', modules=[
            {k: zero.get(k, dict)(v) for k, v in m.items()} for m in spec['modules']]))
        rows.append((text, color, np.concatenate(
            [measure(plain, 1000 * (k + 1)) for k in range(draws)], 1)))
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 0.42 * len(rows) + 0.75), sharey=True)
    jitter = np.random.default_rng(0)
    for k, (ax, xlabel) in enumerate(zip(axes, (
            'NAA SNR', 'NAA linewidth [Hz]', 'NAA peak position [ppm]'))):
        ax.axvspan(np.nanmin(rows[0][2][k]), np.nanmax(rows[0][2][k]), color=TOOL_BAND, lw=0,
                   zorder=0)
        for y, (_, color, values) in enumerate(rows):
            v = values[k][np.isfinite(values[k])]
            q5, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
            ax.scatter(v, y + 0.2 + 0.12 * jitter.uniform(-1, 1, len(v)), s=1.6, color=color,
                       alpha=0.35, linewidths=0, rasterized=True, zorder=2)
            ax.plot([q5, q95], [y - 0.16, y - 0.16], color=color, lw=1.0, zorder=3)
            ax.add_patch(plt.Rectangle((q25, y - 0.28), q75 - q25, 0.24, facecolor=color,
                                       edgecolor=color, lw=1.0, alpha=0.35, zorder=3))
            ax.plot([q50, q50], [y - 0.28, y - 0.04], color=color, lw=1.4, zorder=4)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        grid(ax, 'x')
    axes[0].set_xscale('log')
    axes[2].invert_xaxis()
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows])
    for tick, (_, color, _) in zip(axes[0].get_yticklabels(), rows):
        tick.set_color(color)
    axes[0].set_ylim(len(rows) - 0.45, -0.55)
    fig.tight_layout(w_pad=1.0)
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_distributions(R, n, name):
    """Per-spectrum MOSAE on the test set: the tools, no augmentation and every main-paper
    condition at *n* subjects; box: quartiles, whiskers: 5th-95th percentile, dot: mean."""
    plt = paper_style()
    rows = [(text, R.tool(m), color, True) for m, text, color, _ in PAPER_TOOLS]
    rows.append(('No augmentation', R.net('none', n), NONE_COLOR, False))
    rows += [(text, R.net(c, n), color, False) for _, m in MAIN_GROUPS for c, text, color, _ in m]
    fig, ax = plt.subplots(figsize=(COL2 - 0.3, 0.24 * len(rows) + 0.6))
    for y, (text, con, color, tool) in enumerate(rows):
        e = R.spectrum_mosae(con)
        q5, q25, q50, q75, q95 = np.percentile(e, [5, 25, 50, 75, 95])
        ax.plot([q5, q95], [y, y], color=color, lw=1.0, zorder=2)
        ax.add_patch(plt.Rectangle((q25, y - 0.3), q75 - q25, 0.6, facecolor='white' if tool
                                   else color, edgecolor=color, lw=1.0, alpha=1 if tool else 0.35,
                                   zorder=3))
        ax.plot([q50, q50], [y - 0.3, y + 0.3], color=color, lw=1.4, zorder=4)
        ax.plot(e.mean(), y, 'o', color=color, ms=3.2, mec='white', mew=0.4, zorder=5)
    ax.axhline(len(PAPER_TOOLS) - 0.5, color=REF, lw=0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    for tick, (_, _, color, _) in zip(ax.get_yticklabels(), rows):
        tick.set_color(color)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(f'MOSAE per test spectrum, networks at {subjects(n)}')
    grid(ax, 'x')
    save(fig, R.args.out, name)
    plt.close(fig)


def paper_selection_check(R, name):
    """Model selection: every run's selection-set MOSAE (what picks its checkpoint and the
    screen's strengths) against its test MOSAE; Pearson r and Spearman rho."""
    from scipy.stats import spearmanr
    plt = paper_style()
    x, y = [], []
    for key in R.runs():
        with open(os.path.join(R.run_dir(*key), 'result.json')) as f:
            r = json.load(f)
        x.append(r['selected_mosae'])
        y.append(r['test'][R.args.weights]['mosae'])
    x, y = np.array(x), np.array(y)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.scatter(x, y, s=9, color=AUGMENTRUM, edgecolors=INK, linewidths=0.2, zorder=3)
    k, b = np.polyfit(x, y, 1)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, k * xs + b, color=INK, lw=1.0, zorder=2)
    ax.text(0.04, 0.96, f'r {num(np.corrcoef(x, y)[0, 1])}\n'
                        f'ρ {num(spearmanr(x, y).statistic)}\n{len(x)} runs',
            transform=ax.transAxes, ha='left', va='top')
    ax.set_xlabel('Selection-set MOSAE')
    ax.set_ylabel('Test-set MOSAE')
    grid(ax)
    save(fig, R.args.out, name)
    plt.close(fig)


#**********#
#   grid   #
#**********#
#: the grid's conditions in a few words, where TERSE says too little or nothing
GRID_TERSE = dict(TERSE, **{
    'all-full': 'All augmentations', 'all-two-thirds': 'All, two thirds',
    'all-one-third': 'All, one third',
    'noise-snr60': 'SNR 60–330', 'noise-snr30': 'SNR 30–330', 'noise-coils': 'Raw coils',
    'frequency_shift-x4': 'Frequency shift', 'phase-zero-x4': 'Zero-order phase',
    'phase-first-x4': 'First-order phase', 'phase-both-x4': 'Zero + first order',
    'broadening-narrowing': 'Narrowing', 'spurious_echoes-hybrid': 'Hybrid echo',
    'spurious_echoes-echo-amp0p1': 'Echo', 'spurious_echoes-replica-amp0p2': 'Replica',
    'eddy_current-x2': 'Eddy, synthetic', 'eddy_current-water': 'Eddy, own waters',
    'artificial_peaks-x4': 'Peaks, Lorentzian', 'artificial_peaks-voigt-phase-x4':
    'Peaks, Voigt + phase', 'residual_water-turco-x2': 'Water, Turco',
    'residual_water-lobes-x2': 'Water, three lobes'})
#: the grid's headline networks: (condition, label, colour, marker)
GRID_NETS = (('none', 'No augmentation', NONE_COLOR, 'o'),
             ('sampling-best', 'Coils + transients', BEST_SINGLE_COLOR, 's'),
             ('all-one-third', 'All, one third', '#A5D9D2', 'v'),
             ('all-two-thirds', 'All, two thirds', '#5DBFB3', '^'),
             ('all-full', 'All augmentations', AUGMENTRUM, 'o'))
NET_STYLE = {c: (color, marker) for c, _, color, marker in GRID_NETS}
NS = tuple(range(1, 9))


def fold_scores(R, cond, n, key):
    """A grid condition's test *key* (at --weights) at *n* subjects, over the folds that finished."""
    out = []
    for fold in S.GRID_FOLDS:
        path = os.path.join(R.run_dir(cond, n, fold), 'result.json')
        if os.path.isfile(path):
            with open(path) as f:
                out.append(json.load(f)['test'][R.args.weights][key])
    return np.asarray(out, float)


def fold_band(ax, x, values, color, marker=None, ms=3.4, lw=1.2):
    """Fold means (one array of folds per x) with a +-SE band; returns the last mean."""
    stats = np.array([mean_se(v) if len(v) else (np.nan, np.nan) for v in values])
    m, se = stats[:, 0], stats[:, 1]
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.18, lw=0, zorder=2)
    ax.plot(x, m, '-', marker=marker, color=color, ms=ms, lw=lw, mec='white', mew=0.4, zorder=3)
    return m[~np.isnan(m)][-1] if np.any(~np.isnan(m)) else np.nan


def grid_accuracy(R, metric, ylabel, name):
    """The grid's headline networks against the training subjects, mean over the folds with a
    +-SE band, the tools dashed."""
    plt = paper_style()
    fig, ax = plt.subplots(figsize=(COL2 + 0.75, 3.4))
    fig.subplots_adjust(right=0.78)
    items = []
    for m, text, color, _ in PAPER_TOOLS:
        y = tool_score(R, m, metric)
        ax.axhline(y, xmax=0.96, color=color, lw=1.2, ls=DASH, zorder=1)
        items.append((y, text, color))
    for cond, text, color, marker in GRID_NETS:
        end = fold_band(ax, NS, [fold_scores(R, cond, n, metric) for n in NS], color, marker)
        items.append((end, text, color))
    lo, hi = ax.get_ylim()
    side_labels(ax, [i for i in items if np.isfinite(i[0])], 8.75, 0.05 * (hi - lo), x_from=8.15)
    ax.set_xlim(0.7, 8.3)
    ax.set_xticks(NS)
    ax.set_xlabel('In vivo training subjects')
    ax.set_ylabel(ylabel)
    grid(ax, 'y')
    save(fig, R.args.out, name)
    plt.close(fig)


def grid_groups():
    """[(family, [(condition, label, colour, marker)])] of the grid, as svs_ablation groups it."""
    return [(family, [(c, GRID_TERSE[c], *NET_STYLE.get(c, st))
                      for c, st in zip(members, VARIANT_STYLE)])
            for family, members in S.GRID_FAMILIES.items()]


def grid_families(R, metric, ylabel, name):
    """Every grid condition against the training subjects, one panel per family, mean over the
    folds with a +-SE band, no augmentation in every panel."""
    def draw(ax, c, color, marker):
        return fold_band(ax, NS, [fold_scores(R, c, n, metric) for n in NS], color, marker,
                         ms=3, lw=1.1)
    tools = [tool_score(R, m, metric) for m, *_ in PAPER_TOOLS]
    family_panels(R, draw, 'In vivo training subjects', ylabel, name, 9.2,
                  band=(min(tools), max(tools)), xlim=(NS[0] - 0.4, NS[-1] + 0.4), xticks=NS,
                  groups=grid_groups(), label_from=NS[-1] + 0.15)


def grid_gain(R, name):
    """
    What each grid condition gains over no augmentation, fold by fold (the same held-out subjects):
    MOSAE in percent (left, lower is better) and mean CCC (right, higher is better); mean over
    the folds +- SE, open at 1 subject, filled at 8.
    """
    from matplotlib.lines import Line2D
    plt = paper_style()
    rows, y, ypos = [], 0.0, {}
    for family, members in grid_groups():
        rows.append((y, family))
        y += 1
        for c, text, color, _ in members:
            ypos[c] = (y, text, color)
            y += 1
        y += 0.35
    fig, axes = plt.subplots(1, 2, figsize=(COL2, min(0.16 * y + 0.75, 9.0)), sharey=True)
    for ax, metric, xlabel, change in (
            (axes[0], 'mosae', 'MOSAE against no augmentation [%]\n← better',
             lambda v, b: 100 * (v - b) / b),
            (axes[1], 'ccc_mean', 'Mean CCC against no augmentation\nbetter →',
             lambda v, b: v - b)):
        for c, (yy, _, color) in ypos.items():
            for n, filled, dy in ((1, False, -0.15), (8, True, 0.15)):
                v, b = fold_scores(R, c, n, metric), fold_scores(R, 'none', n, metric)
                k = min(len(v), len(b))
                if not k:
                    continue
                m, se = mean_se(change(v[:k], b[:k]))
                ax.errorbar(m, yy + dy, xerr=se, fmt='o', color=color, ms=3.6,
                            mfc=color if filled else 'white', mec=color if filled else color,
                            mew=1.0, elinewidth=0.9, capsize=0, zorder=3)
        ax.axvline(0, color=NONE_COLOR, lw=0.9, zorder=1)
        ax.set_xlabel(xlabel)
        grid(ax, 'x')
    for yy, family in rows:
        axes[0].text(0.0, yy, family, transform=axes[0].get_yaxis_transform(), ha='left',
                     va='center', fontweight='bold')
    axes[0].set_yticks([v[0] for v in ypos.values()])
    axes[0].set_yticklabels([v[1] for v in ypos.values()])
    for tick, (_, _, color) in zip(axes[0].get_yticklabels(), ypos.values()):
        tick.set_color(color)
    axes[0].set_ylim(y - 0.2, -0.7)
    for ax in axes:
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    fig.legend(handles=[
        Line2D([], [], ls='none', marker='o', mfc='white', color=INK, mew=1.0, ms=3.6,
               label=subjects(1)),
        Line2D([], [], ls='none', marker='o', color=INK, ms=3.6, label=subjects(8)),
        Line2D([], [], color=INK, lw=0.9, label='Standard error')],
        loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / fig.get_figheight()), w_pad=1.5)
    save(fig, R.args.out, name)
    plt.close(fig)


def grid_convergence(R, n, name, bins=60):
    """Selection-set MOSAE over training at *n* subjects (median per log-spaced bin, then the mean
    over the folds with a +-SE band), every grid condition, one panel per family."""
    import pandas as pd
    curves = {}

    def curve(c):
        if c not in curves:
            folds = []
            for fold in S.GRID_FOLDS:
                path = os.path.join(R.run_dir(c, n, fold), 'curve.csv')
                if os.path.isfile(path):
                    d = pd.read_csv(path).dropna(subset=['sel_mosae'])
                    folds.append(d.set_index('step')['sel_mosae'])
            if not folds:
                curves[c] = None
                return None
            d = pd.concat(folds, axis=1).dropna()
            b = np.digitize(d.index, np.geomspace(d.index.min(), d.index.max() + 1, bins))
            g = d.groupby(b).median()
            curves[c] = (d.index.to_series().groupby(b).median().values, g.values)
        return curves[c]

    def draw(ax, c, color, marker):
        cv = curve(c)
        if cv is None:
            return np.nan
        steps, per_fold = cv
        return fold_band(ax, steps, list(per_fold), color, lw=1.1, ms=0)
    shown = [cv for cv in (curve(c) for c in S.GRID) if cv is not None]
    late = np.concatenate([v[s >= 1e4].mean(1) for s, v in shown if np.any(s >= 1e4)] or
                          [v.mean(1) for _, v in shown])
    lo, hi = late.min(), late.max()
    family_panels(R, draw, 'Training steps', 'Selection MOSAE', name, 4e6, xlog=True,
                  xlim=(1e3, 2.2e6), xticks=10.0 ** np.arange(3, 7),
                  ylim=(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)),
                  groups=grid_groups(), label_from=S.GRID_STEPS)


def grid_table(R, name):
    """Every grid condition at every number of subjects: folds finished, MOSAE and mean CCC as
    mean +- SE over the folds (CSV)."""
    rows = []
    for family, members in [('Reference', [('none', GRID_TERSE['none'])])] + [
            (f, [(c, t) for c, t, *_ in m]) for f, m in grid_groups()]:
        for c, text in members:
            for n in NS:
                mo, cc = fold_scores(R, c, n, 'mosae'), fold_scores(R, c, n, 'ccc_mean')
                row = dict(family=family, condition=c, label=text, subjects=n, folds=len(mo))
                for key, v in (('mosae', mo), ('ccc_mean', cc)):
                    row[key], row[f'{key}_se'] = mean_se(v) if len(v) else (np.nan, np.nan)
                rows.append(row)
    os.makedirs(R.args.out, exist_ok=True)
    path = os.path.join(R.args.out, f'{name}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path)


#: the grid's families by what they model, each group in one hue (those of MAIN_GROUPS)
HUES = (('Sampling, noise and combinations', '#009988', ('Sampling', 'Combinations', 'Noise')),
        ('Frequency, phase and lineshape', '#4B3FA0', ('Frequency and phase', 'Line broadening')),
        ('Background and artefacts', '#0077BB', ('Baseline', 'Macromolecules', 'Corruptions',
                                                 'Other artifacts')))
#: the networks of the figures that show a few: no augmentation, coils + transients, all
HEADLINE = (GRID_NETS[0], GRID_NETS[1], GRID_NETS[4])


def grid_change(R, cond, n, metric):
    """A grid condition against no augmentation at *n* subjects, fold by fold (the same held-out
    subjects): MOSAE in percent, anything else as a difference."""
    v, b = fold_scores(R, cond, n, metric), fold_scores(R, 'none', n, metric)
    k = min(len(v), len(b))
    return 100 * (v[:k] - b[:k]) / b[:k] if metric == 'mosae' else v[:k] - b[:k]


def grid_headline(R, name):
    """The grid in one look: MOSAE and mean CCC against the training subjects without
    augmentation, with coils + transients and with all augmentations (mean over the folds, band
    +-SE), the three tools' range shaded."""
    from matplotlib.patches import Patch
    plt = paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.55))
    for ax, metric, ylabel in ((axes[0], 'mosae', 'MOSAE\n← better'),
                               (axes[1], 'ccc_mean', "Lin's CCC, mean over metabolites\nbetter →")):
        tools = [tool_score(R, m, metric) for m, *_ in PAPER_TOOLS]
        ax.axhspan(min(tools), max(tools), color=TOOL_BAND, lw=0, zorder=0)
        for cond, _, color, marker in HEADLINE:
            fold_band(ax, NS, [fold_scores(R, cond, n, metric) for n in NS], color, marker)
        ax.set_xticks(NS)
        ax.set_xlabel('In vivo training subjects')
        ax.set_ylabel(ylabel)
        grid(ax, 'y')
    handles = [plt.Line2D([], [], color=color, marker=marker, lw=1.2, ms=3.4, mec='white',
                          mew=0.4, label=text) for _, text, color, marker in HEADLINE]
    handles.append(Patch(color=TOOL_BAND, label='Fitting tools'))
    fig.legend(handles=handles, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.5)
    save(fig, R.args.out, name)
    plt.close(fig)


def grid_ranking(R, name):
    """
    Every grid condition by what it gains over no augmentation at 1 subject, the largest gain in
    MOSAE on top: MOSAE in percent (left) and mean CCC (right), mean over the folds +- SE; bar:
    1 subject, dot: 8 subjects; a hue per group of "HUES".
    """
    from matplotlib.patches import Patch
    plt = paper_style()
    rows = [(c, f'{family}: {text}', color) for _, color, families in HUES
            for family, members in grid_groups() if family in families for c, text, *_ in members]
    rows.sort(key=lambda row: grid_change(R, row[0], 1, 'mosae').mean())
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 0.17 * len(rows) + 1.05), sharey=True)
    for ax, metric, xlabel in ((axes[0], 'mosae', 'MOSAE against no augmentation [%]\n← better'),
                               (axes[1], 'ccc_mean', 'Mean CCC against no augmentation\nbetter →')):
        for y, (c, _, color) in enumerate(rows):
            m, se = mean_se(grid_change(R, c, 1, metric))
            ax.barh(y, m, height=0.66, color=color, alpha=0.4, lw=0, zorder=2)
            ax.plot([m - se, m + se], [y, y], color=color, lw=0.9, zorder=3)
            m, se = mean_se(grid_change(R, c, 8, metric))
            ax.errorbar(m, y, xerr=se, fmt='o', color=color, ms=3.2, mec='white', mew=0.4,
                        elinewidth=0.9, zorder=4)
        ax.axvline(0, color=NONE_COLOR, lw=0.9, zorder=1)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        grid(ax, 'x')
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[1] for r in rows])
    for tick, (_, _, color) in zip(axes[0].get_yticklabels(), rows):
        tick.set_color(color)
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    fig.legend(handles=[
        Patch(color=INK, alpha=0.4, lw=0, label=subjects(1)),
        plt.Line2D([], [], ls='', marker='o', color=INK, ms=3.2, label=subjects(8)),
        plt.Line2D([], [], color=INK, lw=0.9, label='Standard error')],
        loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / fig.get_figheight()), w_pad=1.5)
    save(fig, R.args.out, name)
    plt.close(fig)


def grid_matrix(R, name):
    """
    The whole grid: every condition (rows, by family) at every number of training subjects
    (columns) against no augmentation on the same folds, MOSAE in percent (left) and mean CCC
    (right), mean over the folds; the value in the cell, blue better, red worse (Tol's BuRd).
    """
    from matplotlib.colors import LinearSegmentedColormap
    plt = paper_style()
    rows = [(c, f'{family}: {text}') for family, members in grid_groups()
            for c, text, *_ in members]
    ends = np.cumsum([len(members) for _, members in grid_groups()])[:-1]
    cmap = LinearSegmentedColormap.from_list('BuRd', BURD)
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 0.165 * len(rows) + 0.75), sharey=True)
    for ax, metric, lim, title in ((axes[0], 'mosae', 25.0, 'MOSAE against no augmentation [%]'),
                                   (axes[1], 'ccc_mean', 0.25,
                                    'Mean CCC against no augmentation')):
        v = np.array([[grid_change(R, c, n, metric).mean() for n in NS] for c, _ in rows])
        worse = v if metric == 'mosae' else -v
        ax.imshow(worse, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
        for i in range(len(rows)):
            for j in range(len(NS)):
                ax.text(j, i, num(v[i, j], 0).rstrip('.') if metric == 'mosae'
                        else num(v[i, j]).replace('0.', '.', 1), ha='center', va='center',
                        fontsize=5.8, color='white' if abs(worse[i, j]) > 0.75 * lim else INK)
        for end in ends:
            ax.axhline(end - 0.5, color='white', lw=2.5)
        ax.set_xticks(range(len(NS)))
        ax.set_xticklabels(NS)
        ax.set_xlabel('In vivo training subjects')
        ax.set_title(title, fontsize=7.5, pad=4)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([text for _, text in rows])
    fig.tight_layout(w_pad=0.8)
    save(fig, R.args.out, name)
    plt.close(fig)


def grid_metabolites(R, name, ns=(1, 8)):
    """
    What augmentation does per metabolite: Lin's CCC (mean over the folds) of the headline
    networks at each of *ns* subjects, a row per metabolite (by mean concentration), a line from
    no augmentation to coils + transients; the three tools' range as a bar.
    """
    from matplotlib.patches import Patch
    plt = paper_style()
    ts = R.ts
    mets = [ts.names[i] for i in np.argsort(-ts.concentrations.mean(0))
            if ts.names[i] not in S.MM_NAMES]
    tools = np.array([[S.concentration_metrics(R.tool(m), ts.concentrations, ts.names)[
        f'ccc_{x}'] for x in mets] for m, *_ in PAPER_TOOLS])
    y = np.arange(len(mets))
    fig, axes = plt.subplots(1, len(ns), figsize=(COL2, 0.2 * len(mets) + 0.95), sharex=True,
                             sharey=True)
    for ax, n in zip(axes, ns):
        ax.barh(y, tools.max(0) - tools.min(0), left=tools.min(0), height=0.62, color=TOOL_BAND,
                lw=0, zorder=1)
        v = [np.array([fold_scores(R, c, n, f'ccc_{x}').mean() for x in mets])
             for c, *_ in HEADLINE]
        ax.hlines(y, v[0], v[1], color=REF, lw=0.9, zorder=2)
        for values, (_, _, color, marker) in zip(v, HEADLINE):
            ax.plot(values, y, ls='', marker=marker, color=color, ms=3.8, mec='white', mew=0.4,
                    zorder=3)
        ax.set_title(subjects(n), pad=3)
        ax.set_xlabel("Lin's CCC")
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        grid(ax, 'x')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label(m) for m in mets])
    axes[0].set_ylim(len(mets) - 0.4, -0.6)
    handles = [plt.Line2D([], [], ls='', marker=marker, color=color, ms=3.8, label=text)
               for _, text, color, marker in HEADLINE]
    handles.append(Patch(color=TOOL_BAND, label='Fitting tools'))
    fig.legend(handles=handles, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / fig.get_figheight()), w_pad=1.2)
    save(fig, R.args.out, name)
    plt.close(fig)


def grid_scatter(R, n, name, mets=('Glu', 'Gln', 'GSH', 'Lac', 'sI', 'GABA')):
    """Estimated against true concentrations of *mets* on the MOSAE scale, every test spectrum a
    dot: LCModel and the headline networks of fold 0 at *n* subjects (rows)."""
    from matplotlib.patheffects import withStroke
    plt = paper_style()
    rows = [(PAPER_TOOLS[1][1], R.tool(PAPER_TOOLS[1][0]), PAPER_TOOLS[1][2])]
    rows += [('\n'.join(text.rsplit(' ', 1)), R.net(c, n), color)
             for c, text, color, _ in HEADLINE]
    fig, axes = plt.subplots(len(rows), len(mets), figsize=(COL2, 0.96 * len(rows) + 0.45),
                             sharex='col', sharey='col')
    for r, (text, con, color) in enumerate(rows):
        y, y_hat = R.on_scale(con)
        for c, met in enumerate(mets):
            ax, i = axes[r, c], R.ts.names.index(met)
            lo, hi = np.percentile(y[:, i], [0.5, 99.5])
            lim = (lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
            ax.plot(lim, lim, color=REF, lw=0.8, zorder=1)
            ax.scatter(y[:, i], y_hat[:, i], s=1.5, color=color, alpha=0.3, lw=0, rasterized=True,
                       zorder=2)
            ax.text(0.05, 0.96, f'CCC {num(S.lin_ccc(y[:, i], y_hat[:, i]))}',
                    transform=ax.transAxes, ha='left', va='top', fontsize=6.5, zorder=4,
                    path_effects=[withStroke(linewidth=1.8, foreground='white')])
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect('equal')
            ax.locator_params(nbins=3)
            if r == 0:
                ax.set_title(label(met), pad=3)
        axes[r, 0].set_ylabel(text)
    fig.supxlabel('True concentration [MOSAE scale]', fontsize=7.5)
    fig.supylabel('Estimated concentration', fontsize=7.5)
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    save(fig, R.args.out, name)
    plt.close(fig)


def concordance(y, y_hat):
    """Lin's CCC of each column with what it is made of: (the CCC, Pearson's r, the estimates'
    spread over the truth's), an array each."""
    out = []
    for a, b in zip(y.T, y_hat.T):
        spread = b.std() / a.std()
        out.append((S.lin_ccc(a, b), np.corrcoef(a, b)[0, 1] if spread else 0.0, spread))
    return np.array(out).T


def grid_concordance(R, name, pair=(GRID_NETS[1], GRID_NETS[4]), ns=(1, 8)):
    """
    What moves the CCC between the headline networks: per network Lin's CCC, Pearson's r and the
    estimates' spread over the truth's, the mean over the metabolites and the folds, at each of
    *ns* subjects (left); per metabolite (by mean concentration) the CCC of the two networks of
    *pair* at the first of *ns* (right).
    """
    plt = paper_style()
    ts = R.ts
    mets = [ts.names[i] for i in np.argsort(-ts.concentrations.mean(0))
            if ts.names[i] not in S.MM_NAMES]
    cols = [ts.names.index(m) for m in mets]

    def parts(cond, n):
        return np.mean([concordance(*(v[:, cols] for v in R.on_scale(R.net(cond, n, fold))))
                        for fold in S.GRID_FOLDS], 0)
    fig, axes = plt.subplots(1, len(ns) + 1, figsize=(COL2, 3.3),
                             gridspec_kw=dict(width_ratios=[1] * len(ns) + [1.25]))
    x = np.arange(len(GRID_NETS))
    for ax, n in zip(axes, ns):
        found = np.array([parts(c, n).mean(1) for c, *_ in GRID_NETS])
        for k, (text, marker, ls) in enumerate((("Lin's CCC", 'o', '-'), ("Pearson's r", 's', DASH),
                                                ('Spread ratio', '^', ':'))):
            ax.plot(x, found[:, k], ls=ls, marker=marker, color=INK, ms=3.6, lw=1.1, mec='white',
                    mew=0.4, label=text)
        ax.set_xticks(x)
        ax.set_xticklabels([GRID_TERSE[c].replace(' + ', ' +\n').replace(', ', ',\n')
                            for c, *_ in GRID_NETS], rotation=40, ha='right',
                           rotation_mode='anchor')
        ax.set_ylim(0.3, 1.0)
        ax.set_title(subjects(n), pad=3)
        grid(ax, 'y')
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel('Mean over the metabolites')
    axes[0].legend(loc='lower right')
    ax, y = axes[-1], np.arange(len(mets))
    both = [parts(c, ns[0])[0] for c, *_ in pair]
    ax.hlines(y, *both, color=REF, lw=0.9, zorder=2)
    for values, (_, text, color, marker) in zip(both, pair):
        ax.plot(values, y, ls='', marker=marker, color=color, ms=3.8, mec='white', mew=0.4,
                zorder=3, label=text)
    ax.set_yticks(y)
    ax.set_yticklabels([label(m) for m in mets])
    ax.set_ylim(len(mets) - 0.4, -0.6)
    ax.set_xlabel("Lin's CCC")
    ax.set_title(subjects(ns[0]), pad=3)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    grid(ax, 'x')
    ax.legend(loc='upper left')
    fig.tight_layout(w_pad=1.0)
    save(fig, R.args.out, name)
    plt.close(fig)


def fig_grid(R):
    """
    The cross-validated grid's paper figures (svs_ablation.py grid; --exp its folder), by what
    they show: <out>/showcase, gallery, tsne, ablation, quantification and training, the
    single-spectrum figures from fold 0, and the table.
    """
    out = R.args.out
    every = [c for _, m in grid_groups() for c, *_ in m]
    names = {'none': SHORT['none']} | {c: f'{f}: {t}' for f, m in grid_groups() for c, t, *_ in m}
    main = {'none': SHORT['none']} | {c: t for _, m in MAIN_GROUPS for c, t, *_ in m}
    modules = [x for _, m in MAIN_GROUPS for x in m]
    R.args.out = os.path.join(out, 'showcase')
    paper_pipeline(R, 'pipeline')
    paper_coverage(R, 'coverage')
    paper_spectra(R, 'spectra')
    grid_headline(R, 'headline')
    R.args.out = os.path.join(out, 'gallery')
    paper_gallery(R, 'modules')
    paper_gallery(R, 'modules', GALLERY_TIME, shown_ms=300)
    paper_augmentations(R, 'draws')
    paper_recipes(R, 'combinations', [
        (c, text, color) for (c, _, color), text in zip(staged(R), (
            'Coils and\ntransients', '+ lineshape\nand phase', '+ background', '+ artefacts',
            '+ noise'))])
    paper_recipes(R, 'all_strengths', [
        (c, text, color) for (c, _, color, _), text in zip(GRID_NETS[2:], (
            'All,\none third', 'All,\ntwo thirds', 'All'))])
    R.args.out = os.path.join(out, 'tsne')
    tsne_augmented(R, 'augmented_coils_transients', COILS_TRANSIENTS)
    tsne_augmented(R, 'augmented_all', ALL_BEST)
    tsne_conditions(R, 'modules', modules + [ALL_BEST], each=True)
    tsne_conditions(R, 'samplers', [modules[0], modules[1], COILS_TRANSIENTS], cols=3)
    tsne_conditions(R, 'all_strengths', list(GRID_NETS[2:]), cols=3)
    tsne_strength(R, 'strength', ('Coils', 'Transients', 'Noise', 'Frequency shift',
                                  'Zero-order phase', 'First-order phase', 'Lorentzian broadening',
                                  'B-spline baseline', 'Macromolecules, measured', 'Spurious echo'))
    tsne_views(R, R.args.out)
    R.args.out = os.path.join(out, 'ablation')
    grid_accuracy(R, 'mosae', 'MOSAE', 'accuracy_mosae')
    grid_accuracy(R, 'ccc_mean', "Lin's CCC, mean over metabolites", 'accuracy_ccc')
    grid_gain(R, 'gain')
    grid_families(R, 'mosae', 'MOSAE', 'families_mosae')
    grid_families(R, 'ccc_mean', "Lin's CCC, mean", 'families_ccc')
    paper_ladders(R, 'ladders')
    grid_ranking(R, 'ranking')
    grid_matrix(R, 'matrix')
    R.args.out = os.path.join(out, 'quantification')
    for n in (1, 8):
        for metric in ('ccc', 'mosae'):
            paper_metabolite_grid(R, n, metric, f'metabolites_all_{metric}_n{n}', conds=every,
                                  names=names)
        paper_distributions(R, n, f'distributions_n{n}')
        paper_bias(R, n, f'bias_n{n}')
        paper_fits(R, n, f'fits_n{n}')
    paper_metabolite_grid(R, 1, 'ccc', 'metabolites_ccc_n1', conds=MAIN, names=main)
    paper_metabolite_grid(R, 1, 'mosae', 'metabolites_mosae_n1', conds=MAIN, names=main)
    paper_metabolite_grid(R, 8, 'ccc', 'metabolites_ccc_n8', conds=MAIN, names=main)
    paper_invivo(R, 8, 'invivo_fits')
    paper_binned(R, np.asarray(R.ts.snr, float), 'SNR (NAA)', 'snr')
    paper_binned(R, naa_linewidth(R.ts), 'NAA linewidth [Hz]', 'linewidth')
    grid_metabolites(R, 'metabolites')
    grid_scatter(R, 1, 'scatter_n1')
    grid_scatter(R, 8, 'scatter_n8')
    grid_concordance(R, 'concordance')
    R.args.out = os.path.join(out, 'training')
    for n in (1, 8):
        grid_convergence(R, n, f'convergence_n{n}')
    paper_selection_check(R, 'selection_check')
    R.args.out = out
    grid_table(R, 'grid_scores')


#******************#
#   in-vivo fits   #
#******************#
PANELS = (('fsl_default', 'fsl_pb', 'lcmodel'), ('osprey',))
PANEL_NAMES = {'fsl_default': 'FSL-MRS: Voigt, shared widths',
               'fsl_pb': 'FSL-MRS PB: Voigt + a bounded Lorentzian per metabolite',
               'lcmodel': 'LCModel, defaults', 'osprey': 'Osprey, defaults'}


def fig_invivo(args):
    """
    The processed scans fitted by every method, side by side (svs_ablation.py invivo): one
    figure per percentile of FSL-MRS default's residual / noise, data black, fit red, residual
    grey above; FSL-MRS on the scan's points, LCModel and Osprey on their own.
    """
    import pandas as pd
    plt = style()
    q = pd.read_csv(os.path.join(args.invivo, 'invivo_quality.csv')).set_index('stem')
    z = {m: np.load(os.path.join(args.invivo, f'invivo_{m}.npz'), allow_pickle=True)
         for m in TOOLS if os.path.isfile(os.path.join(args.invivo, f'invivo_{m}.npz'))}
    stems = [str(s) for s in z['fsl_default']['stems']]
    ppm = S.load_basis(args.basis_dir).ppm
    w = (ppm >= S.PPM_WINDOW[0]) & (ppm <= S.PPM_WINDOW[1])
    order = q['fsl_default'].sort_values()
    keys = [m for row in PANELS for m in row if m in z]
    for p in args.percentiles:
        stem = order.index[int(round(p / 100 * (len(order) - 1)))]
        i = stems.index(stem)
        cols = 2
        rows = -(-len(keys) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(8.0, 2.6 * rows), sharex=True, sharey=True,
                                 squeeze=False)
        scale = None
        for ax, m in zip(axes.ravel(), keys):
            d = np.asarray(z[m]['curve_data'][i], complex)       # object arrays of curves
            f = np.asarray(z[m]['curve_fit'][i], complex)
            if 'curve_ppm' in z[m]:
                x = np.asarray(z[m]['curve_ppm'][i], float)
                k = (x >= S.PPM_WINDOW[0]) & (x <= S.PPM_WINDOW[1])
                x, d, f = x[k], np.real(d[k]), np.real(f[k])
            else:
                x, d, f = ppm[w], np.real(d[w]), np.real(f[w])
            s = np.abs(d).max()
            d, f = d / s, f / s
            ax.plot(x, d, color='k', lw=0.7, label='Data')
            ax.plot(x, f, color='r', lw=1.0, alpha=0.6, label='Fit')
            ax.plot(x, d - f + 1.25, color='dimgray', lw=0.6, label='Residual (offset)')
            ax.set_title(f'{PANEL_NAMES[m]}\nresidual / noise {q.loc[stem, m]:.2f}', fontsize=8,
                         loc='left')
            ax.set_yticks([])
            ax.spines['left'].set_visible(False)
        for ax in axes.ravel()[len(keys):]:
            ax.axis('off')
        axes[0, 0].set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
        axes[0, 0].set_ylim(-0.15, 1.45)
        for ax in axes[-1]:
            ax.set_xlabel('Chemical shift (ppm)')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper right', ncol=3,
                   fontsize=8, frameon=False)
        fig.suptitle(f'{stem}: {p}th percentile of FSL-MRS default\'s residual / noise',
                     fontsize=9, x=0.01, ha='left')
        fig.tight_layout()
        save(fig, args.out, f'fig_invivo_fits_p{p}')
        plt.close(fig)


#******************#
#   module check   #
#******************#
def proposed_modules(ranges):
    """"MODULES" with the ranges of "svs_ablation.py ranges" (the 'proposed' column) put in."""
    import copy
    mods = copy.deepcopy(S.MODULES)
    for mod, params in ranges.items():
        step = mods[mod][mod]
        for par, e in params.items():
            value = tuple(e['proposed'])
            if mod == 'artificial_peaks':
                step['peaks'][0][par] = value
            elif mod == 'spurious_echoes':
                step['echoes'][0][par] = value
            else:
                step[par] = value
    return mods


def module_draws(fid, cf, bw, spec, draws, seed):
    """*draws* draws of one pipeline step on one processed scan: (before, after) spectra (T,)."""
    import warnings
    import torch
    from augmentrum import Augmentrum
    from fsl_mrs.core.nifti_mrs import gen_nifti_mrs
    nii = gen_nifti_mrs(np.asarray(fid, np.complex128).reshape(1, 1, 1, -1), dwelltime=1.0 / bw,
                        spec_freq=cf, nucleus='1H')
    nii.add_hdr_field('EchoTime', 0.026)
    nii.add_hdr_field('SubjectID', 'sub-00', doc='Subject identifier')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        aug = Augmentrum(data=[nii] * draws, water=None, split_indices={'t': list(range(draws))},
                         pipelines={'t': ['tap:clean', spec]}, modes={'t': 'on-the-fly'},
                         outputs={'t': ('data', 'clean')}, batch_size=draws, device='cpu',
                         seed=seed, volatile=True)
        d, c = next(iter(aug.dataloader(split='t')))
    to = lambda x: torch.fft.fft(x.reshape(x.shape[0], -1), dim=-1).numpy()
    return to(c)[0], to(d)


def fig_module_check(args):
    """
    Every module on one processed scan (the median SNR), current ranges (left) against the ranges
    "svs_ablation.py ranges" proposes (right): the scan in grey, six draws in black, real part
    over the network's window, divided by the scan's maximum.
    """
    plt = style()
    with open(args.ranges) as f:
        ranges = json.load(f)
    z = np.load(args.processed)
    basis = S.load_basis(args.basis_dir)
    snr = S.scan_snr(z['fids'], basis.ppm)
    i = int(np.argsort(snr)[len(snr) // 2])
    fid, cf, bw = z['fids'][i], float(z['cf']), float(z['bw'])
    first, last = basis.window()
    ppm = basis.ppm[first:last]
    o = np.argsort(ppm)
    new = proposed_modules(ranges)
    mods = list(S.MODULES)
    fig, axes = plt.subplots(len(mods), 2, figsize=(7.0, 1.15 * len(mods)), sharex=True)
    for r, m in enumerate(mods):
        for c, (spec, head) in enumerate(((S.MODULES[m], 'Current'), (new[m], 'Proposed'))):
            ax = axes[r, c]
            before, after = module_draws(fid, cf, bw, spec, 6, seed=11 + r)
            scale = np.abs(before[first:last].real).max()
            ax.plot(ppm[o], before[first:last].real[o] / scale, color=REF, lw=1.6)
            for a in after:
                ax.plot(ppm[o], a[first:last].real[o] / scale, color=INK, lw=0.45, alpha=0.7)
            ax.set_xlim(S.PPM_WINDOW[1], S.PPM_WINDOW[0])
            ax.yaxis.set_visible(False)
            ax.spines['left'].set_visible(False)
            step = spec[m]
            text = ', '.join(f'{k} {v}' for k, v in step.items() if k not in ('mode', 'mm_source'))
            ax.set_title(f'{NAMES.get(m, m)}: {head.lower()}\n{text[:70]}', fontsize=7,
                         loc='left', pad=2)
    for ax in axes[-1]:
        ax.set_xlabel('Chemical shift (ppm)')
    fig.suptitle(f'{str(z["stems"][i])} (median SNR); grey: the scan, black: six draws',
                 fontsize=8.5, x=0.01, ha='left')
    fig.tight_layout(h_pad=0.8, w_pad=1.2)
    save(fig, args.out, 'fig_module_check')
    plt.close(fig)


#**********#
#   main   #
#**********#
FIGURES = {'scaling': fig_scaling, 'samplers': fig_samplers, 'modules': fig_modules,
           'bias': fig_bias, 'metabolites': fig_metabolites, 'snr': fig_snr,
           'linewidth': fig_linewidth, 'curves': fig_curves, 'grid': fig_grid}


#: the convergence figures: (source, column, y label, note, file name, log y); source 'curve' is
#: the run's own curve.csv (every evaluation), 'rescore' its checkpoints on the given sets
CONVERGENCE = (
    ('curve', 'train_loss', 'Train MSE',
     'Training batches (augmented), mean since the last evaluation', 'train_mse', True),
    ('curve', 'val_loss', 'Val MSE (in vivo)',
     "The fold's two held-out subjects, all coils and transients", 'val_mse', True),
    ('rescore', 'sel_mosae', 'Val MOSAE (simulated)',
     'Selection set, 1000 simulated spectra, every 50k steps', 'val_mosae', False),
    ('rescore', 'test_mosae', 'Test MOSAE (simulated)',
     'Test set, 1000 simulated spectra, every 50k steps', 'test_mosae', False))


def spread_labels(ys, gap):
    """Label heights for sorted line ends *ys*, at least *gap* apart: each crowded group centred on
    its lines' mean, so no label moves further than it must."""
    groups = [[y] for y in ys]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups) - 1):
            a, b = groups[i], groups[i + 1]
            top_a = np.mean(a) + (len(a) - 1) * gap / 2
            low_b = np.mean(b) - (len(b) - 1) * gap / 2
            if low_b - top_a < gap:
                groups[i:i + 2] = [a + b]
                merged = True
                break
    out = []
    for g in groups:
        out += list(np.mean(g) + (np.arange(len(g)) - (len(g) - 1) / 2) * gap)
    return out


def fig_convergence(args):
    """
    The runs of an experiment folder over training, one figure per quantity ("CONVERGENCE") and
    signal model: no augmentation in grey, the other condition in teal, light at 1 subject, dark
    at 8; open markers at the checkpoint the selection set picks. The test-set figure carries the
    tools' MOSAE on the same set (--bench) as grey levels.
    """
    import pandas as pd
    plt = style()
    name = os.path.basename(args.testset)[:-4]
    runs = {}
    for d in sorted(glob.glob(os.path.join(args.exp, 'runs', '*__n*__f0__*__s0'))):
        cond, n, _, variant, _ = os.path.basename(d).split('__')
        rs = os.path.join(d, S.rescore_name(args.testset))
        if not os.path.isfile(rs):
            continue
        runs[(variant, cond, int(n[1:]))] = (pd.read_csv(os.path.join(d, 'curve.csv')),
                                             pd.read_csv(rs))
    tools = {}
    for m, text in TOOLS.items():
        path = os.path.join(args.bench or '', f'{name}_{m}.npz')
        if args.bench and os.path.isfile(path):
            ts = S.TestSet(args.testset)
            tools[text] = S.concentration_metrics(np.load(path)['con'], ts.concentrations,
                                                  ts.names)
    for variant in sorted({k[0] for k in runs}):
        conds = sorted({k[1] for k in runs if k[0] == variant}, key=lambda c: c != 'none')
        last = max(int(r[0].step.iloc[-1]) for k, r in runs.items() if k[0] == variant)
        xmax = np.ceil(last / 1e6)
        for source, column, ylabel, note, fname, log in CONVERGENCE:
            levels = ({text: m['mosae'] for text, m in tools.items()}
                      if column == 'test_mosae' else {})
            fig, ax = plt.subplots(figsize=(4.6, 2.9))
            ends = []
            for cond in conds:
                dark, light = (INK, INK_LIGHT) if cond == 'none' else (ACCENT, ACCENT_LIGHT)
                for n, color in ((1, light), (8, dark)):
                    if (variant, cond, n) not in runs:
                        continue
                    curve, rescore = runs[(variant, cond, n)]
                    c = (curve[curve.step >= 5000] if source == 'curve' else rescore)
                    x, y = c.step.values / 1e6, c[column].values
                    ax.plot(x, y, color=color, lw=0.8 if source == 'curve' else 1.0, zorder=3)
                    sel = rescore.loc[rescore.sel_mosae.idxmin(), 'step']
                    k = int(np.abs(c.step.values - sel).argmin())
                    ax.plot(x[k], y[k], 'o', ms=3.5, color=color, mfc='white', mew=1.0, zorder=4)
                    tail = np.median(y[-20:]) if source == 'curve' else y[-1]
                    ends.append((np.log10(tail) if log else tail,
                                 f'{NAMES.get(cond, cond)}, {subjects(n)}', INK))
            if levels:
                for text, v in levels.items():
                    ax.axhline(v, color=REF, lw=0.8, ls='--', zorder=2)
                    ends.append((v, text, REF_TEXT))
            if log:
                ax.set_yscale('log')
            else:
                top = max(np.percentile(r[1][column], 95) for k, r in runs.items()
                          if k[0] == variant)
                ax.set_ylim(None, max(top, *levels.values()) * 1.05 if levels else top * 1.05)
            lo, hi = ax.get_ylim()
            span = np.log10(hi) - np.log10(lo) if log else hi - lo
            items = sorted(ends)
            placed = spread_labels([yv for yv, _, _ in items], 0.052 * span)
            for (_, text, color), yl in zip(items, placed):
                ax.text(xmax * 1.02, 10 ** yl if log else yl, text, va='center', ha='left',
                        fontsize=7.5, color=color, clip_on=False)
            ax.set_xlim(0, xmax)
            ax.set_xlabel('Training step (millions)')
            ax.set_ylabel(ylabel)
            ax.text(0.0, 1.02, f'{note}; model {variant}; open markers: selected checkpoints '
                               f'(at {last / 1e6:.1f}M)',
                    transform=ax.transAxes, ha='left', va='bottom', fontsize=7, color=REF_TEXT)
            grid(ax, 'y')
            save(fig, args.out, f'fig_convergence_{variant}_{fname}')
            plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description='The figures of the single-voxel ablation.',
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('figure', choices=list(FIGURES) + ['invivo', 'module-check',
                                                         'convergence'])
    ap.add_argument('--exp', help="an experiment folder of svs_ablation.py train (runs/)")
    ap.add_argument('--testset', help='the test set the networks and tools are scored on')
    ap.add_argument('--bench', help="svs_ablation.py bench's output folder")
    ap.add_argument('--weights', default='selected', choices=('selected', 'final'))
    ap.add_argument('--variant', default='A', choices=('A', 'PB'))
    ap.add_argument('--n', type=int, default=1, help='training subjects of the networks shown')
    ap.add_argument('--invivo', help="svs_ablation.py invivo's output folder")
    ap.add_argument('--percentiles', type=int, nargs='+', default=[10, 50, 90])
    ap.add_argument('--basis-dir', default=S.BASIS_DIR)
    ap.add_argument('--ranges', help="svs_ablation.py ranges' JSON (module-check)")
    ap.add_argument('--processed', help="svs_ablation.py process' output (module-check)")
    ap.add_argument('--out', default='results/cows/figures')
    args = ap.parse_args(argv)
    if args.figure == 'invivo':
        fig_invivo(args)
    elif args.figure == 'module-check':
        fig_module_check(args)
    elif args.figure == 'convergence':
        fig_convergence(args)
    else:
        FIGURES[args.figure](Results(args))


if __name__ == '__main__':
    sys.exit(main())