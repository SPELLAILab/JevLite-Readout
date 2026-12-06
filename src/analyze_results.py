"""Independent analysis of the frozen-model direct-vs-generated study.

Reads the per-example journals (`<task>.jsonl`) and `manifest.json` of finished runs; recomputes every metric
from raw predictions (so numbers do not depend on the run notebook's own summary), and writes tables,
LaTeX, figures and a `paper_numbers.json` of headline values.

    python analyze_results.py --main RUN --perm 1=RUN_SEED1 --perm 2=RUN_SEED2 \
        --scale 0.5B=RUN --scale 3B=RUN --scale 7B=RUN --out analysis/
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEED = 2026
BOOT = 2000
TASK_ORDER = ['hinglish_top', 'banking77', 'tweeteval_sentiment', 'emotion', 'tweeteval_irony', 'snli', 'sst5']
TASK_LABEL = {'hinglish_top': 'Hinglish-TOP', 'banking77': 'BANKING77', 'tweeteval_sentiment': 'TweetEval sent.',
              'emotion': 'Emotion', 'tweeteval_irony': 'TweetEval irony', 'snli': 'SNLI', 'sst5': 'SST-5'}
ARMS = [('direct', 'direct_pred', 'direct_seconds', 'Direct readout'),
        ('json', 'json_pred', 'json_seconds', 'Free JSON generation'),
        ('prefix', 'prefix_pred', 'prefix_seconds', 'Prefix-forced generation')]
ARMS_ALL = ARMS + [('debiased', None, 'direct_seconds', 'Direct + unsupervised debiasing')]
from fig_style import ARM_COLORS as COLORS, ARM_HATCH, PALETTE, apply_style, panel_label, save_fig  # noqa: E402

apply_style()


# ------------------------------------------------------------------ loading
def load_run(path):
    path = Path(path)
    contract = json.loads((path / 'manifest.json').read_text())['contract']
    records = {}
    for task in contract['data']:
        file, rows = path / f'{task}.jsonl', []
        if file.exists():
            with file.open('rb') as stream:
                for line in stream:
                    if not line.endswith(b'\n'):
                        break  # interrupted final write
                    item = json.loads(line)
                    item.pop('_digest', None), item.pop('_previous', None)
                    rows.append(item)
        records[task] = pd.DataFrame(rows)
    return {'dir': path, 'contract': contract, 'records': records,
            'model': contract['model_id'], 'labels': {t: d['labels'] for t, d in contract['data'].items()}}


def load_multi(spec):
    """'DIR' or 'DIR1,DIR2': later directories override earlier ones per task (for targeted reruns)."""
    runs = [load_run(p) for p in spec.split(',')]
    merged = runs[0]
    for extra in runs[1:]:
        for task, frame in extra['records'].items():
            if len(frame):
                merged['records'][task] = frame
                merged['contract']['data'][task] = extra['contract']['data'][task]
                merged['labels'][task] = extra['labels'][task]
    merged['dir'] = [r['dir'] for r in runs]
    return merged


def codes_of(run, task):
    return tuple(run['contract']['data'][task]['codebook']['codes'])


def tasks_present(*runs):
    return [t for t in TASK_ORDER if all(t in r['records'] and len(r['records'][t]) for r in runs)]


def arm_frame(df, k):
    gold = df['gold'].to_numpy()
    known = gold >= 0
    out = {}
    for name, key, seconds, _ in ARMS:
        if key in df:
            pred = df[key].to_numpy()
            valid = (pred >= 0) & (pred < k)
            out[name] = {'pred': pred, 'valid': valid, 'correct': known & valid & (pred == gold),
                         'ms': df[seconds].to_numpy() * 1000}
    if 'logits' in df and 'direct' in out:
        pred = debias_predictions(np.array(df['logits'].tolist()))
        out['debiased'] = {'pred': pred, 'valid': np.ones(len(pred), bool), 'correct': known & (pred == gold),
                           'ms': out['direct']['ms']}  # a fixed per-class offset adds no inference cost
    return gold, known, out


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def debias_predictions(logits):
    """Label-free per-class offset (mean log-probability over unlabeled inputs), cross-fitted in two halves."""
    logp, n = log_softmax(logits), len(logits)
    half = n // 2
    pred = np.empty(n, int)
    pred[:half] = (logp[:half] - logp[half:].mean(0)).argmax(1)
    pred[half:] = (logp[half:] - logp[:half].mean(0)).argmax(1)
    return pred


# ------------------------------------------------------------------ statistics
def wilson(correct):
    n, p, z = len(correct), float(np.mean(correct)), 1.959963984540054
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - r), min(1.0, c + r)


def paired(a, b):
    """Difference in accuracy (a - b) with percentile bootstrap CI and exact McNemar p."""
    delta = a.astype(int) - b.astype(int)
    counts = np.bincount(delta + 1, minlength=3)
    draws = np.random.default_rng(SEED).multinomial(len(delta), counts / len(delta), size=BOOT)
    low, high = np.quantile((draws[:, 2] - draws[:, 0]) / len(delta), [.025, .975])
    only_a, only_b = int(counts[2]), int(counts[0])
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return float(delta.mean()), float(low), float(high), float(p)


def holm(p_values):
    p = np.asarray(p_values, float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def ece(conf, correct, bins=15):
    idx = np.minimum((np.asarray(conf) * bins).astype(int), bins - 1)
    return float(sum(np.mean(idx == b) * abs(np.mean(np.asarray(correct)[idx == b]) - np.mean(np.asarray(conf)[idx == b]))
                     for b in range(bins) if np.any(idx == b)))


def category(raw, error):
    if pd.isna(error):  # journals store None; DataFrame turns it into NaN
        return 'valid'
    text = str(raw).strip()
    if not text:
        return 'empty'
    if text.startswith('```'):
        return 'markdown fence'
    if str(error).startswith('label must be an allowed'):
        return 'non-code string'
    if str(error).startswith('expected exactly one label'):
        return 'wrong fields'
    if str(error).startswith('duplicate'):
        return 'duplicate key'
    if 'Extra data' in str(error):
        return 'extra text after JSON'
    return 'not JSON / prose'


def pct(x, digits=1):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{100 * x:.{digits}f}'


# ------------------------------------------------------------------ analyses
def main_tables(run, out):
    tasks = tasks_present(run)
    rows, checks = [], []
    for task in tasks:
        df, k = run['records'][task], len(run['labels'][task])
        gold, known, arms = arm_frame(df, k)
        n = len(df)
        row = {'task': task, 'n': n, 'classes': k, 'majority': np.bincount(gold[known], minlength=k).max() / n,
               'uniform': 1 / k}
        for name, a in arms.items():
            lo, hi = wilson(a['correct'])
            row.update({f'{name}_acc': a['correct'].mean(), f'{name}_lo': lo, f'{name}_hi': hi,
                        f'{name}_invalid': 1 - a['valid'].mean(), f'{name}_ms': a['ms'].mean(),
                        f'{name}_p50': np.median(a['ms']), f'{name}_p95': np.quantile(a['ms'], .95)})
            if name != 'direct':  # direct minus this arm
                d, l, h, p = paired(arms['direct']['correct'], a['correct'])
                row.update({f'direct_minus_{name}': d, f'direct_minus_{name}_lo': l, f'direct_minus_{name}_hi': h,
                            f'mcnemar_p_{name}': p,
                            f'{name}_acc_on_valid': a['correct'][a['valid'] & known].mean() if (a['valid'] & known).any() else np.nan,
                            f'direct_acc_on_{name}_valid': arms['direct']['correct'][a['valid'] & known].mean() if (a['valid'] & known).any() else np.nan,
                            f'speedup_{name}': a['ms'].mean() / arms['direct']['ms'].mean()})
        rows.append(row)
        if 'probabilities' in df:  # independent recomputation of the notebook's direct ECE / NLL / Brier
            probs = np.array(df['probabilities'].tolist())
            pk, yk = probs[known], gold[known]
            checks.append((task, ece(pk.max(1), arms['direct']['correct'][known]),
                           float(-np.mean(np.log(np.maximum(pk[np.arange(len(yk)), yk], 1e-12)))),
                           float(np.mean(np.sum((pk - np.eye(k)[yk]) ** 2, axis=1)))))
    table = pd.DataFrame(rows)
    for name in ('json', 'prefix', 'debiased'):
        if f'mcnemar_p_{name}' in table:
            table[f'holm_p_{name}'] = holm(table[f'mcnemar_p_{name}'])
    table['direct_ece'] = [next((c[1] for c in checks if c[0] == t), np.nan) for t in table.task]
    table['direct_nll'] = [next((c[2] for c in checks if c[0] == t), np.nan) for t in table.task]
    table['direct_brier'] = [next((c[3] for c in checks if c[0] == t), np.nan) for t in table.task]
    table.to_csv(out / 'main_table.csv', index=False)
    latex = ['\\begin{tabular}{lrrrrrrrr}', '\\toprule',
             'Task & $n$ & Major. & Direct & Debiased & Free JSON & JSON invalid & $\\Delta$ (D$-$G) [95\\% CI] & Speedup \\\\', '\\midrule']
    for _, r in table.iterrows():
        latex.append(f"{TASK_LABEL[r.task]} & {int(r.n)} & {pct(r.majority)} & {pct(r.direct_acc)} & {pct(r.debiased_acc)} & {pct(r.json_acc)} & "
                     f"{pct(r.json_invalid)} & {100 * r.direct_minus_json:+.1f} [{100 * r.direct_minus_json_lo:+.1f}, "
                     f"{100 * r.direct_minus_json_hi:+.1f}]{'*' if r.holm_p_json < .05 else ''} & {r.speedup_json:.2f}$\\times$ \\\\")
    avg = table.mean(numeric_only=True)
    latex += ['\\midrule', f"Task average & -- & {pct(avg.majority)} & {pct(avg.direct_acc)} & {pct(avg.debiased_acc)} & {pct(avg.json_acc)} & "
              f"{pct(avg.json_invalid)} & {100 * avg.direct_minus_json:+.1f} & {table.json_ms.mean() / table.direct_ms.mean():.2f}$\\times$ \\\\",
              '\\bottomrule', '\\end{tabular}', '% * = Holm-adjusted exact McNemar p < .05 across tasks']
    (out / 'main_table.tex').write_text('\n'.join(latex) + '\n')
    return table


def fig_main(table, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={'width_ratios': [2.3, 1.25, 1.25]})
    x, width = np.arange(len(table)), 0.2
    for j, (name, _, _, label) in enumerate(ARMS_ALL):
        if f'{name}_acc' not in table:
            continue
        err = 100 * np.array([table[f'{name}_acc'] - table[f'{name}_lo'], table[f'{name}_hi'] - table[f'{name}_acc']])
        kw = dict(width=width, color=COLORS[name], edgecolor='black', linewidth=0.5, hatch=ARM_HATCH[name])
        axes[0].bar(x + (j - 1.5) * width, 100 * table[f'{name}_acc'], yerr=err, capsize=1.5,
                    error_kw={'elinewidth': 0.6, 'capthick': 0.6}, label=label, **kw)
        axes[1].bar(x + (j - 1.5) * width, 100 * table[f'{name}_invalid'], **kw)
        axes[2].bar(x + (j - 1.5) * width, table[f'{name}_ms'], **kw)
    axes[0].plot(x, 100 * table.majority, '_', color=PALETTE['ink'], ms=9, mew=1.4, label='Majority class')
    titles = ['All-example accuracy (%), 95% Wilson', 'Invalid outputs (%)', 'Mean latency (ms), batch 1']
    for axis, title, letter in zip(axes, titles, 'abc'):
        axis.set_xticks(x)
        axis.set_xticklabels([TASK_LABEL[t] for t in table.task], rotation=40, ha='right')
        axis.set_title(title, fontsize=7.5, pad=3)
        axis.tick_params(length=2)
        panel_label(axis, letter, dx=-0.02, dy=1.16)
    handles, labels = axes[0].get_legend_handles_labels()  # one shared legend above the panels
    fig.legend(handles, labels, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.09), fontsize=7, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(pad=0.5)
    save_fig(fig, out / 'fig1_main')
    plt.close(fig)


INVALID_COLORS = {'valid': PALETTE['green_3'], 'non-code string': PALETTE['red_strong'], 'not JSON / prose': PALETTE['neutral'],
                  'wrong fields': PALETTE['violet'], 'markdown fence': PALETTE['teal'], 'extra text after JSON': PALETTE['blue_secondary'],
                  'duplicate key': PALETTE['highlight'], 'empty': PALETTE['grey_mid']}


def fig_invalid(run, out):
    tasks, cats = tasks_present(run), {}
    for task in tasks:
        df = run['records'][task]
        cats[task] = pd.Series([category(r, e) for r, e in zip(df['raw_output'], df['json_error'])]).value_counts(normalize=True)
    frame = pd.DataFrame(cats).fillna(0).T.reindex(tasks)
    frame.to_csv(out / 'invalid_taxonomy_json.csv')
    order = ['valid'] + [c for c in frame.columns if c != 'valid']
    fig, axis = plt.subplots(figsize=(3.6, 2.4))
    bottom = np.zeros(len(frame))
    for cat in order:
        axis.bar(range(len(frame)), 100 * frame[cat], bottom=bottom, label=cat, color=INVALID_COLORS.get(cat, PALETTE['grey_mid']),
                 edgecolor='black', linewidth=0.5, width=0.7)
        bottom += 100 * frame[cat].to_numpy()
    axis.set_xticks(range(len(frame)))
    axis.set_xticklabels([TASK_LABEL[t] for t in tasks], rotation=40, ha='right')
    axis.set_ylabel('Free-JSON outputs (%)')
    axis.set_ylim(0, 100)
    axis.tick_params(length=2)
    axis.legend(fontsize=6.5, bbox_to_anchor=(1.01, 1), loc='upper left')
    fig.tight_layout(pad=0.5)
    save_fig(fig, out / 'fig2_invalid_taxonomy')
    plt.close(fig)


def fig_reliability(run, out):
    tasks = tasks_present(run)
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.5))
    for axis, task in zip(axes.ravel(), tasks):
        df = run['records'][task]
        gold, known, arms = arm_frame(df, len(run['labels'][task]))
        probs = np.array(df['probabilities'].tolist())[known]
        conf, correct = probs.max(1), arms['direct']['correct'][known]
        bins = np.minimum((conf * 15).astype(int), 14)
        pts = [(conf[bins == b].mean(), correct[bins == b].mean(), (bins == b).sum()) for b in range(15) if np.any(bins == b)]
        axis.plot([0, 1], [0, 1], color=PALETTE['grey_mid'], lw=0.8, ls='--')
        axis.scatter([p[0] for p in pts], [p[1] for p in pts], s=[6 + 70 * p[2] / len(conf) for p in pts],
                     color=COLORS['direct'], edgecolor='black', linewidth=0.3, zorder=3)
        axis.set_title(f'{TASK_LABEL[task]}\nECE {100 * ece(conf, correct):.1f}%', fontsize=7, pad=2)
        axis.set_xlim(0, 1), axis.set_ylim(0, 1)
        axis.set_xticks([0, .5, 1]), axis.set_yticks([0, .5, 1])
        axis.tick_params(length=2)
    legend_axis = axes.ravel()[len(tasks)]  # dedicated legend panel
    legend_axis.axis('off')
    legend_axis.text(0.0, 0.62, 'Dashed line: perfect\ncalibration.\nMarker area is\nproportional to the\nbin population.', fontsize=6.5, va='center')
    for axis in axes.ravel()[len(tasks) + 1:]:
        axis.axis('off')
    fig.supxlabel('Direct-readout confidence', fontsize=7.5), fig.supylabel('Accuracy', fontsize=7.5, x=0.002)
    fig.tight_layout(pad=0.5, rect=(0.025, 0.02, 1, 1))
    save_fig(fig, out / 'fig3_reliability')
    plt.close(fig)


def position_bias(run, out):
    """How concentrated are predictions on one class vs the gold distribution."""
    rows = []
    for task in tasks_present(run):
        df, k = run['records'][task], len(run['labels'][task])
        gold = df.gold.to_numpy()
        for name, key, _, _ in ARMS:
            if key not in df:
                continue
            pred = df[key].to_numpy()
            valid = pred[(pred >= 0) & (pred < k)]
            share = np.bincount(valid, minlength=k) / max(1, len(valid))
            rows.append({'task': task, 'arm': name, 'top_predicted_class': run['labels'][task][int(share.argmax())],
                         'top_predicted_share': share.max(),
                         'gold_share_of_that_class': float(np.mean(gold == int(share.argmax()))),
                         'distinct_classes_predicted': int((share > 0).sum()), 'classes': k})
    pd.DataFrame(rows).to_csv(out / 'position_bias.csv', index=False)


def code_robustness(main, perms, out):
    """Each task uses only the DISTINCT code assignments actually run (identical codebooks are counted once)."""
    if not perms:
        return None
    rows = []
    for task in tasks_present(main):
        k = len(main['labels'][task])
        variants = [('sorted', main)]
        for tag, run in perms.items():
            if task in run['records'] and len(run['records'][task]):
                variants.append((f'perm{tag}', run))
        seen, distinct = set(), []
        for tag, run in variants:
            if codes_of(run, task) not in seen:
                seen.add(codes_of(run, task))
                distinct.append((tag, run))
        n = min(len(run['records'][task]) for _, run in distinct)
        reference = main['records'][task]['sample_id'].iloc[:n].to_numpy()
        base = None
        stacks = []
        for tag, run in distinct:
            df = run['records'][task].iloc[:n]
            if not (df['sample_id'].to_numpy() == reference).all():
                raise ValueError(f'{task}: sample order differs between runs')
            gold, known, arms = arm_frame(df, k)
            entry = {'task': task, 'codes': tag, 'n': n, 'n_distinct_assignments': len(distinct),
                     'direct_acc': arms['direct']['correct'].mean(), 'json_acc': arms['json']['correct'].mean(),
                     'json_invalid': 1 - arms['json']['valid'].mean(), 'debiased_acc': arms['debiased']['correct'].mean()}
            if 'prefix' in arms:
                entry['prefix_acc'] = arms['prefix']['correct'].mean()
            base = base if base is not None else arms['direct']['pred']
            entry['direct_label_agreement_with_sorted'] = float(np.mean(arms['direct']['pred'] == base))
            rows.append(entry)
            stacks.append(np.array(df['probabilities'].tolist()))
        if len(distinct) > 1:  # probabilities are indexed by label, so they can be averaged across assignments
            avg = np.mean(stacks, axis=0)
            gold = main['records'][task].iloc[:n].gold.to_numpy()
            rows.append({'task': task, 'codes': f'avg_of_{len(distinct)}', 'n': n, 'n_distinct_assignments': len(distinct),
                         'direct_acc': float(((gold >= 0) & (avg.argmax(1) == gold)).mean()),
                         'direct_label_agreement_with_sorted': float(np.mean(avg.argmax(1) == base))})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'code_permutation_robustness.csv', index=False)
    plain = frame[~frame.codes.str.startswith('avg_of')]
    tasks = list(dict.fromkeys(plain.task))
    fig, axis = plt.subplots(figsize=(3.6, 2.4))
    for offset, (col, name) in enumerate([('direct_acc', 'direct'), ('json_acc', 'json')]):
        for tag, marker in zip(['sorted', 'perm1', 'perm2'], ['o', 's', '^']):
            sub = plain[plain.codes == tag].set_index('task').reindex(tasks)
            axis.scatter(np.arange(len(tasks)) + (offset - .5) * .3, 100 * sub[col], marker=marker, color=COLORS[name],
                         edgecolor='black', linewidth=0.4, label=f"{'D' if name == 'direct' else 'G'}, {tag}", s=16, zorder=3)
    axis.set_xticks(range(len(tasks)))
    axis.set_xticklabels([TASK_LABEL[t] for t in tasks], rotation=40, ha='right')
    axis.set_ylabel('All-example accuracy (%)')
    axis.set_ylim(-3, 88)  # head-room so the legend never covers a point
    axis.tick_params(length=2)
    axis.legend(fontsize=6, ncol=2, columnspacing=0.8, handletextpad=0.2, loc='upper left')
    fig.tight_layout(pad=0.5)
    save_fig(fig, out / 'fig4_code_permutation')
    plt.close(fig)
    return frame


def scaling(main, scales, out):
    """Compare model sizes only on rows that every model in the comparison evaluated (same seed-42 ordering)."""
    if not scales:
        return None
    everything = {main['model']: main, **{run['model']: run for run in scales.values()}}
    sets = {'all_models': list(everything), 'no_7b': [m for m in everything if '7B' not in m]}
    result = {}
    for tag, models in sets.items():
        rows = []
        for task in tasks_present(*[everything[m] for m in models]):
            n = min(len(everything[m]['records'][task]) for m in models)
            k = len(main['labels'][task])
            reference = main['records'][task]['sample_id'].iloc[:n].to_numpy()
            for m in models:
                df = everything[m]['records'][task].iloc[:n]
                if not (df['sample_id'].to_numpy() == reference).all():
                    raise ValueError(f'{task}: {m} evaluated different rows')
                gold, known, arms = arm_frame(df, k)
                rows.append({'subset': tag, 'model': m, 'task': task, 'n': n, 'direct_acc': arms['direct']['correct'].mean(),
                             'debiased_acc': arms['debiased']['correct'].mean(), 'json_acc': arms['json']['correct'].mean(),
                             'json_invalid': 1 - arms['json']['valid'].mean(), 'direct_ms': arms['direct']['ms'].mean(),
                             'json_ms': arms['json']['ms'].mean(), 'majority': np.bincount(gold[known], minlength=k).max() / n})
        frame = pd.DataFrame(rows)
        frame.to_csv(out / f'scaling_by_task_{tag}.csv', index=False)
        avg = frame.groupby('model')[['direct_acc', 'debiased_acc', 'json_acc', 'json_invalid', 'direct_ms', 'json_ms', 'majority']].mean().reset_index()
        avg['n_examples'] = frame.groupby('model').n.sum().values
        avg['params_b'] = avg.model.map(lambda m: float(re.search(r'([\d.]+)B', m).group(1)))
        avg = avg.sort_values('params_b')
        avg.to_csv(out / f'scaling_average_{tag}.csv', index=False)
        result[tag] = avg
    avg = result['all_models']
    for stem, size, tick in (('fig5_scaling_col', (3.35, 1.4), 5.5), ('fig5_scaling', (5.2, 2.2), 6.5)):
        fig, axes = plt.subplots(1, 2, figsize=size)
        for col, key, label in (('direct_acc', 'direct', 'D'), ('debiased_acc', 'debiased', 'D+debias'), ('json_acc', 'json', 'G')):
            axes[0].plot(avg.params_b, 100 * avg[col], 'o-', ms=3, lw=1.1, color=COLORS[key], markeredgecolor='black',
                         markeredgewidth=0.3, label=label)
        axes[0].plot(avg.params_b, 100 * avg.majority, '--', lw=0.8, color=PALETTE['grey_mid'], label='majority')
        axes[1].plot(avg.params_b, 100 * avg.json_invalid, 'o-', ms=3, lw=1.1, color=COLORS['json'], markeredgecolor='black', markeredgewidth=0.3)
        for axis, title, letter in zip(axes, ['Accuracy (%)', 'G invalid outputs (%)'], 'ab'):
            axis.set_xscale('log'), axis.set_xlabel('Parameters (B)', fontsize=tick + 0.5)
            axis.set_title(title, fontsize=tick + 1, pad=2)
            axis.set_xticks(avg.params_b), axis.set_xticklabels([f'{v:g}' for v in avg.params_b], fontsize=tick)
            axis.tick_params(axis='y', labelsize=tick, length=2), axis.tick_params(axis='x', length=2)
            axis.minorticks_off()
            panel_label(axis, letter, dx=-0.12, dy=1.08)
        axes[0].legend(fontsize=tick - 0.3, loc='upper left', handlelength=1.4, borderaxespad=0.2, labelspacing=0.2)
        fig.tight_layout(pad=0.4)
        save_fig(fig, out / stem)
        plt.close(fig)
    return result


def integrity(run, table, out):
    lines = []
    for name in ('metrics_complete.csv', 'metrics_live.csv'):
        path = run['dir'] / name
        if path.exists():
            saved = pd.read_csv(path)
            for _, r in table.iterrows():
                for method, col in (('direct', 'direct_acc'), ('json_generation', 'json_acc'), ('prefix_generation', 'prefix_acc')):
                    s = saved[(saved.task == r.task) & (saved.method == method)]
                    if len(s) and int(s.evaluated.iloc[0]) == int(r.n):
                        lines.append(f'{r.task:22s} {method:18s} recomputed={r[col]:.6f} notebook={s.accuracy_all.iloc[0]:.6f} '
                                     f'diff={abs(r[col] - s.accuracy_all.iloc[0]):.2e}')
            break
    (out / 'integrity_recomputation.txt').write_text('\n'.join(lines) + '\n')
    diffs = [float(l.split('diff=')[1]) for l in lines]
    return max(diffs) if diffs else None


def headline(table, run, out, integrity_diff):
    avg = table.mean(numeric_only=True)
    numbers = {'model': run['model'], 'tasks': list(table.task), 'examples': int(table.n.sum()),
               'task_average_accuracy_pct': {k: round(100 * avg[f'{k}_acc'], 2) for k, *_ in ARMS_ALL if f'{k}_acc' in avg},
               'task_average_invalid_pct': {k: round(100 * avg[f'{k}_invalid'], 2) for k, *_ in ARMS_ALL if f'{k}_invalid' in avg},
               'majority_class_accuracy_pct': round(100 * avg.majority, 2),
               'mean_latency_ms': {k: round(table[f'{k}_ms'].mean(), 2) for k, *_ in ARMS_ALL if f'{k}_ms' in table},
               'speedup_json_over_direct_ratio_of_means': round(table.json_ms.mean() / table.direct_ms.mean(), 3),
               'tasks_direct_significantly_better_holm': [t for t, p in zip(table.task, table.holm_p_json) if p < .05],
               'direct_ece_range_pct': [round(100 * table.direct_ece.min(), 2), round(100 * table.direct_ece.max(), 2)],
               'recomputed_vs_notebook_max_abs_diff': integrity_diff}
    (out / 'paper_numbers.json').write_text(json.dumps(numbers, indent=2))
    return numbers


def parse_pairs(items):
    result = {}
    for item in items or []:
        key, value = item.split('=', 1)
        result[key] = value
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--main', required=True)
    parser.add_argument('--perm', action='append', help='SEED=RUN_DIR (permuted code assignment)')
    parser.add_argument('--scale', action='append', help='LABEL=RUN_DIR (other model, first N rows)')
    parser.add_argument('--out', default='analysis')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    main_run = load_run(args.main)
    perms = {k: load_multi(v) for k, v in parse_pairs(args.perm).items()}
    scales = {k: load_run(v) for k, v in parse_pairs(args.scale).items()}
    table = main_tables(main_run, out)
    fig_main(table, out)
    fig_invalid(main_run, out)
    fig_reliability(main_run, out)
    position_bias(main_run, out)
    code_robustness(main_run, perms, out)
    scaling(main_run, scales, out)
    numbers = headline(table, main_run, out, integrity(main_run, table, out))
    print(json.dumps(numbers, indent=2))
    print(f'Wrote tables and figures to {out.resolve()}')
