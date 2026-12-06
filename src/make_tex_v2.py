"""Generate LaTeX table fragments and number macros for the v2 paper/supplement from the analysis outputs.

Nothing numeric in the v2 TeX is typed by hand: prose uses the macros in numbers_v2.tex, tables are \\input fragments.
Usage: python hpc/make_tex_v2.py RESULTS_DIR TEX_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze_results as AR  # noqa: E402

R, T = Path(sys.argv[1]), Path(sys.argv[2])
A = R / 'analysis'
G = T / 'gen_v2'
F = T / 'figures_v2'
G.mkdir(parents=True, exist_ok=True)
F.mkdir(parents=True, exist_ok=True)
TASKS = AR.TASK_ORDER
LABEL = AR.TASK_LABEL

main = pd.read_csv(A / 'main_table.csv')
num = json.loads((A / 'paper_numbers.json').read_text())
perm = pd.read_csv(A / 'code_permutation_robustness.csv')
pos = pd.read_csv(A / 'position_bias.csv')
tax = pd.read_csv(A / 'invalid_taxonomy_json.csv', index_col=0)
sc = {k: pd.read_csv(A / f'scaling_average_{k}.csv') for k in ('all_models', 'no_7b')}
sct = pd.read_csv(A / 'scaling_by_task_all_models.csv')
main_dir = next(p for p in R.iterdir() if p.is_dir() and p.name.startswith('inference-v2-') and 'codeseed' not in p.name and 'perm' not in p.name)
run = AR.load_run(main_dir)
manifest = run['contract']


def p1(x):
    return f'{100 * x:.1f}'


def p2(x):
    return f'{100 * x:.2f}'


def i(x):
    return f'{int(x):,}'.replace(',', '{,}')


# ------------------------------------------------------------------ number macros
mac = {}
avg = main.mean(numeric_only=True)
mac['NExamples'] = i(main.n.sum())
mac['NTasks'] = str(len(main))
for k, name in (('direct', 'D'), ('json', 'G'), ('prefix', 'P'), ('debiased', 'Deb')):
    mac[f'{name}Avg'] = p1(avg[f'{k}_acc'])
mac['MajAvg'] = p1(avg.majority)
for k, name in (('json', 'G'), ('prefix', 'P')):
    mac[f'{name}InvAvg'] = p1(avg[f'{k}_invalid'])
for k, name in (('direct', 'D'), ('json', 'G'), ('prefix', 'P')):
    mac[f'{name}Lat'] = f'{main[k + "_ms"].mean():.1f}'
mac['SpeedupG'] = f'{main.json_ms.mean() / main.direct_ms.mean():.1f}'
mac['SpeedupP'] = f'{main.prefix_ms.mean() / main.direct_ms.mean():.1f}'
mac['PvsGLat'] = f'{main.prefix_ms.mean() / main.json_ms.mean():.2f}'
mac['EceLo'] = p1(main.direct_ece.min())
mac['EceHi'] = p1(main.direct_ece.max())
mac['NBelowMaj'] = str(int((main.direct_acc < main.majority).sum()))
mac['NSigDG'] = str(int((main.holm_p_json < .05).sum()))
mac['NSigDeb'] = str(int((main.holm_p_debiased < .05).sum()))
_mt = main.set_index('task')
for _t, _tag in (('sst5', 'Sst'), ('tweeteval_sentiment', 'Sent'), ('emotion', 'Emo'), ('snli', 'Snli'), ('tweeteval_irony', 'Irony')):
    mac[f'Gap{_tag}'] = f"{100 * _mt.loc[_t, 'direct_minus_json']:.1f}"
    mac[f'Inv{_tag}'] = p1(_mt.loc[_t, 'json_invalid'])
mac['DGgapAvg'] = f'{100 * (avg.direct_acc - avg.json_acc):.1f}'
mac['DebGain'] = f'{100 * (avg.debiased_acc - avg.direct_acc):.1f}'
mac['ValidGapMax'] = f'{100 * (main.json_acc_on_valid - main.direct_acc_on_json_valid).abs().max():.1f}'
# agreement between generated valid answers and direct argmax, from the raw journals
agree_g, agree_p = [], []
for t in TASKS:
    df, k = run['records'][t], len(run['labels'][t])
    gv, pv = df.json_pred.between(0, k - 1), df.prefix_pred.between(0, k - 1)
    agree_g.append(float((df.json_pred[gv] == df.direct_pred[gv]).mean()))
    agree_p.append(float((df.prefix_pred[pv] == df.direct_pred[pv]).mean()))
mac['AgreeGMin'] = p1(min(agree_g))
mac['AgreeGMax'] = p1(max(agree_g))
mac['AgreePMin'] = p1(min(agree_p))
import re as _re
_norm_exact = {t: set(run['labels'][t]) for t in TASKS}
inv_total = inv_label = inv_other_string = inv_wrong_fields = inv_not_json = 0
for t in TASKS:
    for raw, err in zip(run['records'][t]['raw_output'], run['records'][t]['json_error']):
        if pd.isna(err):
            continue
        inv_total += 1
        if str(err).startswith('label must be an allowed'):
            value = json.loads(raw)['label']
            if value in _norm_exact[t]:
                inv_label += 1
            else:
                inv_other_string += 1
        elif str(err).startswith('expected exactly one label'):
            inv_wrong_fields += 1
        else:
            inv_not_json += 1
mac['InvalidIsLabelName'] = f'{100 * inv_label / inv_total:.1f}'
mac['InvTotal'], mac['InvLabelName'] = i(inv_total), i(inv_label)
mac['InvOtherString'], mac['InvWrongFields'], mac['InvNotJson'] = i(inv_other_string), i(inv_wrong_fields), i(inv_not_json)
top = pos[pos.arm == 'direct'].set_index('task')
mac['HinTopShare'] = p1(top.loc['hinglish_top', 'top_predicted_share'])
mac['HinTopGold'] = p1(top.loc['hinglish_top', 'gold_share_of_that_class'])
mac['IronyTopShare'] = p1(top.loc['tweeteval_irony', 'top_predicted_share'])
mac['IronyTopGold'] = p1(top.loc['tweeteval_irony', 'gold_share_of_that_class'])
# scaling (first 300 rows/task, same rows for every model)
s = sc['all_models'].set_index('params_b')
for size, tag in ((0.5, 'Half'), (1.5, 'OneHalf'), (3.0, 'Three'), (7.0, 'Seven')):
    mac[f'Sc{tag}D'] = p1(s.loc[size, 'direct_acc'])
    mac[f'Sc{tag}G'] = p1(s.loc[size, 'json_acc'])
    mac[f'Sc{tag}Deb'] = p1(s.loc[size, 'debiased_acc'])
    mac[f'Sc{tag}Inv'] = p1(s.loc[size, 'json_invalid'])
    mac[f'Sc{tag}Gain'] = f"{100 * (s.loc[size, 'debiased_acc'] - s.loc[size, 'direct_acc']):+.1f}"
mac['ScN'] = i(s.n_examples.iloc[0])
mac['ScMaj'] = p1(s.majority.iloc[0])
# permutation control: only tasks with >1 distinct code assignment
pe = perm[~perm.codes.str.startswith('avg_of')]
multi = pe[pe.n_distinct_assignments > 1]
mac['PermTasks'] = str(multi.task.nunique())
sorted_ = multi[multi.codes == 'sorted'].set_index('task')
others = multi[multi.codes != 'sorted'].groupby('task').agg(direct_acc=('direct_acc', 'mean'), agree=('direct_label_agreement_with_sorted', 'mean'))
mac['PermAgreeMin'] = p1(others.agree.min())
mac['PermAgreeMinTask'] = LABEL[others.agree.idxmin()]
mac['PermAgreeMax'] = p1(others.agree.max())
mac['PermAgreeMaxTask'] = LABEL[others.agree.idxmax()]
rng_ = multi.groupby('task').direct_acc.apply(lambda v: v.max() - v.min())
mac['PermDirectRangeMax'] = p1(rng_.max())
mac['PermRangeTask'] = LABEL[rng_.idxmax()]
mac['PermAgreeSixMax'] = p1(others.agree.drop(others.agree.idxmax()).max())
mac['TransformersVer'] = manifest['environment']['packages']['transformers']
mac['TorchVer'] = manifest['environment']['packages']['torch']
mac['ModelCommit'] = manifest['model_commit'][:8]
(G / 'numbers_v2.tex').write_text('% Generated by hpc/make_tex_v2.py from analysis CSVs - do not edit.\n' + ''.join(
    f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))

# ------------------------------------------------------------------ paper table (compact)
rows = ['\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}', '\\specialrule{0.08em}{0pt}{0.65ex}',
        'Task & Maj. & D & D+deb. & G & G inv. \\\\', '\\midrule']
for _, r in main.iterrows():
    rows.append(f'{LABEL[r.task]} & {p1(r.majority)} & {p1(r.direct_acc)} & {p1(r.debiased_acc)} & {p1(r.json_acc)} & {p1(r.json_invalid)} \\\\')
rows += ['\\midrule', f'Task average & {p1(avg.majority)} & {p1(avg.direct_acc)} & {p1(avg.debiased_acc)} & {p1(avg.json_acc)} & {p1(avg.json_invalid)} \\\\',
         '\\bottomrule', '\\end{tabular*}']
(G / 'tab_main.tex').write_text('\n'.join(rows) + '\n')

# ------------------------------------------------------------------ supplement tables
def write(name, lines):
    (G / name).write_text('\n'.join(lines) + '\n')


# S: data
lines = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Task & Raw rows & Evaluated & Excluded & Unknown-label & Dup.\\ texts & Classes \\\\', '\\midrule']
for t in TASKS:
    a = manifest['data'][t]['audit']
    lines.append(f"{LABEL[t]} & {i(a['raw_test_rows'])} & {i(a['evaluated_rows'])} & {i(a['excluded_rows'])} & {i(a['unknown_label_rows'])} & {i(a['duplicate_text_rows_retained'])} & {a['labels']} \\\\")
lines += ['\\midrule', f'Total & {i(sum(manifest["data"][t]["audit"]["raw_test_rows"] for t in TASKS))} & {i(main.n.sum())} & & & & \\\\', '\\bottomrule', '\\end{tabular}']
write('stab_data.tex', lines)

# S: full accuracy with CIs and paired stats
lines = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Task & $n$ & D [95\\% CI] & G [95\\% CI] & P [95\\% CI] & D$-$G [95\\% CI] & Holm $p$ \\\\', '\\midrule']
for _, r in main.iterrows():
    def ci(k):
        return f'{p1(r[k + "_acc"])} [{p1(r[k + "_lo"])}, {p1(r[k + "_hi"])}]'
    lines.append(f'{LABEL[r.task]} & {i(r.n)} & {ci("direct")} & {ci("json")} & {ci("prefix")} & {100 * r.direct_minus_json:+.2f} [{100 * r.direct_minus_json_lo:+.2f}, {100 * r.direct_minus_json_hi:+.2f}] & {("<0.001" if r.holm_p_json < 0.0005 else f"{r.holm_p_json:.3f}")} \\\\')
lines += ['\\bottomrule', '\\end{tabular}']
write('stab_accuracy.tex', lines)

# S: valid-subset control
lines = ['\\begin{tabular}{lrrrr}', '\\toprule', 'Task & G valid rows & G acc.\\ on them & D acc.\\ on them & G$=$D argmax \\\\', '\\midrule']
for j, t in enumerate(TASKS):
    r = main.set_index('task').loc[t]
    df, k = run['records'][t], len(run['labels'][t])
    gv = df.json_pred.between(0, k - 1)
    lines.append(f'{LABEL[t]} & {i(gv.sum())} & {p1(r.json_acc_on_valid)} & {p1(r.direct_acc_on_json_valid)} & {p1(agree_g[j])} \\\\')
lines += ['\\bottomrule', '\\end{tabular}']
write('stab_valid.tex', lines)

# S: invalid taxonomy
cats = [c for c in tax.columns if c != 'valid']
lines = ['\\begin{tabular}{l' + 'r' * (len(cats) + 1) + '}', '\\toprule', 'Task & Valid & ' + ' & '.join(c.replace('_', ' ') for c in cats) + ' \\\\', '\\midrule']
for t in TASKS:
    lines.append(f'{LABEL[t]} & {p1(tax.loc[t, "valid"])} & ' + ' & '.join(p1(tax.loc[t, c]) for c in cats) + ' \\\\')
lines += ['\\bottomrule', '\\end{tabular}']
write('stab_taxonomy.tex', lines)

# S: position bias
lines = ['\\begin{tabular}{llrrr}', '\\toprule', 'Task & Most-predicted class (D) & Pred.\\ share & Gold share & Classes used \\\\', '\\midrule']
for t in TASKS:
    r = top.loc[t]
    lines.append(f"{LABEL[t]} & \\texttt{{{str(r.top_predicted_class).replace('_', chr(92) + '_')}}} & {p1(r.top_predicted_share)} & {p1(r.gold_share_of_that_class)} & {int(r.distinct_classes_predicted)}/{int(r.classes)} \\\\")
lines += ['\\bottomrule', '\\end{tabular}']
write('stab_position.tex', lines)

# S: latency + calibration
lines = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Task & D mean & G mean & P mean & G/D & D p95 & G p95 \\\\', '\\midrule']
for _, r in main.iterrows():
    lines.append(f'{LABEL[r.task]} & {r.direct_ms:.1f} & {r.json_ms:.1f} & {r.prefix_ms:.1f} & {r.speedup_json:.2f} & {r.direct_p95:.1f} & {r.json_p95:.1f} \\\\')
lines += ['\\midrule', f'Task average & {main.direct_ms.mean():.1f} & {main.json_ms.mean():.1f} & {main.prefix_ms.mean():.1f} & {main.json_ms.mean() / main.direct_ms.mean():.2f} & {main.direct_p95.mean():.1f} & {main.json_p95.mean():.1f} \\\\', '\\bottomrule', '\\end{tabular}']
write('stab_latency.tex', lines)

# S: code-assignment robustness
lines = ['\\begin{tabular}{llrrrrr}', '\\toprule', 'Task & Codes & $n$ & D acc. & G acc. & G invalid & D label agreement \\\\', '\\midrule']
for t in TASKS:
    sub = perm[perm.task == t]
    for _, r in sub.iterrows():
        g = '--' if pd.isna(r.json_acc) else p1(r.json_acc)
        gi = '--' if pd.isna(r.json_invalid) else p1(r.json_invalid)
        lines.append(f"{LABEL[t]} & {r.codes.replace('_', chr(92) + '_')} & {i(r.n)} & {p1(r.direct_acc)} & {g} & {gi} & {p1(r.direct_label_agreement_with_sorted)} \\\\")
    lines.append('\\midrule')
lines[-1] = '\\bottomrule'
lines.append('\\end{tabular}')
write('stab_perm.tex', lines)

# S: scaling
for tag, name in (('all_models', 'stab_scaling.tex'), ('no_7b', 'stab_scaling1000.tex')):
    d = sc[tag]
    lines = ['\\begin{tabular}{lrrrrrrr}', '\\toprule', 'Model & $n$ & D & D+deb. & G & G inv. & D ms & G ms \\\\', '\\midrule']
    for _, r in d.iterrows():
        lines.append(f"{r.model.replace('Qwen/', '')} & {i(r.n_examples)} & {p1(r.direct_acc)} & {p1(r.debiased_acc)} & {p1(r.json_acc)} & {p1(r.json_invalid)} & {r.direct_ms:.1f} & {r.json_ms:.1f} \\\\")
    lines += ['\\midrule', f'Majority class & & {p1(d.majority.iloc[0])} & & & & & \\\\', '\\bottomrule', '\\end{tabular}']
    write(name, lines)

# S: instruction strings (from the manifest, i.e. what the run actually used)
lines = ['\\begin{tabular}{lp{0.72\\textwidth}}', '\\toprule', 'Task & Instruction \\\\', '\\midrule']
for t in TASKS:
    lines.append(f"{LABEL[t]} & {manifest['settings']['instructions'][t]} \\\\")
lines += ['\\bottomrule', '\\end{tabular}']
write('stab_instructions.tex', lines)

# S: calibration of D (raw, no temperature fitting)
lines = ['\\begin{tabular}{lrrr}', '\\toprule', 'Task & NLL & Brier (summed) & ECE (\\%) \\\\', '\\midrule']
for _, r in main.iterrows():
    lines.append(f'{LABEL[r.task]} & {r.direct_nll:.3f} & {r.direct_brier:.3f} & {p1(r.direct_ece)} \\\\')
lines += ['\\bottomrule', '\\end{tabular}']
write('stab_calibration.tex', lines)

# S: compute cost from PBS job logs (start/finish stamps); edit COST only from the logs
COST = json.loads((Path(__file__).parent / 'compute_cost.json').read_text())
lines = ['\\begin{tabular}{llr}', '\\toprule', 'Job & Content & Wall time (min) \\\\', '\\midrule']
for row in COST['jobs']:
    assert row['minutes'] is not None, f"compute cost for {row['id']} not filled from logs"
    lines.append(f"{row['id']} & {row['what']} & {row['minutes']:.1f} \\\\")
lines += ['\\midrule', f"Total &  & {sum(r['minutes'] for r in COST['jobs']):.1f} \\\\", '\\bottomrule', '\\end{tabular}']
write('stab_cost.tex', lines)
mac['CostSliceHours'] = f"{sum(r['minutes'] for r in COST['jobs']) / 60:.1f}"
(G / 'numbers_v2.tex').write_text('% Generated by hpc/make_tex_v2.py from analysis CSVs - do not edit.\n' + ''.join(
    f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))

# figures (PDF copies of the analysis outputs)
for f in ('fig1_main', 'fig2_invalid_taxonomy', 'fig3_reliability', 'fig4_code_permutation', 'fig5_scaling', 'fig5_scaling_col'):
    shutil.copy(A / f'{f}.pdf', F / f'{f}.pdf')
    shutil.copy(A / f'{f}.png', F / f'{f}.png')
print('wrote', sorted(p.name for p in G.iterdir()))
print(json.dumps(mac, indent=1))
