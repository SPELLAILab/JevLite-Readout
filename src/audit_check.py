"""Independent audit: recompute the paper's numbers from the raw per-example journals and compare with the TeX.

Deliberately shares NO code with analyze_results.py / make_tex_v2.py: it reads <task>.jsonl and manifest.json directly.
Checks (1) every macro in numbers_v2.tex, (2) every numeric cell of the paper table, (3) accuracy / valid-subset /
latency / data tables in the supplement, (4) permutation and scaling numbers.
Usage: python hpc/audit_check.py RESULTS_DIR TEX_DIR REPORT_MD [DATASET_DIR]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, T, REPORT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
G = T / 'gen_v2'
TASKS = ['hinglish_top', 'banking77', 'tweeteval_sentiment', 'emotion', 'tweeteval_irony', 'snli', 'sst5']
NAME = {'hinglish_top': 'Hinglish-TOP', 'banking77': 'BANKING77', 'tweeteval_sentiment': 'TweetEval sent.', 'emotion': 'Emotion',
        'tweeteval_irony': 'TweetEval irony', 'snli': 'SNLI', 'sst5': 'SST-5'}
results = []  # (item, expected_from_journals, found_in_tex, ok)


def load(dirname):
    d = R / dirname
    contract = json.loads((d / 'manifest.json').read_text())['contract']
    frames = {t: pd.read_json(d / f'{t}.jsonl', lines=True) for t in contract['data'] if (d / f'{t}.jsonl').exists()}
    return contract, frames


def find_dir(pattern):
    return next(p.name for p in sorted(R.iterdir()) if p.is_dir() and re.match(pattern, p.name))


def stats(df, k):
    gold = df.gold.to_numpy()
    known = gold >= 0
    out = {}
    for arm in ('direct', 'json', 'prefix'):
        pred = df[f'{arm}_pred'].to_numpy()
        valid = (pred >= 0) & (pred < k)
        out[arm] = {'acc': float(np.mean(known & valid & (pred == gold))), 'invalid': float(1 - valid.mean()),
                    'ms': float(df[f'{arm}_seconds'].mean() * 1000), 'pred': pred, 'valid': valid}
    # label-free debiasing, cross-fitted in halves
    lp = np.array(df.logits.tolist(), float)
    lp = lp - lp.max(1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    h = len(lp) // 2
    deb = np.concatenate([(lp[:h] - lp[h:].mean(0)).argmax(1), (lp[h:] - lp[:h].mean(0)).argmax(1)])
    out['debiased'] = {'acc': float(np.mean(known & (deb == gold))), 'pred': deb}
    probs = np.array(df.probabilities.tolist(), float)
    conf, hit = probs.max(1)[known], (out['direct']['pred'] == gold)[known]
    bins = np.minimum((conf * 15).astype(int), 14)
    out['ece'] = float(sum((bins == b).mean() * abs(hit[bins == b].mean() - conf[bins == b].mean()) for b in range(15) if (bins == b).any()))
    out['majority'] = float(np.bincount(gold[known], minlength=k).max() / len(gold))
    gv, pv = out['json']['valid'], out['prefix']['valid']
    out['agree_g'] = float(np.mean(out['json']['pred'][gv] == out['direct']['pred'][gv]))
    out['agree_p'] = float(np.mean(out['prefix']['pred'][pv] == out['direct']['pred'][pv]))
    out['acc_g_on_valid'] = float(np.mean((out['json']['pred'] == gold)[gv & known])) if (gv & known).any() else np.nan
    out['acc_d_on_gvalid'] = float(np.mean((out['direct']['pred'] == gold)[gv & known])) if (gv & known).any() else np.nan
    out['n'] = len(df)
    out['n_gvalid'] = int(gv.sum())
    top = np.bincount(out['direct']['pred'][out['direct']['pred'] >= 0], minlength=k)
    out['top_share'] = float(top.max() / top.sum())
    out['top_gold_share'] = float(np.mean(gold == int(top.argmax())))
    return out


def check(item, expected, found, tol=None):
    """expected/found are formatted strings; equal string or numeric within tol."""
    ok = expected == found
    if not ok and tol is not None:
        try:
            ok = abs(float(expected.replace('{,}', '').replace(',', '')) - float(found.replace('{,}', '').replace(',', ''))) <= tol
        except ValueError:
            ok = False
    results.append((item, expected, found, ok))


def macros():
    return dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*?)\}\n', (G / 'numbers_v2.tex').read_text()))


def f1(x):
    return f'{100 * x:.1f}'


def parse_tabular(name):
    rows = []
    for line in (G / name).read_text().splitlines():
        if line.strip().endswith('\\\\') and '\\toprule' not in line and '\\midrule' not in line:
            rows.append([c.strip().rstrip('\\').strip() for c in line.strip()[:-2].split('&')])
    return rows


main_dir = find_dir(r'^inference-v2-[0-9a-f]{16}$')
contract, frames = load(main_dir)
labels = {t: contract['data'][t]['labels'] for t in TASKS}
S = {t: stats(frames[t], len(labels[t])) for t in TASKS}
M = macros()
avg = lambda f: float(np.mean([f(S[t]) for t in TASKS]))

# ------------------------------------------------------------------ (1) macros
check('NExamples', f"{sum(S[t]['n'] for t in TASKS):,}".replace(',', '{,}'), M['NExamples'])
for macro, fn in (('DAvg', lambda s: s['direct']['acc']), ('GAvg', lambda s: s['json']['acc']), ('PAvg', lambda s: s['prefix']['acc']),
                  ('DebAvg', lambda s: s['debiased']['acc']), ('MajAvg', lambda s: s['majority']),
                  ('GInvAvg', lambda s: s['json']['invalid']), ('PInvAvg', lambda s: s['prefix']['invalid'])):
    check(macro, f1(avg(fn)), M[macro])
for macro, arm in (('DLat', 'direct'), ('GLat', 'json'), ('PLat', 'prefix')):
    check(macro, f"{avg(lambda s: s[arm]['ms']):.1f}", M[macro])
check('SpeedupG', f"{avg(lambda s: s['json']['ms']) / avg(lambda s: s['direct']['ms']):.1f}", M['SpeedupG'])
check('SpeedupP', f"{avg(lambda s: s['prefix']['ms']) / avg(lambda s: s['direct']['ms']):.1f}", M['SpeedupP'])
check('EceLo', f1(min(S[t]['ece'] for t in TASKS)), M['EceLo'])
check('EceHi', f1(max(S[t]['ece'] for t in TASKS)), M['EceHi'])
check('NBelowMaj', str(sum(S[t]['direct']['acc'] < S[t]['majority'] for t in TASKS)), M['NBelowMaj'])
check('DGgapAvg', f"{100 * (avg(lambda s: s['direct']['acc']) - avg(lambda s: s['json']['acc'])):.1f}", M['DGgapAvg'])
check('DebGain', f"{100 * (avg(lambda s: s['debiased']['acc']) - avg(lambda s: s['direct']['acc'])):.1f}", M['DebGain'])
check('ValidGapMax', f"{100 * max(abs(S[t]['acc_g_on_valid'] - S[t]['acc_d_on_gvalid']) for t in TASKS):.1f}", M['ValidGapMax'])
check('AgreeGMin', f1(min(S[t]['agree_g'] for t in TASKS)), M['AgreeGMin'])
check('AgreeGMax', f1(max(S[t]['agree_g'] for t in TASKS)), M['AgreeGMax'])
check('AgreePMin', f1(min(S[t]['agree_p'] for t in TASKS)), M['AgreePMin'])
check('HinTopShare', f1(S['hinglish_top']['top_share']), M['HinTopShare'])
check('HinTopGold', f1(S['hinglish_top']['top_gold_share']), M['HinTopGold'])
tot_inv = tot_name = 0
for t in TASKS:
    names = set(labels[t])
    for raw, e in zip(frames[t].raw_output, frames[t].json_error):
        if isinstance(e, str):
            tot_inv += 1
            if e.startswith('label must be an allowed') and json.loads(raw)['label'] in names:
                tot_name += 1
check('InvalidIsLabelName (exact task label name among invalid)', f1(tot_name / tot_inv), M['InvalidIsLabelName'])
check('InvTotal', f'{tot_inv:,}'.replace(',', '{,}'), M['InvTotal'])
check('InvLabelName', f'{tot_name:,}'.replace(',', '{,}'), M['InvLabelName'])
check('TransformersVer', contract['environment']['packages']['transformers'], M['TransformersVer'])
check('ModelCommit', contract['model_commit'][:8], M['ModelCommit'])
for _t, _tag in (('sst5', 'Sst'), ('tweeteval_sentiment', 'Sent'), ('emotion', 'Emo'), ('snli', 'Snli'), ('tweeteval_irony', 'Irony')):
    check(f'Gap{_tag} (D minus G, points)', f"{100 * (S[_t]['direct']['acc'] - S[_t]['json']['acc']):.1f}", M[f'Gap{_tag}'])
    check(f'Inv{_tag} (G invalid %)', f1(S[_t]['json']['invalid']), M[f'Inv{_tag}'])

# ------------------------------------------------------------------ (2) paper Table 1 (every numeric cell)
rows = parse_tabular('tab_main.tex')
body = [r for r in rows if r[0] in NAME.values()]
for r in body:
    t = next(k for k, v in NAME.items() if v == r[0])
    exp = [f1(S[t]['majority']), f1(S[t]['direct']['acc']), f1(S[t]['debiased']['acc']), f1(S[t]['json']['acc']), f1(S[t]['json']['invalid'])]
    for j, (e, f) in enumerate(zip(exp, r[1:6])):
        check(f'Table1 {NAME[t]} col{j + 1}', e, f)
tavg = next(r for r in rows if r[0] == 'Task average')
for j, fn in enumerate((lambda s: s['majority'], lambda s: s['direct']['acc'], lambda s: s['debiased']['acc'], lambda s: s['json']['acc'], lambda s: s['json']['invalid'])):
    check(f'Table1 average col{j + 1}', f1(avg(fn)), tavg[1 + j])
check('Table1 row count', '7', str(len(body)))

# ------------------------------------------------------------------ (3) supplement tables
for r in parse_tabular('stab_data.tex'):
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        check(f'S-data {r[0]} evaluated', f"{S[t]['n']:,}".replace(',', '{,}'), r[2])
for r in parse_tabular('stab_accuracy.tex'):
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        for j, arm in ((2, 'direct'), (3, 'json'), (4, 'prefix')):
            check(f'S-accuracy {r[0]} {arm}', f1(S[t][arm]['acc']), r[j].split(' ')[0])
for r in parse_tabular('stab_valid.tex'):
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        check(f'S-valid {r[0]} rows', f"{S[t]['n_gvalid']:,}".replace(',', '{,}'), r[1])
        check(f'S-valid {r[0]} G acc', f1(S[t]['acc_g_on_valid']), r[2])
        check(f'S-valid {r[0]} D acc', f1(S[t]['acc_d_on_gvalid']), r[3])
        check(f'S-valid {r[0]} agree', f1(S[t]['agree_g']), r[4])
for r in parse_tabular('stab_latency.tex'):
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        for j, arm in ((1, 'direct'), (2, 'json'), (3, 'prefix')):
            check(f'S-latency {r[0]} {arm}', f"{S[t][arm]['ms']:.1f}", r[j])

# ------------------------------------------------------------------ (4) permutation and scaling
perm_runs = {'perm1': [d.name for d in R.iterdir() if d.is_dir() and d.name.startswith('inference-v2-codeseed1')],
             'perm2': [d.name for d in R.iterdir() if d.is_dir() and d.name.startswith('inference-v2-codeseed2')]}
fix = sorted(d.name for d in R.iterdir() if d.is_dir() and d.name.startswith('perm1fix-'))
variants = {t: [('sorted', contract['data'][t]['codebook']['codes'], frames[t])] for t in TASKS}
for tag, dirs in perm_runs.items():
    for dname in dirs:
        c, fr = load(dname)
        for t in TASKS:
            variants[t].append((tag, c['data'][t]['codebook']['codes'], fr[t]))
for dname in fix:  # reruns override the seed-1 cell of their task
    c, fr = load(dname)
    for t in fr:
        variants[t] = [v for v in variants[t] if v[0] != 'perm1'] + [('perm1', c['data'][t]['codebook']['codes'], fr[t])]
for t in TASKS:  # same tag order as the analysis: sorted, perm1, perm2
    variants[t] = sorted(variants[t], key=lambda v: ['sorted', 'perm1', 'perm2'].index(v[0]))
agreements = {}
for t in TASKS:
    seen, distinct = [], []
    for tag, codes, df in variants[t]:
        if codes not in seen:
            seen.append(codes)
            distinct.append((tag, df))
    base = distinct[0][1].direct_pred.to_numpy()
    ag = [float(np.mean(df.direct_pred.to_numpy() == base)) for _, df in distinct[1:]]
    agreements[t] = float(np.mean(ag)) if ag else np.nan
valid_ag = {t: v for t, v in agreements.items() if not np.isnan(v)}
check('PermAgreeMin', f1(min(valid_ag.values())), M['PermAgreeMin'])
check('PermAgreeMax', f1(max(valid_ag.values())), M['PermAgreeMax'])
check('PermTasks (tasks with >1 distinct assignment)', str(len(valid_ag)), M['PermTasks'])
scale_dirs = {'0.5': find_dir(r'^scale-0\.5b-'), '3': find_dir(r'^scale-3b-'), '7': find_dir(r'^scale-7b-')}
first300 = {}
for size, dname in scale_dirs.items():
    c, fr = load(dname)
    first300[size] = {t: stats(fr[t].iloc[:300], len(labels[t])) for t in TASKS}
first300['1.5'] = {t: stats(frames[t].iloc[:300], len(labels[t])) for t in TASKS}
for size, tag in (('0.5', 'Half'), ('1.5', 'OneHalf'), ('3', 'Three'), ('7', 'Seven')):
    st = first300[size]
    check(f'Scale {size}B D', f1(np.mean([st[t]['direct']['acc'] for t in TASKS])), M[f'Sc{tag}D'])
    check(f'Scale {size}B G', f1(np.mean([st[t]['json']['acc'] for t in TASKS])), M[f'Sc{tag}G'])
    check(f'Scale {size}B G invalid', f1(np.mean([st[t]['json']['invalid'] for t in TASKS])), M[f'Sc{tag}Inv'])
    check(f'Scale {size}B debias gain (pp)', f"{100 * (np.mean([st[t]['debiased']['acc'] for t in TASKS]) - np.mean([st[t]['direct']['acc'] for t in TASKS])):+.1f}", M[f'Sc{tag}Gain'])
check('ScN', f"{7 * 300:,}".replace(',', '{,}'), M['ScN'])
# sample-id identity across scale runs (same rows)
ids_ok = all((load(d)[1][t].sample_id.to_numpy()[:300] == frames[t].sample_id.to_numpy()[:300]).all() for d in scale_dirs.values() for t in TASKS)
results.append(('scale runs evaluated the same first-300 rows as the main run', 'True', str(ids_ok), ids_ok))

# ------------------------------------------------------------------ (5) remaining supplement tables, every cell
DATA = Path(sys.argv[4]) if len(sys.argv) > 4 else None
# S-data: raw row counts straight from the dataset files (independent of the manifest)
if DATA is not None:
    def raw_rows(t):
        if t == 'hinglish_top':
            return len(pd.read_csv(DATA / 'Hinglish-TOP-Dataset/Dataset/Human Annotated Data/test.tsv', sep='\t', quoting=3, keep_default_na=False))
        return len(pd.read_csv(DATA / t / 'test.csv', keep_default_na=False))
    for r in parse_tabular('stab_data.tex'):
        if r[0] in NAME.values():
            t = next(k for k, v in NAME.items() if v == r[0])
            check(f'S-data {r[0]} raw rows (dataset file)', f'{raw_rows(t):,}'.replace(',', '{,}'), r[1])
            check(f'S-data {r[0]} excluded', f"{raw_rows(t) - S[t]['n']:,}".replace(',', '{,}'), r[3])
            check(f'S-data {r[0]} classes', str(len(labels[t])), r[6])
            check(f'S-data {r[0]} unknown-label rows', f"{int((frames[t].gold < 0).sum()):,}".replace(',', '{,}'), r[4])
# S-instructions: strings present in the run code
code = (Path(__file__).parent / 'run_jev.py').read_text()
for r in parse_tabular('stab_instructions.tex'):
    if r[0] in NAME.values():
        check(f'S-instructions {r[0]} appears verbatim in run_jev.py', 'True', str(r[1] in code))
# S-taxonomy
def cat(raw, err):
    if not isinstance(err, str): return 'valid'
    if err.startswith('label must be an allowed'): return 'non-code string'
    if err.startswith('expected exactly one label'): return 'wrong fields'
    return 'not JSON / prose'
tax_rows = parse_tabular('stab_taxonomy.tex')
hdr = [l for l in (G / 'stab_taxonomy.tex').read_text().splitlines() if l.startswith('Task &')][0].replace('\\\\', '').split('&')
hdr = [h.strip() for h in hdr]
for r in tax_rows:
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        counts = pd.Series([cat(a, b) for a, b in zip(frames[t].raw_output, frames[t].json_error)]).value_counts(normalize=True)
        for j, colname in enumerate(hdr[1:], start=1):
            key = 'valid' if colname == 'Valid' else colname.replace('not JSON / prose', 'not JSON / prose')
            check(f'S-taxonomy {r[0]} {colname}', f1(counts.get(key, 0.0)), r[j])
# S-position
for r in parse_tabular('stab_position.tex'):
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        pred = S[t]['direct']['pred']
        cnt = np.bincount(pred[pred >= 0], minlength=len(labels[t]))
        top = int(cnt.argmax())
        check(f'S-position {r[0]} class', labels[t][top].replace('_', '\\_'), re.sub(r'\\texttt\{(.*)\}', r'\1', r[1]))
        check(f'S-position {r[0]} share', f1(cnt.max() / cnt.sum()), r[2])
        check(f'S-position {r[0]} gold share', f1(float(np.mean(frames[t].gold.to_numpy() == top))), r[3])
        check(f'S-position {r[0]} classes used', f'{int((cnt > 0).sum())}/{len(labels[t])}', r[4])
# S-calibration
for r in parse_tabular('stab_calibration.tex'):
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        pr = np.array(frames[t].probabilities.tolist(), float)
        g = frames[t].gold.to_numpy(); kn = g >= 0
        py = pr[kn][np.arange(kn.sum()), g[kn]]
        check(f'S-calibration {r[0]} NLL', f'{-np.mean(np.log(np.maximum(py, 1e-12))):.3f}', r[1])
        check(f'S-calibration {r[0]} Brier', f'{np.mean(np.sum((pr[kn] - np.eye(pr.shape[1])[g[kn]]) ** 2, axis=1)):.3f}', r[2])
        check(f'S-calibration {r[0]} ECE', f1(S[t]['ece']), r[3])
# S-latency p95 and G/D
for r in parse_tabular('stab_latency.tex'):
    if r[0] in NAME.values():
        t = next(k for k, v in NAME.items() if v == r[0])
        check(f'S-latency {r[0]} G/D', f"{S[t]['json']['ms'] / S[t]['direct']['ms']:.2f}", r[4])
        check(f'S-latency {r[0]} D p95', f"{np.quantile(frames[t].direct_seconds * 1000, .95):.1f}", r[5])
        check(f'S-latency {r[0]} G p95', f"{np.quantile(frames[t].json_seconds * 1000, .95):.1f}", r[6])
# S-permutation: every row
for r in parse_tabular('stab_perm.tex'):
    if r[0] in NAME.values() and not r[1].startswith('avg'):
        t = next(k for k, v in NAME.items() if v == r[0])
        seen, distinct = [], []
        for tag, codes, df in variants[t]:
            if codes not in seen:
                seen.append(codes); distinct.append((tag, df))
        df = dict(distinct)[r[1]]
        st = stats(df, len(labels[t]))
        check(f'S-perm {r[0]} {r[1]} D acc', f1(st['direct']['acc']), r[3])
        check(f'S-perm {r[0]} {r[1]} G acc', f1(st['json']['acc']), r[4])
        check(f'S-perm {r[0]} {r[1]} G invalid', f1(st['json']['invalid']), r[5])
        check(f'S-perm {r[0]} {r[1]} agreement', f1(float(np.mean(df.direct_pred.to_numpy() == distinct[0][1].direct_pred.to_numpy()))), r[6])
# S-permutation: averaged-probability rows
for r in parse_tabular('stab_perm.tex'):
    if r[0] in NAME.values() and r[1].startswith('avg'):
        t = next(k for k, v in NAME.items() if v == r[0])
        seen, distinct = [], []
        for tag, codes, df in variants[t]:
            if codes not in seen:
                seen.append(codes); distinct.append((tag, df))
        avgp = np.mean([np.array(df.probabilities.tolist(), float) for _, df in distinct], axis=0)
        g = distinct[0][1].gold.to_numpy(); pr = avgp.argmax(1)
        check(f'S-perm {r[0]} {r[1]} D acc', f1(float(np.mean((g >= 0) & (pr == g)))), r[3])
        check(f'S-perm {r[0]} {r[1]} agreement', f1(float(np.mean(pr == distinct[0][1].direct_pred.to_numpy()))), r[6])
        check(f'S-perm {r[0]} {r[1]} m equals number of distinct assignments', r[1].split('_')[-1], str(len(distinct)))
# S-scaling (300 rows all sizes; 1000 rows for 0.5/1.5/3B)
def scale_row(frames_by_task, first):
    st = {t: stats(frames_by_task[t].iloc[:first[t]], len(labels[t])) for t in TASKS}
    return dict(n=sum(first.values()), d=np.mean([st[t]['direct']['acc'] for t in TASKS]), deb=np.mean([st[t]['debiased']['acc'] for t in TASKS]),
                g=np.mean([st[t]['json']['acc'] for t in TASKS]), inv=np.mean([st[t]['json']['invalid'] for t in TASKS]),
                dms=np.mean([st[t]['direct']['ms'] for t in TASKS]), gms=np.mean([st[t]['json']['ms'] for t in TASKS]))
model_frames = {'Qwen2.5-0.5B-Instruct': load(scale_dirs['0.5'])[1], 'Qwen2.5-1.5B-Instruct': frames,
                'Qwen2.5-3B-Instruct': load(scale_dirs['3'])[1], 'Qwen2.5-7B-Instruct': load(scale_dirs['7'])[1]}
for fname, cap, models in (('stab_scaling.tex', 300, list(model_frames)), ('stab_scaling1000.tex', 1000, ['Qwen2.5-0.5B-Instruct', 'Qwen2.5-1.5B-Instruct', 'Qwen2.5-3B-Instruct'])):
    for r in parse_tabular(fname):
        if r[0] in model_frames and r[0] in models:
            first = {t: min(cap, len(model_frames[r[0]][t]), *[len(model_frames[m][t]) for m in models]) for t in TASKS}
            row = scale_row(model_frames[r[0]], first)
            for j, key, fmt in ((1, 'n', lambda v: f'{int(v):,}'.replace(',', '{,}')), (2, 'd', f1), (3, 'deb', f1), (4, 'g', f1), (5, 'inv', f1), (6, 'dms', lambda v: f'{v:.1f}'), (7, 'gms', lambda v: f'{v:.1f}')):
                check(f'{fname} {r[0]} col{j}', fmt(row[key]), r[j])
# S-cost minutes come from compute_cost.json (the cluster job logs are not part of this repository).

# ------------------------------------------------------------------ report
bad = [r for r in results if not r[3]]
lines = ['# Independent recomputation audit', '',
         f'Recomputed from raw journals (no shared code with the analysis scripts): **{len(results) - len(bad)} / {len(results)} checks match**.', '']
if bad:
    lines += ['## MISMATCHES', '', '| item | recomputed | in TeX |', '|---|---|---|'] + [f'| {i} | {e} | {f} |' for i, e, f, _ in bad] + ['']
lines += ['## All checks', '', '| item | recomputed | in TeX | ok |', '|---|---|---|---|'] + [f"| {i} | {e} | {f} | {'yes' if ok else 'NO'} |" for i, e, f, ok in results]
REPORT.write_text('\n'.join(lines) + '\n')
print(f'{len(results) - len(bad)}/{len(results)} checks match; report: {REPORT}')
for i, e, f, _ in bad:
    print('MISMATCH', i, 'recomputed=', e, 'tex=', f)
