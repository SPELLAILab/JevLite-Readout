# Direct Decisions or Generated Answers? A JevLite-Inspired Study of Frozen-Model Text Classification

Code, raw run journals and analysis outputs for the AAAI-27 submission.
One frozen Qwen2.5-1.5B-Instruct, three output formats, seven tasks, 36,695 test examples, no training:

* **D** direct readout: argmax over single-token class codes after a forced `{"label":"` prefix
* **G** free JSON generation, strict parse, no repair
* **P** prefix-forced generation, strict parse

Controls: majority class, label-free debiasing, shuffled code assignment (3 code seeds), Qwen2.5 0.5B / 3B / 7B.

## Layout

| path | content |
|---|---|
| `src/run_jev.py` | inference for D / G / P (resumable journals + manifest) |
| `src/analyze_results.py` | independent analysis from journals: Wilson CIs, paired bootstrap, McNemar + Holm, ECE, figures, tables |
| `src/audit_check.py` | independent recomputation of every paper number |
| `src/make_experiments_md.py` | generates the ground-truth numbers file the paper copies from |
| `src/make_tex_v2.py`, `src/make_framework_fig.py`, `src/fig_style.py` | generate the paper's tables and figures (need the paper's `gen_v2/` folder, not included) |
| `results/` | raw per-example journals (`*.jsonl`), manifests, and `analysis/` outputs |
| `data/` | download instructions only |

## Reproduce

```bash
pip install -r requirements.txt
# put the datasets in data/ (see data/README.md)
export JEV_DATA_ROOT=$PWD/data
cd src && python run_jev.py                      # main run (Qwen2.5-1.5B-Instruct, code seed 0)
JEV_CODE_SEED=1 JEV_RUN_TAG=inference-v2-codeseed1 python run_jev.py
JEV_MODEL=Qwen/Qwen2.5-7B-Instruct python run_jev.py   # scaling runs (0.5B / 3B / 7B)
```
Without a GPU, the committed journals in `results/` let you re-run only the analysis:
`python src/analyze_results.py --main results/inference-v2-7ec470b6963946b3 --out results/analysis` (add `--perm` and `--scale` arguments for the code-seed and scaling runs).

Environment used: Python 3.12.13, torch 2.6.0+cu124, transformers 5.8.1, one H100 NVL MIG 1g.24gb slice, bfloat16, greedy decoding, batch size 1. Model commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

## Notes
* Datasets keep their own licences and are not redistributed.
