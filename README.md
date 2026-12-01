# One Offset, Many Models

Code and results for *One Offset, Many Models: A Weight-Space Audit of Decision Models*.

**[Paper (arXiv)](https://arxiv.org/abs/2611.39674)** · **[Project page](https://knoveleng.github.io/one-offset/)**

<p align="center">
  <img src="docs/assets/one_offset_summary.gif" width="720"
       alt="Animation: the Offset Split replaces a release's update by one constant; the constant reaches a plateau across 31 releases; the Shared Offset against a fitted label bias">
  <br><sub>First scene: a schematic 2D picture of one matrix. The other two plot the paper's results.</sub>
</p>

<p align="center">
  <img src="docs/assets/fig_schematic.svg" width="860"
       alt="The Offset Split and the Shared Offset: a decision item and its readout; one changed matrix split into Release, Remainder and Offset; the average offset of several releases added to an untouched base">
</p>

Dozens of groups release small *decision models*: open language models fine-tuned to answer a question about a
record with one of a few labels. What do these separately trained releases have in common? The **Offset Split**
replaces a release's weight update at every changed matrix by its mean effect, a constant offset that cannot read the
prompt, and keeps the input-dependent remainder apart:

$$
\Delta W_k\,x \;=\; \underbrace{\Delta W_k\,\bar x_k}_{\text{offset } b_k} \;+\; \Delta W_k\,(x-\bar x_k),
$$

where $\bar x_k$ is the mean input of matrix $k$ over 300 calibration prompts, measured with the release active.

| Model | Added to $W_k x$ | Reads the prompt |
|---|---|---|
| Base | $0$ | – |
| Release | $\Delta W_k\,x$ | yes |
| Remainder | $\Delta W_k\,(x-\bar x_k)$ | yes |
| **Offset** | $b_k$ | no |

The **Shared Offset** adds the average offset of several releases to the untouched base. On 31 releases from 26
groups on three bases (Qwen3.5-4B, Qwen3.5-2B, Gemma-4-E4B):

- the Offset alone reaches a plateau, +4.5 to +10.7 points on the Decision Index in 20 of the 22 releases that gain
  8 to 25 points; without it, a release keeps a median 94% of its gain (sufficient, not necessary);
- offsets of different groups point the same way, help the same benchmarks and can be exchanged; the Shared Offset
  gains +8.8 to +10.5 points with no training, where a bias fitted on the label logits gains at most +1.2;
- fine-tunes for other purposes lack it, and label-only adapters reach it and little more;
- what the strongest releases add (up to +16 points beyond their offset) is input-dependent and specific to each model.

## Install

```bash
pip install -r requirements.txt     # a CUDA GPU for the stages; the analyses, tables and figures run on CPU
```

## Reproduce the paper

Every number in the paper comes from `results/analysis/*.json`, which the CPU analyses compute from the per-item
outputs of the GPU stages. The analyses never load a model.

```bash
scripts/orchestrate/06_analyses.sh                    # all analyses, tables and figures (CPU)
PYTHONPATH=. python scripts/paper/make_page_data.py   # docs/data.js for the project page
```

The GPU stages, in order (each skips work whose output already exists; `--set run.force=true` recomputes):

```bash
scripts/orchestrate/01_releases.sh       # Offset Split of every release and control, on the three bases
scripts/orchestrate/02_shared_offset.sh  # Shared Offset, exchange test, k-curve, scaled offsets
scripts/orchestrate/03_adapters.sh       # our label-only LoRA adapters and their split
scripts/orchestrate/04_mechanism.sh      # rank-1 adapters, trained offsets, where an adapter acts
scripts/orchestrate/05_own_models.sh     # merges of audited releases (appendix)
```

## Split one release

```bash
python -m pipeline.cli split --set run.base=gemma --set 'defaults.split.repos=["h2oai/h2o-lightning-e4b"]'
python -m pipeline.cli show-config --set run.base=qwen2b      # the resolved configuration
python -m pipeline.analysis.releases                          # one analysis
```

One process is one unit of work; every invocation records its resolved config in `runs/logs/run_configs/`.
`run.cache_only=true` makes loading a model an error.

## Layout

```
config/default.yaml       the only config: paths, bases, releases/controls/adapters, run, defaults.<stage>, study
pipeline/
  cli.py                  python -m pipeline.cli <stage> --set dotted.path=value
  models/                 backbone (the base of this run), HF loading and the label readout, the prompt
  stages/                 GPU / data stages: survey split uoffset repair const lora train bigdata tsdata contam
                          merge polish gapmap inhouse
  analysis/               CPU analyses: releases shared_offset adapters profiles calibration direction mechanism
                          protocol examples merges; evals.py = the one scoring + bootstrap implementation
scripts/orchestrate/      01-06 run scripts, download/ (weight downloads)
scripts/paper/            make_figures.py, make_tables.py, make_cards.py, make_page_data.py
results/analysis/         every output the paper uses (JSON with provenance, plus a rendered .md)
results/figure_data/      the plotted values of every figure
data/                     private two-task evaluation set (evaluation only, not released), sources/ (JevBench copy,
                          licenses, release_cards.json: what the 31 model cards declare)
docs/                     the project page (index.html, data.js, assets/)
formal/                   Lean 4 proofs of the paper's propositions (lake build)
```

## Config and stages

| Block | Holds |
|---|---|
| `paths` | stage outputs, item files, the HF hub cache, external suites |
| `bases` | per base: repo, output tag, layers, weight prefix, LoRA target regex |
| `releases`, `excluded`, `controls`, `adapters`, `shared_offset` | the model registry with display names |
| `run` | `base`, `device`, `cache_only`, `force` |
| `defaults.<stage>` | every parameter of every stage (null = must be set for the run) |
| `mechanism`, `study` | analysis settings: benchmark groups, offset variant, bootstrap (1,000, seed 0), split-half (200), exception rule |

| Stage | What | Output |
|---|---|---|
| `survey` (CPU) | weight-difference statistics of a release | `runs/survey/<repo>.json` |
| `split` | Base / Release / Offset / Remainder; `save_bias`; `shift` (residual states) | `runs/pilots<tag>/A_split_<repo>.jsonl` |
| `uoffset` | Shared Offset, exchange test, k-curve, scaled offsets | `runs/pilots<tag>/A_uoffset*.jsonl` |
| `repair` | split of our own adapters, full item set | `runs/pilots<tag>/A_repair_<arm>.jsonl` |
| `const`, `lora` | rank-1 mechanism; adapter audits and ablations | `A_const_*`, `A_span_*`, `A_lora_*` |
| `train` | training data, LoRA or offset training, teacher labels | `runs/ctrl<tag>/` |
| `bigdata`, `tsdata`, `contam` (CPU) | public pools and mixes; 13-word overlap scan | `runs/ctrl/` |
| `merge`, `polish` | weight merges of releases (appendix) | `A_merge*.jsonl`, `A_polish.jsonl` |

Outputs are `{"meta": {analysis, command, commit, date, study}, "results": {...}}`. Accuracies and differences are
fractions; estimates are `{est, lo, hi, se}` (95% paired bootstrap over items within benchmarks, an item and its
option-reversed copy together). Evaluation sets are never trained on; training items sharing a 13-word sequence with
any evaluation item are dropped.

## Extending

| Addition | How |
|---|---|
| a release or control | one entry in `releases` / `controls`; run `01_releases.sh` |
| a base | one entry in `bases` (tag, layers, key, targets) |
| an offset variant | a mode in `pipeline/stages/split.py`; its name in `study.display` |
| an analysis | `pipeline/analysis/<name>.py` with `compute()` + `render()` + `save()`, settings in `study` |
| a stage parameter | add it to the stage's parser and to `defaults.<stage>` (the CLI rejects unknown or missing keys) |

## Citation

```bibtex
@misc{dang2026oneoffset,
      title={One Offset, Many Models: A Weight-Space Audit of Decision Models}, 
      author={Quy-Anh Dang and Chris Ngo},
      year={2026},
      eprint={2611.39674},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2611.39674}, 
}
```
