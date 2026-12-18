# Speculative decoding with a distilled Qwen draft

Train Qwen2.5-0.5B-Instruct LoRA adapters against a frozen Qwen2.5-3B-Instruct target and compare each against the stock draft and target alone. The experiment follows the draft-generated trajectory idea from [DistillSpec](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8766fbc68e1ed1cdef712ce273e0a363-Abstract-Conference.html).

![Three stages of speculative decoding: propose, verify, and commit](decoder-flow.gif)

## Deferred draft forward benchmark

On Kaggle T4, the optimized decoder defers the final draft forward until target verification. A fully accepted block processes the last proposal and bonus token together. On rejection, the draft cache rolls back and processes the correction token. The paired benchmark reused the same Reverse KL checkpoint on 64 fixed GSM8K prompts with three repeats and draft length 5.

| Decoder | Median tok/s | Median request latency | Draft calls per output token | Acceptance |
|---|---:|---:|---:|---:|
| Target-only | 23.72 | 5.40 s | — | — |
| Original Reverse KL | 24.94 | 5.04 s | 1.267 | 75.3% |
| Deferred-forward Reverse KL | **28.40** | **4.43 s** | **1.054** | **75.2%** |

The optimized decoder was **13.9% faster than original Reverse KL** and **19.8% faster than target-only** in this benchmark. Draft forward calls per output token fell by **16.8%**. These results describe inference performance on this T4 setup.

[Comparison chart](results/draft-forward-comparison.png) · [Summary CSV](results/draft-forward-summary.csv) · [Request timings](results/draft-forward-request-timings.csv) · [Benchmark notebook](kaggle-optimization.ipynb) · [Full benchmark ZIP](https://github.com/PRINCE2-AI/qwen-speculative-distillation/releases/tag/v0.2.0) · [Kaggle run](https://www.kaggle.com/code/primce1/qwen-gsm8k-latency-profile/output?scriptVersionId=383858317)

## Kaggle T4 results

Both experiments used FP16 and batch size one. The table compares the stock and reverse-KL drafts at the same draft length, selected by the fastest speculative configuration on each dataset.

| Dataset | Held-out prompts | Draft length | Stock acceptance | Reverse-KL acceptance | Stock tok/s | Reverse-KL tok/s | Target-only tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 64 | 5 | 74.1% | 75.7% | 23.93 | 24.01 | 25.68 |
| MBPP | 48 | 3 | 73.4% | 73.7% | 22.94 | 22.99 | 26.99 |

Reverse KL improved acceptance by 1.6 percentage points on GSM8K and 0.3 on MBPP for these configurations. Target-only decoding had the highest measured throughput on both datasets. Each condition ran once, so the small throughput differences between draft variants need repeat measurements.

**GSM8K accuracy note.** The historical CSV used a 128-token cap for latency measurement and a strict `####` parser, so its 0.0%–3.13% exact-match scores should not be read as full-length GSM8K accuracy. The exact-arithmetic sampler preserves the target distribution, and `test_sampling_marginal` checks this empirically on a toy distribution. MBPP measures decoding performance and saves completions. It does not report pass@1.

The Kaggle outputs include benchmark CSVs, plots and trained LoRA adapters. Access follows the notebook's sharing settings. [GSM8K run](https://www.kaggle.com/code/primce1/qwen-draft-distillation-and-speculative-decoding/output?scriptVersionId=383814264) · [MBPP run](https://www.kaggle.com/code/primce1/qwen-draft-distillation-and-speculative-decoding/output?scriptVersionId=383814455)

## Latency profiling

A follow-up on 16 fixed GSM8K prompts used three shuffled timing repeats, draft length 5, and the same trained Reverse KL adapter. The full 64-prompt comparison above measured higher target-only throughput. The smaller profile measured the following results.

| Variant | Median tok/s | Median request latency | Acceptance |
|---|---:|---:|---:|
| Target-only | 23.03 | 5.38 s | — |
| Stock draft | 23.72 | 5.28 s | 72.3% |
| Reverse KL | 24.28 | 5.16 s | 74.2% |

Reverse KL delivered 5.4% higher median throughput than target-only in this 16-prompt profile. In a separate four-prompt CUDA-event pass, its mean request spent 3.86 s in draft generation and 1.08 s in target verification. Sampling, cache handling and host gaps accounted for approximately 0.054 s. Forward-call intervals can include stream idle time.

[Latency chart](results/latency_breakdown.png) · [Summary CSV](results/profile_summary.csv) · [Stage timings](results/stage_timings.csv) · [Profiler notebook](kaggle-profile.ipynb) · [Kaggle outputs and GPU trace](https://www.kaggle.com/code/primce1/qwen-gsm8k-latency-profile/output?scriptVersionId=383851258)

## Kaggle

Import the standalone notebook `kaggle.ipynb`, select a GPU accelerator, and turn on Internet for model, dataset and package downloads. The preflight uses one GPU, including on a multiple-GPU instance. The notebook contains its source and requires no GitHub repository or API token. See [Kaggle Notebook session options](https://www.kaggle.com/docs/notebooks).

Run with `PROFILE = "smoke"` first. Set it to `"math"` for the main GSM8K run or `"code"` for a separate MBPP run. Both can share the same base draft weights. The final notebook cell packages artifacts from the selected run. Use Kaggle Save Version with Run All to persist those artifacts.

From a CUDA-enabled terminal, install CUDA PyTorch for your environment, then run:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --out results/math
python experiment.py --out results/code --domain code --train 120 --evaluate 48
```

The math defaults use 256 training trajectories and 64 held-out prompts to limit initial GPU usage. A larger math run can use `--train 1024 --evaluate 200 --repeats 3`. Pick a new output directory when changing parameters. Reusing an identical run directory resumes finished rollouts, adapters and benchmark conditions. An interrupted adapter trains again from the beginning. For reproducibility across machines, pass immutable dataset and model revisions and use matching PyTorch and GPU setups.

Speculative sweeps use `--defer-last-draft` by default. Use `--no-defer-last-draft` for the original decoder. Keep separate output directories when comparing modes. The historical sweep CSVs used the original decoder. The 28.40 tok/s result comes from the paired T4 benchmark above.

## Experiment design

- The stock draft samples a fixed rollout set from the training split at temperature 0.7. All three objectives train on the same rollouts, data order and LoRA initialization. These trajectories are sampled from the initial draft once and reused. Online policy refresh is outside this experiment.
- Teacher and student distributions use every vocabulary entry at completion prediction positions. The frozen teacher recomputes logits for each training example. Forward KL is target-to-draft, reverse KL is draft-to-target, and JSD uses the mean distribution. There is no top-k truncation.
- The sampler verifies draft blocks, samples a residual correction on rejection, rolls back both caches, and uses a target bonus token when a full block is accepted. The next target call processes the prior round's correction or bonus alongside the new draft block.
- Each adapter is merged before benchmarking. The target and draft use FP16, batch size one and identical prompt formatting and generation limits. The warm-up is excluded. Timings include CUDA synchronization at request boundaries, prefill and autoregressive generation. Peak allocated memory is the PyTorch high-water mark after warm-up with the models resident.
- Acceptance uses all proposed tokens as the denominator, including unused proposals after the first rejection. Accepted tokens per round excludes bonus/correction tokens. Speedup is measured against the same target-only loop. The sampler preserves the target distribution in exact arithmetic, while FP16 kernels can introduce small numerical differences. Individual sampled answers can differ across variants.
- GSM8K numeric accuracy is a secondary metric with a strict `####` answer parser and separate parse rate. The MBPP profile reports decoding metrics and saves completions for later evaluation. It does not execute generated code or report pass@1. The math and code adapters are independently trained and can be selected by loading the desired adapter folder onto the same base draft.

## Artifacts

`config.json` records configuration, model commits, prompt fingerprint and hardware. `rollouts.json` stores the stock draft trajectories. The adapter folders contain LoRA checkpoints and losses. `benchmark.csv`, `benchmark.md`, and `benchmark.png` contain the aggregate measurements. Per-condition JSON files preserve sampled answers and timings.

This package includes the experiment runner. Trained weights and GPU measurements are generated by the notebook run.
