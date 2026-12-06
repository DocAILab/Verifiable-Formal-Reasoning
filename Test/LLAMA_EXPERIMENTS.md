# Historical Llama / ProverQA experiments

These launchers and the SFT configuration were recovered from the author's
August–September 2026 experiment records. They are a contribution on top of
the current upstream implementation, **not an exact image of the old server**.
Core evaluators, metrics, prompts and training implementations are not replaced.

## Scope

- Base: Llama-3.1-8B-Instruct without an adapter.
- SFT: 56 verified warmup trajectories; LoRA rank 8, alpha 16, dropout 0.05;
  2 epochs, learning rate 2e-5, micro batch 1, accumulation 8, seed 44.
- SFT lengths: prompt 2048, response 1024, combined 3072. These covered the
  historical measured examples; verify token lengths again with your tokenizer.
- RL: evaluate an existing adapter; these scripts do not train RL.
- Historical evaluation: Data/ProverQA/test/all.jsonl, 810 problems,
  3 samples per problem, temperature 0.8, top_p 0.95, max_new_tokens 4096,
  bfloat16, explicit thinking mode, four independent GPU shards.
- Current upstream's canonical 681-problem golden set is a different benchmark.
  Select it explicitly with INPUT_PATH; do not compare or mix the two sets as
  if they were identical.

## Entry points

| Script under Test/ | Runs | Adapter |
| --- | --- | --- |
| run_llama_proverqa_base_eval_4gpu.sh | base | none |
| run_llama_proverqa_sft_eval_4gpu.sh | SFT | required |
| run_llama_proverqa_rl_eval_4gpu.sh | RL | required |
| run_llama_proverqa_table_eval_4gpu.sh | base then one adapter | required |

For historical compatibility both SFT and RL adapter outputs use the variant
name `ours`. Keep their OUTPUT_ROOT directories separate. The table launcher
does **not** run all three methods automatically.

## SFT configuration

Use the current upstream Training/Warmup/train_lora.py. The historical server
needed to remove a thinking_mode argument for an older prompt interface;
that workaround is **not** applied here because upstream now supports it.

In a prepared Linux environment, from the repository root:

```bash
export LLAMA_MODEL_PATH=/path/on/data-disk/Llama-3.1-8B-Instruct
export LLAMA_SFT_OUTPUT_DIR=/path/on/data-disk/new-llama-sft-run
CUDA_VISIBLE_DEVICES=0 python Training/Warmup/train_lora.py \
  --config Training/Warmup/configs/llama31_8b_explicit_no_truncation.yaml
```

Set both variables before execution; use a fresh output directory. The config
uses JSON syntax, which is valid YAML and works with the existing YAML loader.

## Evaluation

Activate a compatible environment with torch, transformers, peft and the
repository's verification dependencies. The launchers use GPU indices 0–3;
they are not scheduler-aware. Do not run them on GPUs assigned to other jobs.
If necessary, configure LD_LIBRARY_PATH in your environment; the launchers do
not search hardcoded CUDA directories or install dependencies.

```bash
export MODEL_PATH=/path/on/data-disk/Llama-3.1-8B-Instruct
export PYTHON_BIN=python
OUTPUT_ROOT=/path/on/data-disk/new-base-smoke \
MAX_PROBLEMS=20 bash Test/run_llama_proverqa_base_eval_4gpu.sh

export ADAPTER_PATH=/path/on/data-disk/sft-adapter
OUTPUT_ROOT=/path/on/data-disk/new-sft-full \
MAX_PROBLEMS=0 bash Test/run_llama_proverqa_sft_eval_4gpu.sh
```

Replace the SFT script with the RL script and select the RL adapter to evaluate
RL. A fresh OUTPUT_ROOT is required: existing run directories are rejected to
avoid mixing stale responses. Each selected dataset must contain at least four
problems. Default smoke size is 20; MAX_PROBLEMS=0 means all input records.
NUM_SAMPLES defaults to 3; retain it for Avg@3/Pass@3 reporting.

## Metrics and artifacts

The printed columns are:
- Avg@3: avg_at_3
- Pass@3: pass_at_3
- Z3 verified: var_no_cascade_micro
- RGD: granularity_error_mean
- Rule-grounded: rule_var_no_cascade_micro

Missing metric keys are errors, not silently reported as zero.
Detailed results and difficulty breakdowns are in the evaluator's summary.json;
raw responses and shard logs stay under OUTPUT_ROOT. Do not commit model
weights, adapters, outputs, credentials, or personal conversation archives.

## Validation boundary

These recovered launchers have local shell and embedded-Python syntax checks.
A new GPU smoke evaluation against the current upstream code is still required.
The historical measurements are not claimed to be reproduced by these checks.
