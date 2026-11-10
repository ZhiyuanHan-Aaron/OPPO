# Omni-Perception Policy Optimization for Multimodal Emotion Reasoning

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2606.25325-b31b1b.svg)](https://arxiv.org/abs/2606.25325)
[![Conference](https://img.shields.io/badge/ICML-2026-blue)](https://icml.cc/Conferences/2026)
[![Model](https://img.shields.io/badge/🤗%20HuggingFace-Model-yellow)](https://huggingface.co/AaronHan/OPPO)

</div>

---

Official implementation of **OPPO (Omni-Perception Policy Optimization)** for open-vocabulary multimodal emotion reasoning with Qwen2.5-Omni. OPPO combines an **Omni-Perception Reward** for multimodal cue utilization with an **Omni-Perception Loss** for faithful modality-specific reasoning.

## Installation

Python 3.10 and a CUDA environment compatible with the PyTorch version in `requirements.txt` are recommended. Create the local Conda environment from the repository root:

```bash
bash affect_r1/create_env.sh
conda activate "$PWD/.conda-env"
```

If `qwen-omni-utils` is installed from a source checkout, export `QWEN_OMNI_UTILS_SRC=/path/to/qwen-omni-utils/src`. Training uses FlashAttention, so install a build compatible with the active CUDA and PyTorch versions.

## Data

The released metadata is stored in `affect_r1/data/`:

- `sft_5000.jsonl`: SFT records.
- `rl_with_extracted_clues_fixed.jsonl`: RL records with visual, audio, and reasoning clues.
- `rl_rubric_embeddings.pt`: precomputed clue embeddings used by the Omni-Perception Reward and the evidence routing in the Omni-Perception Loss.
- [`mep_bench/`](affect_r1/data/mep_bench/README.md): compact utilization cues and audio/visual faithfulness questions for MEP-Bench.

The JSONL files reference the original media paths; video and audio files are not included. Rewrite the media root before training:

```bash
python3 tools/rebase_data_paths.py \
  affect_r1/data/rl_with_extracted_clues_fixed.jsonl \
  affect_r1/data/rl_with_extracted_clues_local.jsonl \
  --old-root /old/media/root \
  --new-root /new/media/root

python3 tools/rebase_rubric_embeddings.py \
  affect_r1/data/rl_rubric_embeddings.pt \
  affect_r1/data/rl_rubric_embeddings_local.pt \
  --old-root /old/media/root \
  --new-root /new/media/root
```

Use `tools/rebase_data_paths.py` in the same way for `sft_5000.jsonl`. The embedding file is stored with Git LFS; run `git lfs pull` after cloning.

## Supervised Fine-Tuning

The SFT entry point is `affect_r1/submit_sft_fixed.sh`:

```bash
MODEL_PATH=Qwen/Qwen2.5-Omni-7B \
OUTPUT_DIR="$PWD/outputs/oppo_sft" \
bash affect_r1/submit_sft_fixed.sh
```

## Reinforcement Learning

The OPPO reinforcement-learning entry point is `affect_r1/submit_grpo.sh`:

```bash
SFT_MODEL_PATH="$PWD/outputs/oppo_sft" \
OUTPUT_DIR="$PWD/outputs/oppo_rl" \
bash affect_r1/submit_grpo.sh
```

The launcher selects the released RL JSONL and clue embeddings by default. When using rebased copies, pass absolute `TRAIN_DATA` and `RUBRIC_EMB_PATH` paths. Set `DRY_RUN=1` to print the training command without launching it.

The main method parameters added by the launcher map to the implementation as follows:

- **Omni-Perception Reward:** `--reward_funcs` and `--reward_weights` select and weight the cue-coverage reward; `RUBRIC_EMBEDDER_PATH` and `RUBRIC_EMB_PATH` select its encoder and precomputed clue embeddings. The reward is implemented in `affect_r1/affect_reward.py`.
- **Omni-Perception Loss:** `OMNI_PERCEPTION_ENABLED`, `OMNI_PERCEPTION_MASK_RATIO`, `OMNI_PERCEPTION_KL_COEF`, and `OMNI_PERCEPTION_ROUTING_THRESHOLD` control whether the loss is enabled, the masking ratio, loss weight, and evidence-routing threshold. They are passed to the `--omni_perception_*` arguments in `src/open-r1-multimodal/src/open_r1/grpo_qwenomni.py`; the loss is applied in `src/open-r1-multimodal/src/open_r1/trainer/grpo_trainer.py`.

Multi-node and cluster settings can be supplied through the environment variables documented in the launch script.

## Inference

Run MER-UniBench inference with the trained checkpoint:

```bash
MODEL_PATH="$PWD/outputs/oppo_rl/checkpoint-final" \
DATASET_ROOT=/path/to/MER-UniBench \
OUTPUT_ROOT="$PWD/outputs/mer_unibench" \
RUN_NAME=oppo \
CKPT_NAME=checkpoint-final \
bash affect_r1/merbench/submit_merbench_infer.sh
```

Select datasets with a comma-separated `DATASETS` value. The script supports local execution by default and cluster submission with `RUN_MODE=cluster`.

## Evaluation

Evaluate the generated JSONL predictions:

```bash
DATASET_ROOT=/path/to/MER-UniBench \
OUTPUT_ROOT="$PWD/outputs/mer_unibench" \
RUN_NAME=oppo \
CKPT_NAME=checkpoint-final \
DATASETS=OVMERDPlus,MER2024,MELD \
bash affect_r1/merbench/run_merbench_eval.sh
```

The default `ANSWER_SELECTION=full` evaluates the complete answer. Set `SKIP_LLM=1` when LLM-based sentiment conversion is not needed.

## License

Released under the [Apache License 2.0](LICENSE). Dataset media and pretrained models remain subject to their own licenses.
