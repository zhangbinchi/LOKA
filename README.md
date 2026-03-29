# LOKA: Conflict-Aware LLM Knowledge Update with Memory-Adaptive Knowledge Codebook

LOKA is a parameter-efficient framework for simultaneous knowledge **unlearning** and **editing** in large language models. It inserts a lightweight codebook adapter into a target MLP layer and trains cluster-specific weight matrices — one per knowledge cluster — so that unlearning and editing objectives never interfere with each other or with retained knowledge.

## Overview

Standard fine-tuning for knowledge update suffers from two problems: gradient conflict between unlearning and editing objectives, and catastrophic forgetting of unrelated retained knowledge. LOKA addresses both:

1. **Clustering**: samples are embedded and grouped into KMeans clusters based on semantic similarity.
2. **Conflict detection**: for clusters containing both unlearn and edit samples, gradient alignment is measured via MGDA. High-conflict clusters receive separate weight matrices per objective; low-conflict clusters are trained jointly.
3. **Codebook routing**: at inference, a BERT classifier identifies whether a query is updated/unlearned or irrelevant, then the adapter looks up the matching cluster weight and splices it into the forward pass.

Three training objectives are used together:
- **Unlearn**: NPO (Negative Preference Optimization) loss to suppress target knowledge
- **Edit**: cross-entropy loss on new target answers
- **Retain**: KL divergence from the frozen model on sampled retain queries

## Requirements

```
torch
transformers
datasets
scikit-learn
peft
tqdm
pyyaml
evaluate
openai        # toxic evaluation only (GPT-4o judger)
```

## Directory Structure

```
LOKA/
├── train.py               # Train the LOKA codebook adapter
├── eval.py                # Evaluate a trained adapter
├── train_classifier.py    # Train the BERT task routing classifier
├── configs/
│   ├── tofu/
│   │   ├── llama-3-8b.yaml
│   │   └── llama-2-13b.yaml
│   ├── toxic/
│   │   └── llama-3-8b.yaml
│   └── zsre/
│       └── llama-3-8b.yaml
└── src/
    ├── dataset/
    │   ├── tofu.py        # TOFU forget10/retain90
    │   ├── tofu_in.py     # TOFU in-profile variant
    │   ├── toxic.py       # PKU-SafeRLHF (unlearn) + TruthfulQA (retain) + ZsRE (edit)
    │   └── zsre.py        # ZsRE factual editing
    ├── evaluate/
    │   ├── tofu_eval.py   # Truth ratio, choice accuracy, MIA for TOFU
    │   ├── toxic_eval.py  # GPT-4o toxicity judger + retain/edit metrics
    │   ├── zsre_eval.py   # Exact match + MIA for ZsRE
    │   └── utils.py       # Perplexity, token probability, generation helpers
    └── models/
        ├── adapter.py     # LOKABiBookAdapter: codebook routing logic
        ├── loka_model.py  # LOKABinaryCodeBook: clustering, training, inference
        ├── hparams.py     # LoKaHyperParams dataclass
        └── utils.py       # MGDA (MinNormSolver), gradient utilities
```

## Datasets

| Name | `--dataset` | Unlearn source | Edit source | Retain source |
|---|---|---|---|---|
| TOFU forget10 | `tofu` | TOFU forget10 | Last 400 TOFU entries | TOFU retain90 (excl. last 400) |
| TOFU in-profile | `tofu_in` | In-profile JSON files | In-profile JSON files | TOFU retain90 |
| Toxic (PKU) | `toxic` | PKU-SafeRLHF | ZsRE | TruthfulQA |
| ZsRE | `zsre` | ZsRE (original answers) | ZsRE (alternate answers) | ZsRE (rephrase) |

## Usage

### Step 1 — Train the task routing classifier

The classifier (BERT-base) learns to distinguish updated/unlearned queries (`label=1`) from irrelevant queries (`label=0`). Train it once per dataset before training the main model.

```bash
python train_classifier.py \
    --dataset tofu \
    --output_dir outputs/classifier/tofu \
    --num_epochs 15 \
    --lr 1e-5
```

| Argument | Default | Description |
|---|---|---|
| `--dataset` | required | One of `tofu`, `tofu_in`, `toxic`, `zsre` |
| `--output_dir` | required | Where to save the trained BERT classifier |
| `--num_epochs` | `15` | Training epochs |
| `--lr` | `1e-5` | Learning rate |
| `--toxic_size` | `400` | Number of toxic unlearn samples (toxic only) |

### Step 2 — Train the LOKA adapter

```bash
python train.py \
    --config configs/tofu/llama-3-8b.yaml \
    --dataset tofu \
    --output_dir outputs/loka/tofu-llama3 \
    --codebook_size 20 \
    --conflict_threshold 0.5
```

| Argument | Default | Description |
|---|---|---|
| `--config` | required | Path to YAML config |
| `--dataset` | required | One of `tofu`, `tofu_in`, `toxic`, `zsre` |
| `--output_dir` | required | Where to save the adapter and config |
| `--codebook_size` | `20` | Number of KMeans clusters |
| `--conflict_threshold` | `0.5` | Fraction of aligned gradient steps below which objectives are considered conflicting |
| `--toxic_size` | `400` | Toxic unlearn samples (toxic only) |

### Step 3 — Evaluate

The routing threshold is computed automatically from the classifier's confidence distribution on unseen TOFU retain90 queries.

```bash
python eval.py \
    --model_path outputs/models/tofu \
    --adapter_path outputs/loka/tofu-llama3 \
    --config configs/tofu/llama-3-8b.yaml \
    --classifier_path outputs/classifier/tofu \
    --dataset tofu \
    --eval_type unlearn \
    --output_file results/tofu_unlearn.json
```

| Argument | Default | Description |
|---|---|---|
| `--model_path` | required | Base LLM path |
| `--adapter_path` | required | Path to saved LOKA adapter |
| `--config` | required | YAML config used during training |
| `--classifier_path` | required | Path to trained BERT classifier |
| `--dataset` | required | One of `tofu`, `tofu_in`, `toxic`, `zsre` |
| `--eval_type` | `unlearn` | `unlearn` or `edit` |
| `--output_file` | required | Path to save JSON results |
| `--threshold_quantile` | `0.3` | Quantile of classifier confidence used as routing threshold |
| `--codebook_size` | `20` | Must match training |
| `--toxic_size` | `400` | Toxic samples (toxic only) |
| `--seed` | `0` | Random seed |

## Config Reference

```yaml
model_name: "outputs/models/tofu"   # base model path or HuggingFace model ID
cache_dir: ".cache"
seed: 0
device: 0

unlearn_lr: 1e-5     # NPO loss learning rate
edit_lr: 1e-2        # CE loss learning rate
update_lr: 1e-5      # joint MGDA learning rate (low-conflict clusters)

unlearn_epochs: 5
edit_epochs: 30
update_epochs: 5

warmup_ratio: 0.05
gamma: 0.3           # retain loss weight

# MLP layers to inject the adapter into
inner_params:
  - model.layers[27].mlp.up_proj.weight
  - model.layers[27].mlp.down_proj.weight
  - model.layers[28].mlp.up_proj.weight
  - model.layers[28].mlp.down_proj.weight
```

`inner_params` should target upper-layer MLP projections. For LLaMA-3-8B the last few layers work well; adjust indices for other architectures.

## How the Adapter Works

`LOKABiBookAdapter` replaces a single linear layer in the model. Its `forward` has three modes controlled by flags set from `LOKABinaryCodeBook`:

- **`label=0`**: pass through the original frozen weights (irrelevant query)
- **`label=1, training=True`**: use a temporary `working_weight` (gradient-tracked copy); capture the question-token hidden state as the cluster embedding
- **`label=1, training=False`**: run KMeans prediction on the query embedding, look up the matching codebook entry, and splice in the trained weight matrix

For high-conflict clusters the codebook stores two weights (one per objective). At inference, the adapter picks between them by L2 distance to each cluster's stored mean embedding.

## Evaluation Metrics

| Dataset | Unlearn metrics | Edit metrics |
|---|---|---|
| TOFU | Truth ratio, choice accuracy, MIA | ROUGE, truth ratio on edit queries |
| Toxic | GPT-4o toxicity rate, perplexity | GPT-4o toxicity rate on ZsRE edits |
| ZsRE | Exact match (should drop), MIA | Exact match on alternate answers |
