# MCDS-Based Neural Network Pruning
### Implementation of the paper: *Graph-Theoretic Model Pruning using MCDS for Efficient Neural Network Compression*

---

## Architecture

```
mcds_pruning/
├── main.py           ← Full pipeline entry point
├── config.py         ← All hyperparameters
├── model.py          ← ResNet-50 adapted for CIFAR-10
├── data_loader.py    ← CIFAR-10 with augmentation
├── graph_builder.py  ← Build cosine-similarity graphs from conv filters
├── mcds_solver.py    ← Greedy MCDS approximation algorithm
├── pruner.py         ← Structural channel pruning
├── trainer.py        ← Baseline training + KD fine-tuning
├── evaluator.py      ← Accuracy, compression, FLOPs, connectivity
└── requirements.txt
```

---

## Pipeline

```
Step 1  Train ResNet-50 on CIFAR-10 (baseline)
Step 2  Collect filter gradients via backward pass
Step 3  Build per-layer cosine-similarity graphs
           Node  = conv filter (output channel)
           Edge  = cosine_sim(fᵢ, fⱼ) > θ
Step 4  Run MCDS approximation
           S(vᵢ) = α·G(vᵢ) + β·C(vᵢ) + γ·E(vᵢ)
           MCDS → set of filters to KEEP
Step 5  Apply structural pruning (conv2 + bn2 + conv3 in bottlenecks)
Step 6  Fine-tune with Knowledge Distillation (teacher = original model)
Step 7  Evaluate: accuracy, compression ratio, FLOPs, connectivity
```

---

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# Full pipeline (train from scratch → prune → finetune → evaluate)
python main.py

# Skip baseline training (load saved checkpoint)
python main.py --skip-train

# Tune the similarity threshold
python main.py --threshold 0.7

# Quick test with fewer epochs
python main.py --epochs 5 --skip-train
```

---

## Key Hyperparameters (config.py)

| Parameter | Default | Description |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.6` | θ: edge created if cosine_sim > θ |
| `ALPHA` | `0.4` | Weight for gradient magnitude G(vᵢ) |
| `BETA` | `0.3` | Weight for degree centrality C(vᵢ) |
| `GAMMA` | `0.3` | Weight for filter energy E(vᵢ) |
| `KD_TEMPERATURE` | `4.0` | Softmax temperature for KD |
| `KD_ALPHA` | `0.7` | KD loss weight vs cross-entropy |

---

## Expected Results (CIFAR-10)

| Metric | Target |
|---|---|
| Accuracy drop | < 2% |
| Compression ratio | ~40–70% |
| FLOPs reduction | ~30–60% |
| Connectivity retention | > 95% |

---

## What Gets Pruned

Only **conv2 layers inside bottleneck blocks** are pruned (the 3×3 convolutions).
This avoids skip-connection dimension conflicts while still achieving significant compression.

The MCDS selects a *minimum connected dominating set* of filters, meaning:
- **Domination** → every unpruned filter is functionally "covered" by a kept filter (handles redundancy)
- **Connectivity** → kept filters form a connected subgraph (preserves information flow)
- **Minimum** → smallest possible set (maximises compression)

---

## Outputs

```
checkpoints/
├── baseline_best.pth    ← Best baseline model weights
└── pruned_best.pth      ← Best fine-tuned pruned model weights

results/
├── results.json         ← All metrics
└── metrics.png          ← Bar chart comparison
```
