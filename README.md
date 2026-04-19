# MCDS-Based Neural Network Pruning

### Minimum Connected Dominating Set Framework for Structured Graph-Based Pruning

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-ff4b4b.svg)](https://streamlit.io)

---

## 🧠 Overview

This project implements a principled graph-theoretic framework for **structured neural network pruning** using the **Minimum Connected Dominating Set (MCDS)** problem. Instead of using simple heuristics to remove "unimportant" filters, MCDS identifies the **smallest computational backbone** that:

- **Dominates** — every unpruned filter is functionally covered by a kept filter (eliminates redundancy)
- **Connects** — kept filters form a connected subgraph (preserves information flow)
- **Minimises** — uses the smallest possible set (maximises compression)

## Architecture

```
mcds_pruning/
├── main.py              ← Full pipeline entry point (9-step workflow)
├── config.py            ← All hyperparameters (centralised)
├── model.py             ← ResNet-50 adapted for CIFAR-10
├── data_loader.py       ← CIFAR-10 with augmentation + val split
├── graph_builder.py     ← Similarity graphs (weight/activation/hybrid modes)
├── mcds_solver.py       ← 3-phase greedy MCDS approximation
├── pruner.py            ← Structural channel pruning (tensor surgery)
├── trainer.py           ← Baseline SGD + KD fine-tuning with history tracking
├── evaluator.py         ← Comprehensive metrics + JSON export
├── baselines.py         ← Comparison methods (magnitude/random/uniform)
├── sensitivity.py       ← Threshold & scoring weight sweep analysis
├── dashboard.py         ← 6-tab Streamlit + Plotly interactive dashboard
├── generate_demo_data.py← Demo data generator for dashboard preview
├── utils.py             ← Logging, seeds, timing utilities
└── requirements.txt
```

---

## 🚀 Pipeline

```
Step 1  Train ResNet-50 on CIFAR-10 (baseline)
Step 2  Collect filter gradients via backward pass
Step 3  Build per-layer similarity graphs
           Node  = conv filter (output channel)
           Edge  = similarity(fᵢ, fⱼ) > θ
           Modes = weight | activation | hybrid
Step 4  Run MCDS approximation
           S(vᵢ) = α·G(vᵢ) + β·C(vᵢ) + γ·E(vᵢ)
           MCDS → set of filters to KEEP
Step 5  Apply structural pruning (conv2 + bn2 + conv3 in bottlenecks)
Step 6  Fine-tune with Knowledge Distillation (teacher = original model)
Step 7  Run baseline comparisons (magnitude, random, uniform)
Step 8  Run sensitivity analysis (threshold + scoring weight sweeps)
Step 9  Evaluate & export comprehensive results for dashboard
```

---

## 📦 Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🎯 Usage

```bash
# Full pipeline (train → prune → finetune → evaluate → compare)
python main.py

# Skip baseline training (load saved checkpoint)
python main.py --skip-train

# Tune the similarity threshold
python main.py --threshold 0.7

# Run with sensitivity analysis
python main.py --sensitivity

# Launch dashboard after pipeline
python main.py --dashboard

# Quick demo: generate sample data and launch dashboard
python generate_demo_data.py
streamlit run dashboard.py
```

---

## 📊 Dashboard

The interactive 6-tab dashboard provides comprehensive visualization:

| Tab | Contents |
|-----|----------|
| 📊 **Overview** | Accuracy gauge, parameter comparison, key metrics cards |
| 🔍 **Layer Analysis** | Per-layer filter counts, pruning ratios, graph density |
| 🕸️ **Graph Viz** | Interactive similarity graph with MCDS selection overlay |
| 📈 **Training Curves** | Loss/accuracy curves for baseline + fine-tuning |
| ⚖️ **Method Comparison** | MCDS vs magnitude vs random vs uniform (radar chart) |
| 🎛️ **Sensitivity** | Threshold sweep, scoring weight analysis |

**Quick start:**
```bash
python generate_demo_data.py    # Create demo data
streamlit run dashboard.py      # Launch dashboard
```

---

## ⚙️ Key Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.6` | θ: edge created if similarity > θ |
| `SIMILARITY_MODE` | `'weight'` | Similarity metric: `weight`, `activation`, `hybrid` |
| `ALPHA` | `0.4` | Weight for gradient magnitude G(vᵢ) |
| `BETA` | `0.3` | Weight for degree centrality C(vᵢ) |
| `GAMMA` | `0.3` | Weight for filter energy E(vᵢ) |
| `SELECTION_COVERAGE_WEIGHT` | `0.6` | Greedy: weight for new-node coverage |
| `SELECTION_SCORE_WEIGHT` | `0.4` | Greedy: weight for node importance |
| `MIN_KEEP_RATIO` | `0.2` | Floor: keep at least 20% of filters per layer |
| `KD_TEMPERATURE` | `4.0` | Softmax temperature for Knowledge Distillation |
| `KD_ALPHA` | `0.7` | KD loss weight vs cross-entropy |
| `SEED` | `42` | Random seed for full reproducibility |

---

## 📈 Expected Results (CIFAR-10)

| Metric | Target |
|---|---|
| Accuracy drop | < 2% |
| Compression ratio | ~40–70% |
| FLOPs reduction | ~30–60% |
| Connectivity retention | > 95% |

---

## 🔬 What Gets Pruned

Only **conv2 layers inside bottleneck blocks** are pruned (the 3×3 convolutions).
This avoids skip-connection dimension conflicts while achieving significant compression.

The MCDS selects a *minimum connected dominating set* of filters:
- **Domination** → every filter is functionally "covered" by a kept filter
- **Connectivity** → kept filters form a connected subgraph
- **Minimum** → smallest possible set (maximises compression)

---

## 📂 Outputs

```
checkpoints/
├── baseline_best.pth              ← Best baseline model weights
└── pruned_best.pth                ← Best fine-tuned pruned model weights

results/
├── comprehensive_results.json     ← Full metrics for dashboard
├── results.json                   ← Simple metrics summary
├── metrics.png                    ← Bar chart comparison
└── pipeline.log                   ← Execution log
```

---

## 🏗️ Features

- **3 Similarity Modes**: Weight-space, activation-space, or hybrid cosine similarity
- **3-Phase MCDS Solver**: Greedy domination → Steiner connectivity → redundancy pruning
- **CDS Guarantee**: min_keep_ratio re-verifies domination + connectivity after floor enforcement
- **Knowledge Distillation**: Teacher-student fine-tuning with temperature-scaled soft labels
- **3 Baseline Methods**: Magnitude, random, and uniform pruning for fair comparison
- **Sensitivity Analysis**: Automated threshold and scoring weight sweeps
- **Full Reproducibility**: Deterministic seeds for torch, numpy, CUDA, cuDNN
- **Comprehensive Logging**: Python logging with file + console output
- **Interactive Dashboard**: 6-tab Streamlit app with Plotly charts
- **Memory Optimised**: Intermediate model copies freed after use
