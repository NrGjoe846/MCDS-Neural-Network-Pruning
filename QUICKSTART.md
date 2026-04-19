# ⚡ Quick Start Guide — MCDS Neural Network Pruning

> Get up and running in under 5 minutes.

---

## 📋 Prerequisites

| Requirement     | Minimum Version |
|-----------------|-----------------|
| **Python**      | 3.9+            |
| **pip**         | 23+             |
| **GPU** (optional) | CUDA 11.7+ (for full pipeline) |

> **Note:** The dashboard and demo mode work perfectly on CPU — no GPU needed.

---

## 1️⃣  Environment Setup

### Windows (PowerShell)

```powershell
# Navigate to the project directory
cd C:\Users\Admin\Downloads\MCDS

# Create a virtual environment
python -m venv venv

# Activate it
.\venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

### Linux / macOS

```bash
cd MCDS
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

✅ You should see all packages install successfully (torch, streamlit, plotly, etc.)

---

## 2️⃣  Choose Your Mode

### 🅰 Demo Mode — Instant Dashboard (No GPU Required)

This generates realistic sample data and launches the interactive dashboard immediately.

```powershell
# Generate demo results
python generate_demo_data.py

# Launch the dashboard
streamlit run dashboard.py
```

The dashboard opens at **http://localhost:8501** with 6 interactive tabs.

---

### 🅱 Full Pipeline — Train → Prune → Evaluate (GPU Recommended)

Run the complete 9-step pruning pipeline:

```powershell
python main.py
```

This executes:
1. **Train** baseline ResNet-50 on CIFAR-10 (~100 epochs)
2. **Collect** filter gradients
3. **Build** per-layer similarity graphs
4. **Solve** MCDS → identify filters to keep
5. **Prune** structural channel removal
6. **Fine-tune** with Knowledge Distillation (~40 epochs)
7. **Compare** against baseline methods (magnitude/random/uniform)
8. **Evaluate** and export results
9. **Save** `results/comprehensive_results.json`

⏱ **Expected time:** ~1.5 hrs on GPU, ~6+ hrs on CPU

---

## 3️⃣  Launch the Dashboard

After either mode, launch the interactive dashboard:

```powershell
streamlit run dashboard.py
```

Then open **http://localhost:8501** in your browser.

### Dashboard Tabs

| Tab | What You'll See |
|-----|----------------|
| 📊 **Overview** | Accuracy gauge, compression ratio, FLOPs reduction, key metrics |
| 🔍 **Layer Analysis** | Per-layer filter counts, pruning ratios, graph density |
| 🕸️ **Graph Viz** | Interactive similarity graph with MCDS overlay |
| 📈 **Training Curves** | Loss/accuracy curves for baseline + fine-tuning |
| ⚖️ **Method Comparison** | MCDS vs magnitude vs random vs uniform (radar chart) |
| 🎛️ **Sensitivity** | Threshold sweep and scoring weight analysis |

---

## 4️⃣  Common Pipeline Flags

```powershell
# Skip training (if you already have a saved baseline checkpoint)
python main.py --skip-train

# Custom similarity threshold (default: 0.6)
python main.py --threshold 0.7

# Override training epochs
python main.py --epochs 50

# Skip baseline comparisons (faster)
python main.py --no-baselines

# Include sensitivity analysis
python main.py --sensitivity

# Auto-launch dashboard after pipeline finishes
python main.py --dashboard

# Combine flags
python main.py --skip-train --sensitivity --dashboard
```

---

## 5️⃣  Key Configuration

All hyperparameters are in **`config.py`**. Key ones to tune:

```python
SIMILARITY_THRESHOLD = 0.6   # ↑ higher = less pruning, ↓ lower = more aggressive
SIMILARITY_MODE      = 'weight'  # 'weight', 'activation', or 'hybrid'

ALPHA = 0.4   # gradient magnitude weight
BETA  = 0.3   # degree centrality weight
GAMMA = 0.3   # filter energy weight

MIN_KEEP_RATIO = 0.2   # always keep at least 20% of filters per layer
KD_TEMPERATURE = 4.0   # Knowledge Distillation temperature
KD_ALPHA       = 0.7   # KD loss weight (vs cross-entropy)
```

---

## 6️⃣  Output Files

After the pipeline completes:

```
results/
├── comprehensive_results.json   ← Full metrics (used by dashboard)
├── results.json                 ← Simple summary
├── metrics.png                  ← Bar chart comparison
└── pipeline.log                 ← Execution log

checkpoints/
├── baseline_best.pth            ← Best baseline model weights
└── pruned_best.pth              ← Best pruned model weights
```

---

##  Troubleshooting

### `streamlit` not recognized

You need to activate the virtual environment first:

```powershell
# Windows
.\venv\Scripts\activate
streamlit run dashboard.py

# OR run directly without activating:
.\venv\Scripts\streamlit run dashboard.py
```

### `CUDA out of memory`

Reduce batch size in `config.py`:
```python
BATCH_SIZE = 64   # default is 128
```

### Dashboard shows "No data found"

Ensure `results/comprehensive_results.json` exists. Generate it with:
```powershell
python generate_demo_data.py   # demo data
# OR
python main.py                 # full pipeline
```

### `ModuleNotFoundError`

Make sure the venv is activated and all dependencies are installed:
```powershell
.\venv\Scripts\activate
pip install -r requirements.txt
```

---

##  TL;DR — Fastest Path

```powershell
cd C:\Users\Admin\Downloads\MCDS
.\venv\Scripts\activate
python generate_demo_data.py
streamlit run dashboard.py
```

Then open **http://localhost:8501** 
