"""
Generate Demo Data
==================
Creates a realistic demo comprehensive_results.json so the dashboard
can be demonstrated immediately without running the full GPU pipeline.

Usage:  python generate_demo_data.py
"""

import os
import json
import numpy as np


def generate():
    np.random.seed(42)

    # ── Config ────────────────────────────────────────────────────────────────
    config = {
        'SEED': 42,
        'NUM_CLASSES': 10,
        'BATCH_SIZE': 128,
        'EPOCHS': 100,
        'LR': 0.1,
        'SIMILARITY_THRESHOLD': 0.6,
        'SIMILARITY_MODE': 'weight',
        'ALPHA': 0.4,
        'BETA': 0.3,
        'GAMMA': 0.3,
        'SELECTION_COVERAGE_WEIGHT': 0.6,
        'SELECTION_SCORE_WEIGHT': 0.4,
        'MIN_KEEP_RATIO': 0.2,
        'FINETUNE_EPOCHS': 40,
        'KD_TEMPERATURE': 4.0,
        'KD_ALPHA': 0.7,
    }

    # ── Baseline and pruned metrics ───────────────────────────────────────────
    baseline = {
        'accuracy': 93.45,
        'params':   23508032,
        'flops':    1304698880,
    }

    pruned = {
        'accuracy':          92.18,
        'params':            12203456,
        'flops':             782819328,
        'accuracy_drop':     1.27,
        'compression_ratio': 48.1,
        'flops_reduction':   40.0,
        'connectivity':      100.0,
    }

    # ── Per-layer details ─────────────────────────────────────────────────────
    layer_configs = [
        ('layer1.0.conv2', 64),
        ('layer1.1.conv2', 64),
        ('layer1.2.conv2', 64),
        ('layer2.0.conv2', 128),
        ('layer2.1.conv2', 128),
        ('layer2.2.conv2', 128),
        ('layer2.3.conv2', 128),
        ('layer3.0.conv2', 256),
        ('layer3.1.conv2', 256),
        ('layer3.2.conv2', 256),
        ('layer3.3.conv2', 256),
        ('layer3.4.conv2', 256),
        ('layer3.5.conv2', 256),
        ('layer4.0.conv2', 512),
        ('layer4.1.conv2', 512),
        ('layer4.2.conv2', 512),
    ]

    per_layer = {}
    for name, n_filters in layer_configs:
        prune_ratio = np.random.uniform(0.3, 0.65)
        kept = max(int(n_filters * (1 - prune_ratio)), int(n_filters * 0.2))
        density = np.random.uniform(0.15, 0.55)

        per_layer[name] = {
            'original_filters': n_filters,
            'kept_filters':     kept,
            'pruned_filters':   n_filters - kept,
            'prune_ratio':      round((1 - kept / n_filters) * 100, 2),
            'is_cds':           True,
            'connected':        True,
            'graph_nodes':      n_filters,
            'graph_edges':      int(density * n_filters * (n_filters - 1) / 2),
            'graph_density':    round(density, 4),
        }

    # ── Training history ──────────────────────────────────────────────────────
    epochs = 100
    x = np.linspace(0, 1, epochs)

    baseline_history = {
        'train_loss': (2.5 * np.exp(-4*x) + 0.05 + np.random.normal(0, 0.02, epochs)).tolist(),
        'train_acc':  (10 + 83 * (1 - np.exp(-4*x)) + np.random.normal(0, 0.5, epochs)).tolist(),
        'val_loss':   (2.8 * np.exp(-3.5*x) + 0.15 + np.random.normal(0, 0.03, epochs)).tolist(),
        'val_acc':    (10 + 80 * (1 - np.exp(-3.5*x)) + np.random.normal(0, 0.8, epochs)).tolist(),
    }

    ft_epochs = 40
    ft_x = np.linspace(0, 1, ft_epochs)

    finetune_history = {
        'train_loss': (0.8 * np.exp(-3*ft_x) + 0.1 + np.random.normal(0, 0.01, ft_epochs)).tolist(),
        'train_acc':  (75 + 17 * (1 - np.exp(-3*ft_x)) + np.random.normal(0, 0.3, ft_epochs)).tolist(),
        'val_loss':   (0.9 * np.exp(-2.8*ft_x) + 0.2 + np.random.normal(0, 0.02, ft_epochs)).tolist(),
        'val_acc':    (72 + 20 * (1 - np.exp(-2.8*ft_x)) + np.random.normal(0, 0.5, ft_epochs)).tolist(),
    }

    # ── Baselines ─────────────────────────────────────────────────────────────
    baselines = {
        'magnitude': {
            'accuracy':          85.34,
            'compression_ratio': 47.8,
            'original_params':   23508032,
            'pruned_params':     12280192,
        },
        'random': {
            'accuracy':          61.23,
            'compression_ratio': 48.2,
            'original_params':   23508032,
            'pruned_params':     12180096,
        },
        'uniform': {
            'accuracy':          82.67,
            'compression_ratio': 47.5,
            'original_params':   23508032,
            'pruned_params':     12341760,
        },
    }

    # ── Sensitivity ───────────────────────────────────────────────────────────
    sensitivity = {
        'threshold_sweep': {},
        'scoring_sweep': {},
    }

    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    prune_ratios_sweep = [72.1, 65.3, 56.8, 48.1, 35.4, 22.7, 11.2]
    densities_sweep    = [0.62, 0.48, 0.35, 0.24, 0.15, 0.08, 0.03]
    conn_sweep         = [87.5, 93.8, 100.0, 100.0, 100.0, 100.0, 100.0]

    for i, theta in enumerate(thresholds):
        total = sum(n for _, n in layer_configs)
        kept  = int(total * (1 - prune_ratios_sweep[i] / 100))
        sensitivity['threshold_sweep'][str(theta)] = {
            'threshold':          theta,
            'total_filters':      total,
            'kept_filters':       kept,
            'prune_ratio':        prune_ratios_sweep[i],
            'avg_graph_density':  densities_sweep[i],
            'connectivity_ratio': conn_sweep[i],
        }

    scoring_configs = {
        'gradient_heavy':   {'alpha': 0.7, 'beta': 0.15, 'gamma': 0.15, 'prune_ratio': 52.3},
        'centrality_heavy': {'alpha': 0.15, 'beta': 0.7, 'gamma': 0.15, 'prune_ratio': 41.8},
        'energy_heavy':     {'alpha': 0.15, 'beta': 0.15, 'gamma': 0.7, 'prune_ratio': 45.1},
        'balanced':         {'alpha': 0.33, 'beta': 0.34, 'gamma': 0.33, 'prune_ratio': 47.2},
        'default':          {'alpha': 0.4, 'beta': 0.3, 'gamma': 0.3, 'prune_ratio': 48.1},
        'no_gradient':      {'alpha': 0.0, 'beta': 0.5, 'gamma': 0.5, 'prune_ratio': 39.5},
        'no_centrality':    {'alpha': 0.5, 'beta': 0.0, 'gamma': 0.5, 'prune_ratio': 50.7},
        'no_energy':        {'alpha': 0.5, 'beta': 0.5, 'gamma': 0.0, 'prune_ratio': 49.3},
    }

    total = sum(n for _, n in layer_configs)
    for cfg_name, cfg_vals in scoring_configs.items():
        kept = int(total * (1 - cfg_vals['prune_ratio'] / 100))
        sensitivity['scoring_sweep'][cfg_name] = {
            'alpha':         cfg_vals['alpha'],
            'beta':          cfg_vals['beta'],
            'gamma':         cfg_vals['gamma'],
            'total_filters': total,
            'kept_filters':  kept,
            'prune_ratio':   cfg_vals['prune_ratio'],
        }

    # ── Timing ────────────────────────────────────────────────────────────────
    timing = {
        'baseline_training':    3842.5,
        'gradient_collection':  12.3,
        'graph_construction':   8.7,
        'mcds_solving':         2.1,
        'structural_pruning':   0.4,
        'kd_finetuning':        1523.8,
        'baseline_comparisons': 45.2,
    }

    # ── Assemble ──────────────────────────────────────────────────────────────
    results = {
        'config':           config,
        'baseline':         baseline,
        'pruned':           pruned,
        'per_layer':        per_layer,
        'training_history': {
            'baseline': baseline_history,
            'finetune': finetune_history,
        },
        'baselines':   baselines,
        'sensitivity': sensitivity,
        'timing':      timing,
    }

    os.makedirs('./results', exist_ok=True)
    out_path = './results/comprehensive_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f'[OK] Demo data generated -> {out_path}')
    print(f'     Now run: streamlit run dashboard.py')


if __name__ == '__main__':
    generate()
