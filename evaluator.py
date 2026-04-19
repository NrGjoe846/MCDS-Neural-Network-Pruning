"""
Evaluator
=========
Measures and reports the key metrics:

  1. Accuracy           — top-1 on CIFAR-10 test set
  2. Compression Ratio  — fraction of parameters removed
  3. FLOPs Reduction    — fraction of FLOPs removed  (uses thop if available)
  4. Connectivity       — fraction of pruned layers whose MCDS subgraph is connected
  5. Per-layer details  — filter counts, graph density, per-layer connectivity

Saves comprehensive results to JSON for the dashboard.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Set, Optional
import networkx as nx

from utils import get_logger, format_number


class Evaluator:

    def __init__(
        self,
        original_model: nn.Module,
        pruned_model:   nn.Module,
        device:         torch.device,
        results_dir:    str = './results',
    ):
        self.original    = original_model
        self.pruned      = pruned_model
        self.device      = device
        self.results_dir = results_dir
        self.log         = get_logger()
        os.makedirs(results_dir, exist_ok=True)

    # ── Main report ───────────────────────────────────────────────────────────

    def full_report(
        self,
        test_loader,
        baseline_acc:        float,
        layer_results:       Optional[Dict[str, dict]]  = None,
        layer_graphs:        Optional[Dict[str, tuple]] = None,
        baseline_history:    Optional[dict] = None,
        finetune_history:    Optional[dict] = None,
        baseline_results:    Optional[dict] = None,
        sensitivity_results: Optional[dict] = None,
        config_dict:         Optional[dict] = None,
        timing:              Optional[dict] = None,
    ) -> Dict:
        """
        Run all metrics and return a comprehensive results dictionary.
        Saves comprehensive_results.json for dashboard consumption.
        """
        self.log.info('=' * 60)
        self.log.info('  MCDS PRUNING — EVALUATION REPORT')
        self.log.info('=' * 60)

        # ── Parameters ───────────────────────────────────────────────────────
        orig_params   = _count_params(self.original)
        pruned_params = _count_params(self.pruned)
        comp_ratio    = 1.0 - pruned_params / orig_params

        # ── Accuracy ─────────────────────────────────────────────────────────
        pruned_acc    = _top1_accuracy(self.pruned, test_loader, self.device)
        acc_drop      = baseline_acc - pruned_acc

        # ── FLOPs ────────────────────────────────────────────────────────────
        orig_flops, pruned_flops, flops_red = _compute_flops(
            self.original, self.pruned, self.device
        )

        # ── Connectivity retention ────────────────────────────────────────────
        conn_ratio, per_layer_conn = _connectivity_retention(layer_results, layer_graphs)

        # ── Per-layer details ─────────────────────────────────────────────────
        per_layer_details = _build_per_layer_details(
            layer_results, layer_graphs, per_layer_conn
        )

        # ── Print table ───────────────────────────────────────────────────────
        self.log.info(f'  Baseline accuracy       : {baseline_acc:.2f}%')
        self.log.info(f'  Pruned  accuracy        : {pruned_acc:.2f}%')
        self.log.info(f'  Accuracy drop           : {acc_drop:.2f}%')
        self.log.info(f'  Original parameters     : {format_number(orig_params)}')
        self.log.info(f'  Pruned  parameters      : {format_number(pruned_params)}')
        self.log.info(f'  Compression ratio       : {comp_ratio*100:.1f}%')
        if orig_flops:
            self.log.info(f'  Original FLOPs          : {orig_flops/1e9:.3f} G')
            self.log.info(f'  Pruned  FLOPs           : {pruned_flops/1e9:.3f} G')
            self.log.info(f'  FLOPs reduction         : {flops_red*100:.1f}%')
        if conn_ratio is not None:
            self.log.info(f'  Connectivity retention  : {conn_ratio*100:.1f}%')
        self.log.info('=' * 60)

        # ── Build comprehensive results ───────────────────────────────────────
        results = {
            'config': config_dict or {},
            'baseline': {
                'accuracy':   baseline_acc,
                'params':     orig_params,
                'flops':      orig_flops,
            },
            'pruned': {
                'accuracy':          pruned_acc,
                'params':            pruned_params,
                'flops':             pruned_flops,
                'accuracy_drop':     round(acc_drop, 4),
                'compression_ratio': round(comp_ratio * 100, 2),
                'flops_reduction':   round(flops_red * 100, 2) if flops_red else None,
                'connectivity':      round(conn_ratio * 100, 2) if conn_ratio is not None else None,
            },
            'per_layer': per_layer_details,
            'training_history': {
                'baseline':  baseline_history or {},
                'finetune':  finetune_history or {},
            },
            'baselines': baseline_results or {},
            'sensitivity': sensitivity_results or {},
            'timing': timing or {},
        }

        # Save comprehensive JSON
        out_path = os.path.join(self.results_dir, 'comprehensive_results.json')
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2, default=_json_serialise)
        self.log.info(f'  Results saved → {out_path}')

        # Also save the simple results.json for backward compatibility
        simple = {
            'baseline_accuracy':  baseline_acc,
            'pruned_accuracy':    pruned_acc,
            'accuracy_drop':      acc_drop,
            'original_params':    orig_params,
            'pruned_params':      pruned_params,
            'compression_ratio':  round(comp_ratio * 100, 2),
            'original_flops':     orig_flops,
            'pruned_flops':       pruned_flops,
            'flops_reduction':    round(flops_red * 100, 2) if flops_red else None,
            'connectivity_ratio': round(conn_ratio * 100, 2) if conn_ratio is not None else None,
        }
        simple_path = os.path.join(self.results_dir, 'results.json')
        with open(simple_path, 'w') as f:
            json.dump(simple, f, indent=2)

        # Bar chart
        self._plot_metrics(simple)

        return results

    # ── Plotting ──────────────────────────────────────────────────────────────

    def _plot_metrics(self, results: dict):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(14, 5))
            fig.suptitle('MCDS Pruning — Key Metrics', fontsize=14, fontweight='bold')

            # Accuracy comparison
            ax = axes[0]
            bars = ax.bar(['Baseline', 'Pruned'],
                          [results['baseline_accuracy'], results['pruned_accuracy']],
                          color=['#2196F3', '#FF5722'], edgecolor='black', linewidth=0.8)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.3,
                        f"{bar.get_height():.2f}%",
                        ha='center', va='bottom', fontsize=11)
            ax.set_ylim(0, 100)
            ax.set_ylabel('Top-1 Accuracy (%)')
            ax.set_title('Accuracy')
            ax.grid(axis='y', linestyle='--', alpha=0.5)

            # Parameter reduction
            ax = axes[1]
            kept  = 100 - results['compression_ratio']
            bars2 = ax.bar(['Original', 'Pruned'],
                           [100, kept],
                           color=['#2196F3', '#FF5722'], edgecolor='black', linewidth=0.8)
            for bar in bars2:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.5,
                        f"{bar.get_height():.1f}%",
                        ha='center', va='bottom', fontsize=11)
            ax.set_ylim(0, 115)
            ax.set_ylabel('Relative Parameters (%)')
            ax.set_title(f'Parameters\n(−{results["compression_ratio"]:.1f}%)')
            ax.grid(axis='y', linestyle='--', alpha=0.5)

            # FLOPs reduction
            ax = axes[2]
            if results['flops_reduction']:
                kept_flops = 100 - results['flops_reduction']
                bars3 = ax.bar(['Original', 'Pruned'],
                               [100, kept_flops],
                               color=['#2196F3', '#FF5722'], edgecolor='black', linewidth=0.8)
                for bar in bars3:
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.5,
                            f"{bar.get_height():.1f}%",
                            ha='center', va='bottom', fontsize=11)
                ax.set_ylim(0, 115)
                ax.set_ylabel('Relative FLOPs (%)')
                ax.set_title(f'FLOPs\n(−{results["flops_reduction"]:.1f}%)')
                ax.grid(axis='y', linestyle='--', alpha=0.5)
            else:
                ax.text(0.5, 0.5, 'thop not available\nfor FLOPs count',
                        transform=ax.transAxes, ha='center', va='center', fontsize=10)
                ax.set_title('FLOPs')

            plt.tight_layout()
            out = os.path.join(self.results_dir, 'metrics.png')
            plt.savefig(out, dpi=150, bbox_inches='tight')
            plt.close()
            self.log.info(f'  Chart saved → {out}')
        except Exception as e:
            self.log.warning(f'Could not save chart: {e}')


# ── Standalone helpers ────────────────────────────────────────────────────────

def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _top1_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, pred = model(inputs).max(1)
            correct += pred.eq(targets).sum().item()
            total   += inputs.size(0)
    return 100.0 * correct / total


def _compute_flops(original, pruned, device):
    try:
        from thop import profile
        inp  = torch.randn(1, 3, 32, 32).to(device)
        o_fl, _ = profile(original, inputs=(inp,), verbose=False)
        p_fl, _ = profile(pruned,   inputs=(inp,), verbose=False)
        return o_fl, p_fl, 1.0 - p_fl / o_fl
    except ImportError:
        return None, None, None
    except Exception:
        return None, None, None


def _connectivity_retention(
    layer_results: Optional[Dict[str, dict]],
    layer_graphs:  Optional[Dict[str, tuple]],
) -> tuple:
    """Returns (overall_ratio, per_layer_dict)."""
    if layer_results is None or layer_graphs is None:
        return None, {}

    connected_count = 0
    total_count     = 0
    per_layer       = {}

    for name, result in layer_results.items():
        keep_set = result.get('keep_set', set())
        if name not in layer_graphs:
            continue
        G, _ = layer_graphs[name]
        total_count += 1
        sub = G.subgraph(keep_set)
        is_conn = len(sub.nodes()) <= 1 or nx.is_connected(sub)
        if is_conn:
            connected_count += 1
        per_layer[name] = is_conn

    ratio = connected_count / total_count if total_count > 0 else None
    return ratio, per_layer


def _build_per_layer_details(
    layer_results: Optional[Dict[str, dict]],
    layer_graphs:  Optional[Dict[str, tuple]],
    per_layer_conn: dict,
) -> dict:
    """Build per-layer statistics for dashboard."""
    if layer_results is None:
        return {}

    details = {}
    for name, result in layer_results.items():
        info = {
            'original_filters': result.get('total', 0),
            'kept_filters':     result.get('kept', 0),
            'pruned_filters':   result.get('pruned', 0),
            'prune_ratio':      round(result.get('prune_ratio', 0) * 100, 2),
            'is_cds':           result.get('is_cds', False),
            'connected':        per_layer_conn.get(name, False),
        }

        # Graph statistics
        if layer_graphs and name in layer_graphs:
            G, scores = layer_graphs[name]
            n = G.number_of_nodes()
            max_edges = n * (n - 1) / 2
            info['graph_nodes']   = n
            info['graph_edges']   = G.number_of_edges()
            info['graph_density'] = round(G.number_of_edges() / max_edges, 4) if max_edges > 0 else 0

        details[name] = info

    return details


def _json_serialise(obj):
    """Custom JSON serialiser for numpy and set types."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(list(obj))
    raise TypeError(f'Object of type {type(obj)} is not JSON serializable')
