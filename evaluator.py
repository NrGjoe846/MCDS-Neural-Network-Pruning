"""
Evaluator
=========
Measures and reports the four key metrics from the paper:

  1. Accuracy           — top-1 on CIFAR-10 test set
  2. Compression Ratio  — fraction of parameters removed
  3. FLOPs Reduction    — fraction of FLOPs removed  (uses thop if available)
  4. Connectivity       — fraction of pruned layers whose MCDS subgraph is connected

Also produces a summary table and a bar-chart saved to results/.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Set, Optional
import networkx as nx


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
        os.makedirs(results_dir, exist_ok=True)

    # ── Main report ───────────────────────────────────────────────────────────

    def full_report(
        self,
        test_loader,
        baseline_acc:  float,
        layer_masks:   Optional[Dict[str, Set[int]]] = None,
        layer_graphs:  Optional[Dict[str, tuple]]    = None,
    ) -> Dict:
        """
        Run all metrics and return a results dictionary.
        Also saves results.json and prints a table.
        """
        print('\n' + '='*60)
        print('  MCDS PRUNING — EVALUATION REPORT')
        print('='*60)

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
        conn_ratio = _connectivity_retention(layer_masks, layer_graphs)

        # ── Print table ───────────────────────────────────────────────────────
        print(f'\n  Baseline accuracy       : {baseline_acc:.2f}%')
        print(f'  Pruned  accuracy        : {pruned_acc:.2f}%')
        print(f'  Accuracy drop           : {acc_drop:.2f}%')
        print(f'\n  Original parameters     : {orig_params:,}')
        print(f'  Pruned  parameters      : {pruned_params:,}')
        print(f'  Compression ratio       : {comp_ratio*100:.1f}%')
        if orig_flops:
            print(f'\n  Original FLOPs          : {orig_flops/1e9:.3f} G')
            print(f'  Pruned  FLOPs           : {pruned_flops/1e9:.3f} G')
            print(f'  FLOPs reduction         : {flops_red*100:.1f}%')
        if conn_ratio is not None:
            print(f'\n  Connectivity retention  : {conn_ratio*100:.1f}%')
        print('='*60 + '\n')

        results = {
            'baseline_accuracy':  baseline_acc,
            'pruned_accuracy':    pruned_acc,
            'accuracy_drop':      acc_drop,
            'original_params':    orig_params,
            'pruned_params':      pruned_params,
            'compression_ratio':  round(comp_ratio * 100, 2),
            'original_flops':     orig_flops,
            'pruned_flops':       pruned_flops,
            'flops_reduction':    round(flops_red * 100, 2) if flops_red else None,
            'connectivity_ratio': round(conn_ratio * 100, 2) if conn_ratio else None,
        }

        # Save JSON
        out_path = os.path.join(self.results_dir, 'results.json')
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'  Results saved → {out_path}')

        # Bar chart
        self._plot_metrics(results)

        return results

    # ── Plotting ──────────────────────────────────────────────────────────────

    def _plot_metrics(self, results: dict):
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')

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
            print(f'  Chart saved → {out}')
        except Exception as e:
            print(f'  [WARN] Could not save chart: {e}')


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
    layer_masks:  Optional[Dict[str, Set[int]]],
    layer_graphs: Optional[Dict[str, tuple]],
) -> Optional[float]:
    if layer_masks is None or layer_graphs is None:
        return None

    connected_count = 0
    total_count     = 0

    for name, keep_set in layer_masks.items():
        if name not in layer_graphs:
            continue
        G, _ = layer_graphs[name]
        total_count += 1
        sub = G.subgraph(keep_set)
        if len(sub.nodes()) <= 1 or nx.is_connected(sub):
            connected_count += 1

    return connected_count / total_count if total_count > 0 else None
