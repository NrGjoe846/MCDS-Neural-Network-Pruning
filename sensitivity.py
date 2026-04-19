"""
Sensitivity Analysis
====================
Automated sweeps over key hyperparameters to study their impact
on pruning quality.

1. ThresholdSweep  — varies θ (similarity threshold)
2. ScoringWeightSweep — varies α/β/γ (node scoring weights)

Results are saved for dashboard visualisation.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple

from utils import get_logger
from graph_builder import NetworkGraphBuilder, _get_module
from mcds_solver import solve_all_layers


def threshold_sweep(
    model,
    builder_kwargs: dict,
    thresholds: List[float] = None,
    alpha: float = 0.4,
    beta:  float = 0.3,
    gamma: float = 0.3,
    min_keep_ratio: float = 0.2,
    coverage_weight: float = 0.6,
    score_weight:    float = 0.4,
) -> dict:
    """
    Sweep over different similarity thresholds and record pruning statistics.

    Parameters
    ----------
    model : nn.Module
    builder_kwargs : dict
        kwargs for NetworkGraphBuilder (gradients, activations, etc.)
    thresholds : list of float
        θ values to sweep

    Returns
    -------
    dict: {threshold: {total_filters, kept_filters, prune_ratio, avg_graph_density, connectivity_ratio}}
    """
    log = get_logger()
    if thresholds is None:
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    results = {}

    for theta in thresholds:
        log.info(f'  Threshold sweep: θ = {theta}')

        builder = NetworkGraphBuilder(
            model=model,
            threshold=theta,
            **builder_kwargs
        )
        layer_graphs = builder.build_all_graphs(alpha=alpha, beta=beta, gamma=gamma)

        layer_results = solve_all_layers(
            layer_graphs,
            min_keep_ratio=min_keep_ratio,
            coverage_weight=coverage_weight,
            score_weight=score_weight,
        )

        # Aggregate statistics
        total_filters = 0
        kept_filters  = 0
        connected     = 0
        total_layers  = 0
        densities     = []

        for name, res in layer_results.items():
            total_filters += res['total']
            kept_filters  += res['kept']
            total_layers  += 1
            if res['is_cds']:
                connected += 1

            if name in layer_graphs:
                G, _ = layer_graphs[name]
                n = G.number_of_nodes()
                max_e = n * (n - 1) / 2
                densities.append(G.number_of_edges() / max_e if max_e > 0 else 0)

        prune_ratio = 1 - kept_filters / total_filters if total_filters > 0 else 0
        conn_ratio  = connected / total_layers if total_layers > 0 else 0
        avg_density = float(np.mean(densities)) if densities else 0

        results[str(theta)] = {
            'threshold':       theta,
            'total_filters':   total_filters,
            'kept_filters':    kept_filters,
            'prune_ratio':     round(prune_ratio * 100, 2),
            'avg_graph_density': round(avg_density, 4),
            'connectivity_ratio': round(conn_ratio * 100, 2),
        }

        log.info(f'    θ={theta}: kept={kept_filters}/{total_filters} '
                 f'({prune_ratio*100:.1f}% pruned)  '
                 f'density={avg_density:.3f}  conn={conn_ratio*100:.0f}%')

    return results


def scoring_weight_sweep(
    model,
    builder_kwargs: dict,
    threshold: float = 0.6,
    min_keep_ratio: float = 0.2,
    coverage_weight: float = 0.6,
    score_weight:    float = 0.4,
) -> dict:
    """
    Sweep over different α/β/γ scoring weight configurations.

    Tests a predefined set of weight combinations to understand
    the impact of each scoring component.

    Returns
    -------
    dict: {config_name: {alpha, beta, gamma, total_filters, kept_filters, prune_ratio}}
    """
    log = get_logger()

    configs = {
        'gradient_heavy':   (0.7, 0.15, 0.15),
        'centrality_heavy': (0.15, 0.7, 0.15),
        'energy_heavy':     (0.15, 0.15, 0.7),
        'balanced':         (0.33, 0.34, 0.33),
        'default':          (0.4, 0.3, 0.3),
        'no_gradient':      (0.0, 0.5, 0.5),
        'no_centrality':    (0.5, 0.0, 0.5),
        'no_energy':        (0.5, 0.5, 0.0),
    }

    results = {}

    for config_name, (a, b, g) in configs.items():
        log.info(f'  Scoring sweep: {config_name} (α={a}, β={b}, γ={g})')

        builder = NetworkGraphBuilder(
            model=model,
            threshold=threshold,
            **builder_kwargs
        )
        layer_graphs = builder.build_all_graphs(alpha=a, beta=b, gamma=g)

        layer_results = solve_all_layers(
            layer_graphs,
            min_keep_ratio=min_keep_ratio,
            coverage_weight=coverage_weight,
            score_weight=score_weight,
        )

        total_filters = sum(r['total'] for r in layer_results.values())
        kept_filters  = sum(r['kept']  for r in layer_results.values())
        prune_ratio   = 1 - kept_filters / total_filters if total_filters > 0 else 0

        results[config_name] = {
            'alpha':         a,
            'beta':          b,
            'gamma':         g,
            'total_filters': total_filters,
            'kept_filters':  kept_filters,
            'prune_ratio':   round(prune_ratio * 100, 2),
        }

        log.info(f'    {config_name}: kept={kept_filters}/{total_filters} '
                 f'({prune_ratio*100:.1f}% pruned)')

    return results
