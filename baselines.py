"""
Baselines
=========
Alternative pruning strategies for fair comparison against MCDS.

All baselines produce layer_masks in the same format as MCDS:
  {layer_name: set_of_filter_indices_to_keep}

This allows them to reuse the same MCDSPruner for tensor surgery.
"""

import copy
import random
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Set, List

from utils import get_logger


# ── Magnitude-based pruning ──────────────────────────────────────────────────

class MagnitudePruner:
    """
    Removes filters with the smallest L1-norm.
    Classic baseline: filters with small norms are considered least important.
    """

    def __init__(self, model: nn.Module, prune_ratio: float = 0.5):
        self.model       = model
        self.prune_ratio = prune_ratio
        self.log         = get_logger()

    def get_masks(self, prunable_layers: List[str]) -> Dict[str, Set[int]]:
        masks = {}
        for name in prunable_layers:
            conv = _get_module(self.model, name)
            if conv is None:
                continue

            n = conv.weight.data.shape[0]
            # L1-norm per filter
            norms = conv.weight.data.view(n, -1).abs().sum(dim=1).cpu().numpy()

            keep_count = max(1, int(n * (1 - self.prune_ratio)))
            keep_idx   = set(np.argsort(norms)[-keep_count:].tolist())
            masks[name] = keep_idx

            self.log.debug(f'  [Magnitude] [{name}]  {n} → {keep_count}')

        return masks


# ── Random pruning ────────────────────────────────────────────────────────────

class RandomPruner:
    """
    Removes random filters. Used as a lower-bound baseline.
    """

    def __init__(self, model: nn.Module, prune_ratio: float = 0.5, seed: int = 42):
        self.model       = model
        self.prune_ratio = prune_ratio
        self.seed        = seed
        self.log         = get_logger()

    def get_masks(self, prunable_layers: List[str]) -> Dict[str, Set[int]]:
        rng   = random.Random(self.seed)
        masks = {}

        for name in prunable_layers:
            conv = _get_module(self.model, name)
            if conv is None:
                continue

            n          = conv.weight.data.shape[0]
            keep_count = max(1, int(n * (1 - self.prune_ratio)))
            keep_idx   = set(rng.sample(range(n), keep_count))
            masks[name] = keep_idx

            self.log.debug(f'  [Random] [{name}]  {n} → {keep_count}')

        return masks


# ── Uniform pruning ──────────────────────────────────────────────────────────

class UniformPruner:
    """
    Removes the same fraction of filters from every layer, keeping the
    ones with the highest L2-norm.
    """

    def __init__(self, model: nn.Module, prune_ratio: float = 0.5):
        self.model       = model
        self.prune_ratio = prune_ratio
        self.log         = get_logger()

    def get_masks(self, prunable_layers: List[str]) -> Dict[str, Set[int]]:
        masks = {}
        for name in prunable_layers:
            conv = _get_module(self.model, name)
            if conv is None:
                continue

            n = conv.weight.data.shape[0]
            # L2-norm per filter
            norms = conv.weight.data.view(n, -1).norm(dim=1).cpu().numpy()

            keep_count = max(1, int(n * (1 - self.prune_ratio)))
            keep_idx   = set(np.argsort(norms)[-keep_count:].tolist())
            masks[name] = keep_idx

            self.log.debug(f'  [Uniform] [{name}]  {n} → {keep_count}')

        return masks


# ── Run all baselines ─────────────────────────────────────────────────────────

def run_all_baselines(
    model:           nn.Module,
    prunable_layers: List[str],
    mcds_prune_ratio: float,
    device:          torch.device,
    test_loader      = None,
) -> dict:
    """
    Run all baseline pruning methods at the same compression target as MCDS.

    Returns dict: {method_name: {accuracy, compression_ratio, params, ...}}
    """
    from pruner import MCDSPruner

    log     = get_logger()
    results = {}

    methods = {
        'magnitude': MagnitudePruner(model, prune_ratio=mcds_prune_ratio),
        'random':    RandomPruner(model, prune_ratio=mcds_prune_ratio),
        'uniform':   UniformPruner(model, prune_ratio=mcds_prune_ratio),
    }

    for method_name, pruner_obj in methods.items():
        log.info(f'  Running baseline: {method_name} (target ratio: {mcds_prune_ratio:.2f})')

        masks  = pruner_obj.get_masks(prunable_layers)
        pruner = MCDSPruner(model)
        pruned = pruner.prune(masks).to(device)

        orig_params   = MCDSPruner.parameter_count(model)
        pruned_params = MCDSPruner.parameter_count(pruned)
        comp_ratio    = 1.0 - pruned_params / orig_params

        acc = None
        if test_loader is not None:
            pruned.eval()
            correct = total = 0
            with torch.no_grad():
                for inputs, targets in test_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    _, pred = pruned(inputs).max(1)
                    correct += pred.eq(targets).sum().item()
                    total   += inputs.size(0)
            acc = 100.0 * correct / total
            log.info(f'    {method_name}: acc={acc:.2f}%  compression={comp_ratio*100:.1f}%')

        results[method_name] = {
            'accuracy':          acc,
            'compression_ratio': round(comp_ratio * 100, 2),
            'original_params':   orig_params,
            'pruned_params':     pruned_params,
        }

        del pruned
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return results


# ── Helper ────────────────────────────────────────────────────────────────────

def _get_module(model: nn.Module, dotted_name: str):
    parts  = dotted_name.split('.')
    m      = model
    for p in parts:
        if not hasattr(m, p):
            return None
        m = getattr(m, p)
    return m
