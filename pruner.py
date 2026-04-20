"""
MCDSPruner
==========
Applies channel-level structural pruning to a ResNet-50 model based on
filter indices selected by the MCDS algorithm.

For each conv2 in a bottleneck block we:
  1. Prune output channels of conv2       → keep only MCDS indices
  2. Prune matching weights of bn2
  3. Prune input channels of conv3        → must match new conv2 output dim

Skip connections (downsample paths) are NOT touched, so residual arithmetic
remains consistent.
"""

import copy
import torch
import torch.nn as nn
from typing import Dict, Set, Optional, List

from utils import get_logger


class MCDSPruner:

    def __init__(self, model: nn.Module):
        self.model = model
        self.log   = get_logger()

    # ── Public API ────────────────────────────────────────────────────────────

    def prune(self, layer_masks: Dict[str, Set[int]]) -> nn.Module:
        """
        Return a new (pruned) model. The original model is not modified.

        Parameters
        ----------
        layer_masks : {layer_name: set_of_filter_indices_to_keep}
                      layer_name should refer to a conv2 in a bottleneck block.

        Returns
        -------
        pruned_model : nn.Module — structurally smaller copy
        """
        pruned = copy.deepcopy(self.model)
        prune_details = []

        for name, keep_indices in layer_masks.items():
            keep_idx = sorted(keep_indices)
            if not keep_idx:
                self.log.warning(f'Empty keep-set for {name}; forcing channel 0 to keep model valid.')
                keep_idx = [0]

            # 1. Get the conv2 module
            conv2 = _get_module(pruned, name)
            if conv2 is None:
                self.log.warning(f'Module {name} not found – skipping.')
                continue

            n_orig = conv2.out_channels

            # 2. Prune conv2 output channels
            new_conv2 = _prune_conv_out(conv2, keep_idx)
            _set_module(pruned, name, new_conv2)

            # 3. Prune matching BN (bn2)
            bn2_name = name.replace('conv2', 'bn2')
            bn2      = _get_module(pruned, bn2_name)
            if bn2 is not None:
                _set_module(pruned, bn2_name, _prune_bn(bn2, keep_idx))

            # 4. Prune conv3 input channels
            conv3_name = name.replace('conv2', 'conv3')
            conv3      = _get_module(pruned, conv3_name)
            if conv3 is not None:
                _set_module(pruned, conv3_name, _prune_conv_in(conv3, keep_idx))

            prune_details.append({
                'layer':    name,
                'original': n_orig,
                'kept':     len(keep_idx),
                'ratio':    1.0 - len(keep_idx) / n_orig,
            })
            self.log.info(f'  [{name}]  {n_orig} → {len(keep_idx)} output channels '
                          f'({(1 - len(keep_idx)/n_orig)*100:.1f}% pruned)')

        # Summary
        total_orig = sum(d['original'] for d in prune_details)
        total_kept = sum(d['kept']     for d in prune_details)
        self.log.info(f'  Total: {total_orig} → {total_kept} channels across '
                      f'{len(prune_details)} layers')

        return pruned

    # ── Statistics ────────────────────────────────────────────────────────────

    @staticmethod
    def parameter_count(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters())

    @staticmethod
    def compression_ratio(original: nn.Module, pruned: nn.Module) -> float:
        orig_p   = MCDSPruner.parameter_count(original)
        pruned_p = MCDSPruner.parameter_count(pruned)
        return 1.0 - pruned_p / orig_p


# ── Low-level tensor surgery ──────────────────────────────────────────────────

def _prune_conv_out(conv: nn.Conv2d, keep_idx: List[int]) -> nn.Conv2d:
    """New conv keeping only output channels in keep_idx."""
    idx     = torch.tensor(keep_idx, dtype=torch.long)
    new_out = len(keep_idx)

    new_conv = nn.Conv2d(
        in_channels  = conv.in_channels,
        out_channels = new_out,
        kernel_size  = conv.kernel_size,
        stride       = conv.stride,
        padding      = conv.padding,
        dilation     = conv.dilation,
        groups       = conv.groups,
        bias         = conv.bias is not None,
    )
    new_conv.weight.data = conv.weight.data[idx].clone()
    if conv.bias is not None:
        new_conv.bias.data = conv.bias.data[idx].clone()
    return new_conv


def _prune_conv_in(conv: nn.Conv2d, keep_idx: List[int]) -> nn.Conv2d:
    """New conv keeping only input channels in keep_idx."""
    idx    = torch.tensor(keep_idx, dtype=torch.long)
    new_in = len(keep_idx)

    new_conv = nn.Conv2d(
        in_channels  = new_in,
        out_channels = conv.out_channels,
        kernel_size  = conv.kernel_size,
        stride       = conv.stride,
        padding      = conv.padding,
        dilation     = conv.dilation,
        groups       = conv.groups,
        bias         = conv.bias is not None,
    )
    new_conv.weight.data = conv.weight.data[:, idx, ...].clone()
    if conv.bias is not None:
        new_conv.bias.data = conv.bias.data.clone()
    return new_conv


def _prune_bn(bn: nn.BatchNorm2d, keep_idx: List[int]) -> nn.BatchNorm2d:
    """New BN keeping only channels in keep_idx."""
    idx    = torch.tensor(keep_idx, dtype=torch.long)
    new_bn = nn.BatchNorm2d(
        len(keep_idx), eps=bn.eps, momentum=bn.momentum, affine=bn.affine,
        track_running_stats=bn.track_running_stats,
    )
    if bn.affine:
        new_bn.weight.data = bn.weight.data[idx].clone()
        new_bn.bias.data   = bn.bias.data[idx].clone()
    if bn.track_running_stats:
        new_bn.running_mean.data = bn.running_mean.data[idx].clone()
        new_bn.running_var.data  = bn.running_var.data[idx].clone()
        new_bn.num_batches_tracked = bn.num_batches_tracked
    return new_bn


# ── Module access helpers ─────────────────────────────────────────────────────

def _get_module(model: nn.Module, dotted_name: str) -> Optional[nn.Module]:
    parts  = dotted_name.split('.')
    m      = model
    for p in parts:
        if not hasattr(m, p):
            return None
        m = getattr(m, p)
    return m


def _set_module(model: nn.Module, dotted_name: str, new_module: nn.Module):
    parts  = dotted_name.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)
