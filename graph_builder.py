"""
NetworkGraphBuilder
===================
Converts a neural network's convolutional layers into similarity graphs
suitable for MCDS-based pruning.

Node  = one convolutional filter (output channel)
Edge  = similarity between two filters exceeds threshold θ

Similarity modes:
  - 'weight'     : cosine similarity on raw filter weights
  - 'activation' : cosine similarity on output feature maps
  - 'hybrid'     : weighted average of weight + activation similarity

Node score  S(vᵢ) = α·G(vᵢ) + β·C(vᵢ) + γ·E(vᵢ)
  G(vᵢ) — gradient magnitude   (importance signal from backward pass)
  C(vᵢ) — degree centrality    (structural importance in similarity graph)
  E(vᵢ) — energy / L2-norm     (filter magnitude)
"""

import torch
import torch.nn as nn
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional

from utils import get_logger


# ── Gradient collection ───────────────────────────────────────────────────────

def collect_gradients(
    model: nn.Module,
    loader,
    device: torch.device,
    num_batches: int = 10,
) -> Dict[str, torch.Tensor]:
    """
    Run a few forward–backward passes and return the average absolute gradient
    magnitude for each conv layer's filters.

    Returns
    -------
    Dict[layer_name, Tensor[out_channels]]
    """
    log = get_logger()
    model.train()
    model.zero_grad()
    criterion = nn.CrossEntropyLoss()

    for batch_idx, (inputs, targets) in enumerate(loader):
        if batch_idx >= num_batches:
            break
        inputs, targets = inputs.to(device), targets.to(device)
        loss = criterion(model(inputs), targets)
        loss.backward()

    gradients: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and module.weight.grad is not None:
            # Average absolute gradient across in_channels, kH, kW → shape [out_ch]
            gradients[name] = module.weight.grad.data.abs().mean(dim=(1, 2, 3)).clone()

    model.zero_grad()
    log.info(f'Collected gradients for {len(gradients)} conv layers '
             f'({num_batches} batches)')
    return gradients


# ── Activation collection ─────────────────────────────────────────────────────

def collect_activations(
    model: nn.Module,
    loader,
    device: torch.device,
    target_layers: List[str],
    num_batches: int = 5,
) -> Dict[str, torch.Tensor]:
    """
    Collect intermediate activations (feature maps) for target layers.

    Returns
    -------
    Dict[layer_name, Tensor[out_channels, spatial_flat]]
        Averaged activation per filter across all samples.
    """
    log = get_logger()
    model.eval()
    activations: Dict[str, List[torch.Tensor]] = {n: [] for n in target_layers}

    # Register hooks
    hooks = []
    def make_hook(name):
        def hook_fn(module, inp, out):
            # out shape: [batch, channels, H, W]
            # Average over batch and flatten spatial dims
            act = out.detach().mean(dim=0)          # [channels, H, W]
            n_ch = act.shape[0]
            act = act.view(n_ch, -1)                # [channels, spatial]
            activations[name].append(act.cpu())
        return hook_fn

    for name, module in model.named_modules():
        if name in target_layers:
            hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        for batch_idx, (inputs, _) in enumerate(loader):
            if batch_idx >= num_batches:
                break
            inputs = inputs.to(device)
            model(inputs)

    for h in hooks:
        h.remove()

    # Average across batches
    result = {}
    for name, act_list in activations.items():
        if act_list:
            result[name] = torch.stack(act_list).mean(dim=0)  # [channels, spatial]

    log.info(f'Collected activations for {len(result)} layers '
             f'({num_batches} batches)')
    return result


# ── Main graph builder ────────────────────────────────────────────────────────

class NetworkGraphBuilder:

    def __init__(
        self,
        model: nn.Module,
        threshold: float = 0.6,
        gradients: Optional[Dict[str, torch.Tensor]] = None,
        activations: Optional[Dict[str, torch.Tensor]] = None,
        similarity_mode: str = 'weight',
        hybrid_weight_ratio: float = 0.5,
    ):
        self.model               = model
        self.threshold           = threshold
        self.gradients           = gradients or {}
        self.activations         = activations or {}
        self.similarity_mode     = similarity_mode
        self.hybrid_weight_ratio = hybrid_weight_ratio
        self.log                 = get_logger()

    # ── Public API ────────────────────────────────────────────────────────────

    def get_prunable_layer_names(self) -> List[str]:
        """
        Return names of conv2 layers inside ResNet bottleneck blocks.
        Uses structural traversal: walks Sequential → Bottleneck → conv2.
        """
        from model import Bottleneck

        prunable = []
        for stage_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            stage = getattr(self.model, stage_name, None)
            if stage is None:
                continue
            for block_idx, block in enumerate(stage):
                if isinstance(block, Bottleneck):
                    name = f'{stage_name}.{block_idx}.conv2'
                    prunable.append(name)

        # Fallback: string-based discovery if structural traversal fails
        if not prunable:
            self.log.warning('Structural traversal found no layers; '
                             'falling back to string-based discovery')
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d):
                    if 'layer' in name and 'conv2' in name:
                        prunable.append(name)

        return prunable

    def build_layer_graph(
        self, layer_name: str, conv: nn.Conv2d
    ) -> Tuple[nx.Graph, np.ndarray]:
        """
        Build a similarity graph for one conv layer.

        Returns
        -------
        G        : NetworkX graph  (nodes = filter indices)
        sim_mat  : np.ndarray [n_filters × n_filters] similarity matrix
        """
        n = conv.weight.data.shape[0]

        # ── Compute similarity matrix based on mode ───────────────────────────
        if self.similarity_mode == 'activation' and layer_name in self.activations:
            sim_mat = self._activation_similarity(layer_name, n)
        elif self.similarity_mode == 'hybrid' and layer_name in self.activations:
            weight_sim = self._weight_similarity(conv)
            act_sim    = self._activation_similarity(layer_name, n)
            r = self.hybrid_weight_ratio
            sim_mat = r * weight_sim + (1 - r) * act_sim
        else:
            sim_mat = self._weight_similarity(conv)

        # ── Build graph ───────────────────────────────────────────────────────
        G = nx.Graph()
        G.add_nodes_from(range(n))
        edge_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                if sim_mat[i, j] > self.threshold:
                    G.add_edge(i, j, weight=float(sim_mat[i, j]))
                    edge_count += 1

        return G, sim_mat

    def _weight_similarity(self, conv: nn.Conv2d) -> np.ndarray:
        """Cosine similarity on raw filter weights."""
        weights = conv.weight.data
        n       = weights.shape[0]
        flat    = weights.view(n, -1).float()
        norms   = flat.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed  = flat / norms
        return torch.mm(normed, normed.t()).cpu().numpy()

    def _activation_similarity(self, layer_name: str, n: int) -> np.ndarray:
        """Cosine similarity on activation feature maps."""
        act = self.activations[layer_name]  # [channels, spatial]
        if act.shape[0] != n:
            self.log.warning(f'Activation shape mismatch for {layer_name}: '
                             f'expected {n}, got {act.shape[0]}. Falling back.')
            return np.eye(n)
        norms  = act.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed = act / norms
        return torch.mm(normed, normed.t()).numpy()

    def compute_node_scores(
        self,
        layer_name: str,
        conv: nn.Conv2d,
        G: nx.Graph,
        alpha: float = 0.4,
        beta:  float = 0.3,
        gamma: float = 0.3,
    ) -> np.ndarray:
        """
        Compute S(vᵢ) = α·G(vᵢ) + β·C(vᵢ) + γ·E(vᵢ) for every filter.

        Returns
        -------
        scores : np.ndarray [n_filters]  — normalised to [0, 1]
        """
        n       = conv.weight.data.shape[0]
        weights = conv.weight.data.view(n, -1).float()

        # ── Energy: L2-norm of each filter ────────────────────────────────────
        energy = weights.norm(dim=1).cpu().numpy()
        energy = _minmax(energy)

        # ── Degree centrality in similarity graph ─────────────────────────────
        deg_cent   = nx.degree_centrality(G)
        centrality = np.array([deg_cent.get(i, 0.0) for i in range(n)])
        centrality = _minmax(centrality)

        # ── Gradient magnitude (fallback: energy if unavailable) ──────────────
        if layer_name in self.gradients:
            grad_mag = self.gradients[layer_name].cpu().numpy()
            if len(grad_mag) == n:
                grad_mag = _minmax(grad_mag)
            else:
                grad_mag = energy
        else:
            grad_mag = energy

        scores = alpha * grad_mag + beta * centrality + gamma * energy
        return scores

    def build_all_graphs(
        self, alpha=0.4, beta=0.3, gamma=0.3
    ) -> Dict[str, Tuple[nx.Graph, np.ndarray]]:
        """
        Build graph + scores for every prunable layer.

        Returns
        -------
        {layer_name: (G, scores)}
        """
        results = {}
        layer_names = self.get_prunable_layer_names()

        for name in layer_names:
            conv   = _get_module(self.model, name)
            G, _   = self.build_layer_graph(name, conv)
            scores = self.compute_node_scores(name, conv, G, alpha, beta, gamma)
            results[name] = (G, scores)
            self.log.info(f'  [{name}]  filters={conv.weight.shape[0]}  '
                          f'nodes={G.number_of_nodes()}  edges={G.number_of_edges()}')

        return results


# ── Helpers ───────────────────────────────────────────────────────────────────

def _minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return np.ones_like(arr)
    return (arr - lo) / (hi - lo)


def _get_module(model: nn.Module, dotted_name: str) -> Optional[nn.Module]:
    parts  = dotted_name.split('.')
    module = model
    for p in parts:
        if not hasattr(module, p):
            return None
        module = getattr(module, p)
    return module
