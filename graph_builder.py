"""
NetworkGraphBuilder
===================
Converts a neural network's convolutional layers into similarity graphs
suitable for MCDS-based pruning.

Node  = one convolutional filter (output channel)
Edge  = cosine similarity between two filters exceeds threshold θ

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
    Dict[layer_name, Tensor[out_channels, ...]]
    """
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
    return gradients


# ── Main graph builder ────────────────────────────────────────────────────────

class NetworkGraphBuilder:

    def __init__(
        self,
        model: nn.Module,
        threshold: float = 0.6,
        gradients: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.model      = model
        self.threshold  = threshold
        self.gradients  = gradients or {}

    # ── Public API ────────────────────────────────────────────────────────────

    def get_prunable_layer_names(self) -> List[str]:
        """
        Return names of conv2 layers inside ResNet bottleneck blocks.
        We only prune these intermediate 3×3 convolutions to avoid
        skip-connection dimension conflicts.
        """
        prunable = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                if 'layer' in name and 'conv2' in name:
                    prunable.append(name)
        return prunable

    def build_layer_graph(
        self, layer_name: str, conv: nn.Conv2d
    ) -> Tuple[nx.Graph, np.ndarray]:
        """
        Build a cosine-similarity graph for one conv layer.

        Returns
        -------
        G        : NetworkX graph  (nodes = filter indices)
        sim_mat  : np.ndarray [n_filters × n_filters] similarity matrix
        """
        weights  = conv.weight.data                     # [out_ch, in_ch, kH, kW]
        n        = weights.shape[0]
        flat     = weights.view(n, -1).float()          # [n, D]

        norms    = flat.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed   = flat / norms
        sim_mat  = torch.mm(normed, normed.t()).cpu().numpy()

        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                if sim_mat[i, j] > self.threshold:
                    G.add_edge(i, j, weight=float(sim_mat[i, j]))

        return G, sim_mat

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
            print(f'  [{name}]  filters={conv.weight.shape[0]}  '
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
