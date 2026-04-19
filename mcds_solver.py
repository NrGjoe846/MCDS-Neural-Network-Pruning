"""
MCDSSolver
==========
Greedy approximation for the Minimum Connected Dominating Set (MCDS).

Algorithm outline
-----------------
Phase 1 – Build dominating set:
  • Start from the highest-scored node.
  • Iteratively pick the frontier neighbour that covers the most
    undominated nodes, breaking ties by node score.

Phase 2 – Ensure connectivity:
  • If D is not connected, add shortest-path nodes between components.
  • Uses BFS from the largest component for efficiency.

Phase 3 – Prune redundant nodes:
  • Remove nodes from D (lowest-scored first) while D remains a CDS.

Complexity: O(n² log n) in the worst case — acceptable for per-layer
graphs where n = number of filters (typically 64–512).
"""

import networkx as nx
import numpy as np
from typing import Set, Dict, List, Optional
from utils import get_logger


class MCDSSolver:

    def __init__(
        self,
        coverage_weight: float = 0.6,
        score_weight:    float = 0.4,
    ):
        """
        Parameters
        ----------
        coverage_weight : float
            Weight for new-coverage count in greedy selection.
        score_weight : float
            Weight for node importance score in greedy selection.
        """
        self.coverage_weight = coverage_weight
        self.score_weight    = score_weight
        self.log             = get_logger()

    # ── Public API ────────────────────────────────────────────────────────────

    def solve(self, G: nx.Graph, scores: np.ndarray) -> dict:
        """
        Find an approximate MCDS for graph G.

        Parameters
        ----------
        G       : NetworkX undirected graph (nodes are 0-indexed integers)
        scores  : importance score per node, shape [n_nodes]

        Returns
        -------
        dict with keys:
            'mcds'       : Set[int] — node indices forming the approximate MCDS
            'iterations' : int — total greedy iterations
            'phases'     : dict — per-phase statistics
        """
        nodes = set(G.nodes())
        stats = {'phase1_iters': 0, 'phase2_adds': 0, 'phase3_removals': 0}

        if len(nodes) == 0:
            return {'mcds': set(), 'iterations': 0, 'phases': stats}
        if len(nodes) <= 2:
            return {'mcds': set(nodes), 'iterations': 0, 'phases': stats}

        score_map: Dict[int, float] = {n: float(scores[n]) for n in nodes}

        # Handle disconnected graph: solve each connected component separately
        if not nx.is_connected(G):
            mcds: Set[int] = set()
            for comp in nx.connected_components(G):
                sub   = G.subgraph(comp).copy()
                sub_s = {n: score_map[n] for n in comp}
                result = self._solve_connected(sub, sub_s)
                mcds |= result['mcds']
                for k in stats:
                    stats[k] += result['phases'].get(k, 0)
            return {'mcds': mcds, 'iterations': stats['phase1_iters'],
                    'phases': stats}

        return self._solve_connected(G, score_map)

    # ── Internal solver (assumes G is connected) ──────────────────────────────

    def _solve_connected(
        self, G: nx.Graph, score_map: Dict[int, float]
    ) -> dict:
        nodes = set(G.nodes())
        stats = {'phase1_iters': 0, 'phase2_adds': 0, 'phase3_removals': 0}

        # Trivial cases
        if len(nodes) <= 3:
            return {'mcds': set(nodes), 'iterations': 0, 'phases': stats}

        # ── Phase 1: greedy dominating set ───────────────────────────────────
        D          = set()
        dominated  = set()

        # Seed: highest-scored node
        start = max(score_map, key=lambda x: score_map[x])
        D.add(start)
        dominated.add(start)
        dominated |= set(G.neighbors(start))

        max_iters = len(nodes) * 2
        iteration = 0

        while dominated != nodes and iteration < max_iters:
            iteration += 1

            # Frontier: neighbours of D that are not already in D
            frontier: Set[int] = set()
            for d in D:
                frontier |= set(G.neighbors(d))
            frontier -= D

            if not frontier:
                # Isolated uncovered node — add highest-scored directly
                uncovered = nodes - dominated
                if uncovered:
                    best = max(uncovered, key=lambda x: score_map[x])
                    D.add(best)
                    dominated.add(best)
                    dominated |= set(G.neighbors(best))
                break

            # Pick frontier node that covers most new nodes, weighted by score
            best_node, best_val = None, -1.0
            for u in frontier:
                new_cov = len(set(G.neighbors(u)) - dominated)
                val     = (self.coverage_weight * new_cov +
                           self.score_weight * score_map[u])
                if val > best_val:
                    best_val  = val
                    best_node = u

            D.add(best_node)
            dominated.add(best_node)
            dominated |= set(G.neighbors(best_node))

        stats['phase1_iters'] = iteration

        # ── Phase 2: enforce connectivity (optimised BFS approach) ───────────
        added = self._enforce_connectivity(G, D)
        stats['phase2_adds'] = added

        # ── Phase 3: prune redundant nodes ───────────────────────────────────
        before = len(D)
        D = self._prune_redundant(G, D, nodes, score_map)
        stats['phase3_removals'] = before - len(D)

        return {'mcds': D, 'iterations': iteration, 'phases': stats}

    # ── Connectivity enforcement (optimised) ──────────────────────────────────

    def _enforce_connectivity(self, G: nx.Graph, D: Set[int]) -> int:
        """
        Connect all components of G[D] by adding shortest-path nodes.
        Uses BFS from the largest component for efficiency.

        Returns number of nodes added.
        """
        if len(D) <= 1:
            return 0

        added = 0
        subG = G.subgraph(D).copy()

        for _ in range(len(D)):  # at most |D| iterations
            if nx.is_connected(subG):
                break

            components = list(nx.connected_components(subG))
            # Sort by size (largest first) to use as anchor
            components.sort(key=len, reverse=True)
            anchor = components[0]

            # BFS from anchor nodes in the FULL graph to find nearest node
            # in any other component
            other_nodes = set()
            for comp in components[1:]:
                other_nodes |= comp

            best_path: Optional[List[int]] = None
            best_len = float('inf')

            # Use multi-source BFS from anchor for efficiency
            for target_comp in components[1:]:
                for v in target_comp:
                    for u in anchor:
                        try:
                            path = nx.shortest_path(G, u, v)
                            if len(path) < best_len:
                                best_len  = len(path)
                                best_path = path
                                if best_len <= 2:
                                    break
                        except nx.NetworkXNoPath:
                            continue
                    if best_len <= 2:
                        break
                if best_len <= 2:
                    break

            if best_path is None:
                break

            for node in best_path:
                if node not in D:
                    D.add(node)
                    added += 1

            subG = G.subgraph(D).copy()

        return added

    # ── Redundancy pruning ────────────────────────────────────────────────────

    def _prune_redundant(
        self,
        G:          nx.Graph,
        D:          Set[int],
        all_nodes:  Set[int],
        score_map:  Dict[int, float],
    ) -> Set[int]:
        """
        Remove nodes from D one at a time (lowest-scored first)
        as long as D remains a connected dominating set.
        """
        candidates = sorted(D, key=lambda x: score_map[x])   # lowest score first

        for node in candidates:
            candidate_D = D - {node}
            if len(candidate_D) == 0:
                continue
            if (self._is_dominating(G, candidate_D, all_nodes)
                    and (len(candidate_D) == 1
                         or nx.is_connected(G.subgraph(candidate_D)))):
                D = candidate_D

        return D

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _is_dominating(G: nx.Graph, D: Set[int], all_nodes: Set[int]) -> bool:
        covered = set(D)
        for d in D:
            covered |= set(G.neighbors(d))
        return covered >= all_nodes


# ── Batch solve for all layers ────────────────────────────────────────────────

def solve_all_layers(
    layer_graphs:     Dict[str, tuple],     # {name: (G, scores)}
    min_keep_ratio:   float = 0.2,          # floor: keep at least 20 % of filters
    coverage_weight:  float = 0.6,
    score_weight:     float = 0.4,
) -> Dict[str, dict]:
    """
    Run MCDSSolver on every layer and return {layer_name: result_dict}.

    result_dict contains:
        'keep_set'    : Set[int] — filter indices to keep
        'total'       : int — total filters
        'kept'        : int — kept count
        'pruned'      : int — pruned count
        'prune_ratio' : float — fraction pruned
        'stats'       : dict — solver statistics
        'is_cds'      : bool — whether the final set is a valid CDS
    """
    log     = get_logger()
    solver  = MCDSSolver(coverage_weight=coverage_weight,
                         score_weight=score_weight)
    results = {}

    for name, (G, scores) in layer_graphs.items():
        n_total = G.number_of_nodes()
        result  = solver.solve(G, scores)
        mcds    = result['mcds']

        # Enforce minimum keep floor
        min_keep = max(1, int(n_total * min_keep_ratio))
        if len(mcds) < min_keep:
            # Add back highest-scored nodes until floor is met
            remaining = sorted(set(G.nodes()) - mcds,
                               key=lambda x: -scores[x])
            for node in remaining:
                mcds.add(node)
                if len(mcds) >= min_keep:
                    break

            # Re-verify CDS properties after adding floor nodes
            all_nodes = set(G.nodes())
            if not MCDSSolver._is_dominating(G, mcds, all_nodes):
                # Add nodes to restore domination
                uncovered = all_nodes - mcds
                for d in list(mcds):
                    uncovered -= set(G.neighbors(d))
                uncovered -= mcds
                for node in uncovered:
                    # Add the uncovered node itself
                    mcds.add(node)

            # Re-verify connectivity
            if len(mcds) > 1:
                sub = G.subgraph(mcds)
                if not nx.is_connected(sub):
                    solver._enforce_connectivity(G, mcds)

        prune_ratio = 1 - len(mcds) / n_total

        # Verify CDS property
        all_nodes = set(G.nodes())
        is_cds = (MCDSSolver._is_dominating(G, mcds, all_nodes) and
                  (len(mcds) <= 1 or nx.is_connected(G.subgraph(mcds))))

        results[name] = {
            'keep_set':    mcds,
            'total':       n_total,
            'kept':        len(mcds),
            'pruned':      n_total - len(mcds),
            'prune_ratio': prune_ratio,
            'stats':       result.get('phases', {}),
            'is_cds':      is_cds,
        }

        log.info(f'  [{name}]  total={n_total}  kept={len(mcds)}  '
                 f'pruned={n_total - len(mcds)}  ({prune_ratio*100:.1f}% reduction)  '
                 f'CDS={is_cds}')

    return results
