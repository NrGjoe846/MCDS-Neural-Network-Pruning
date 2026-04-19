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

Phase 3 – Prune redundant nodes:
  • Remove nodes from D (lowest-scored first) while D remains a CDS.

Complexity: O(n² log n) in the worst case — acceptable for per-layer
graphs where n = number of filters (typically 64–512).
"""

import networkx as nx
import numpy as np
from typing import Set, Dict, List, Optional


class MCDSSolver:

    # ── Public API ────────────────────────────────────────────────────────────

    def solve(self, G: nx.Graph, scores: np.ndarray) -> Set[int]:
        """
        Find an approximate MCDS for graph G.

        Parameters
        ----------
        G       : NetworkX undirected graph (nodes are 0-indexed integers)
        scores  : importance score per node, shape [n_nodes]

        Returns
        -------
        Set[int] — node indices that form the approximate MCDS
                   (these are the filters to KEEP)
        """
        nodes = set(G.nodes())

        if len(nodes) == 0:
            return set()
        if len(nodes) == 1:
            return set(nodes)
        if len(nodes) == 2:
            return set(nodes)

        score_map: Dict[int, float] = {n: float(scores[n]) for n in nodes}

        # Handle disconnected graph: solve each connected component separately
        if not nx.is_connected(G):
            mcds: Set[int] = set()
            for comp in nx.connected_components(G):
                sub   = G.subgraph(comp).copy()
                sub_s = {n: score_map[n] for n in comp}
                mcds |= self._solve_connected(sub, sub_s)
            return mcds

        return self._solve_connected(G, score_map)

    # ── Internal solver (assumes G is connected) ──────────────────────────────

    def _solve_connected(
        self, G: nx.Graph, score_map: Dict[int, float]
    ) -> Set[int]:
        nodes = set(G.nodes())

        # Trivial cases
        if len(nodes) <= 3:
            return set(nodes)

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
                val     = 0.6 * new_cov + 0.4 * score_map[u]
                if val > best_val:
                    best_val  = val
                    best_node = u

            D.add(best_node)
            dominated.add(best_node)
            dominated |= set(G.neighbors(best_node))

        # ── Phase 2: enforce connectivity ────────────────────────────────────
        D = self._enforce_connectivity(G, D)

        # ── Phase 3: prune redundant nodes ───────────────────────────────────
        D = self._prune_redundant(G, D, nodes, score_map)

        return D

    # ── Connectivity enforcement ──────────────────────────────────────────────

    def _enforce_connectivity(self, G: nx.Graph, D: Set[int]) -> Set[int]:
        """
        Connect all components of G[D] by adding Steiner-path nodes.
        """
        if len(D) <= 1:
            return D

        subG = G.subgraph(D).copy()

        for _ in range(len(D)):          # at most |D| iterations
            if nx.is_connected(subG):
                break

            components = list(nx.connected_components(subG))
            comp0      = components[0]

            # Find shortest path from comp0 to any other component
            best_path: Optional[List[int]] = None
            best_len = float('inf')

            for comp in components[1:]:
                for u in comp0:
                    for v in comp:
                        try:
                            path = nx.shortest_path(G, u, v)
                            if len(path) < best_len:
                                best_len  = len(path)
                                best_path = path
                        except nx.NetworkXNoPath:
                            continue

            if best_path is None:
                break

            for node in best_path:
                D.add(node)

            subG = G.subgraph(D).copy()

        return D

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
    layer_graphs: Dict[str, tuple],    # {name: (G, scores)}
    min_keep_ratio: float = 0.2,       # floor: keep at least 20 % of filters
) -> Dict[str, Set[int]]:
    """
    Run MCDSSolver on every layer and return {layer_name: set_of_filters_to_keep}.

    min_keep_ratio prevents collapsing a layer to almost nothing.
    """
    solver  = MCDSSolver()
    results = {}

    for name, (G, scores) in layer_graphs.items():
        n_total = G.number_of_nodes()
        mcds    = solver.solve(G, scores)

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

        prune_ratio = 1 - len(mcds) / n_total
        results[name] = mcds
        print(f'  [{name}]  total={n_total}  kept={len(mcds)}  '
              f'pruned={n_total - len(mcds)}  ({prune_ratio*100:.1f}% reduction)')

    return results
