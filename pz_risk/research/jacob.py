"""Encode an engine-independent board as the JACOB graph used by HATGNN at 37d380a."""

from dataclasses import dataclass
from numbers import Integral

import networkx as nx
import torch
from torch import Tensor


@dataclass
class JACOB:
    """Rows for the scorer, plus lookups keyed by the engine's own territory IDs."""

    x: Tensor
    edge_index: Tensor
    node_type: Tensor
    edge_type: Tensor
    territory: dict[int, int]
    players: slice
    attack: dict[tuple[int, int], int]
    fortify: dict[tuple[int, int], int]

    @property
    def inputs(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.x, self.edge_index, self.node_type, self.edge_type


def encode(graph: nx.Graph, players: int, *, device=None) -> JACOB:
    """Build the pruned graph directly. Each territory has a player and a positive unit count.

    Pass the original number of seats, including eliminated players. Node IDs need
    not be zero-based. Neither the NetworkX graph nor the game's turn state is mutated.
    """
    if graph.is_directed() or graph.is_multigraph() or not graph or nx.number_of_selfloops(graph):
        raise ValueError("expected a nonempty simple undirected territory graph")
    if not isinstance(players, Integral) or players < 2:
        raise ValueError("players must be an integer of at least two")

    territory = {node: i for i, node in enumerate(graph)}
    n = len(graph)
    dummy = n + players
    owned = [[] for _ in range(players)]
    # Columns count outgoing own, have, attack and fortify relations. The archive
    # creates one node per unit, counts the incident 'have' edges, then prunes it.
    features = [[0, 0, 0, 0] for _ in range(dummy + 1)]
    for node, data in graph.nodes(data=True):
        owner, units = data.get("player"), data.get("units")
        if not isinstance(owner, Integral) or not 0 <= owner < players:
            raise ValueError(f"invalid player for territory {node}")
        if not isinstance(units, Integral) or units < 1:
            raise ValueError(f"invalid units for territory {node}")
        owned[owner].append(node)
        features[territory[node]][1] = int(units)
        features[n + owner][0] += 1
        features[n + owner][1] += int(units)

    # Preserve the historical attack order (incident edges in graph.edges order).
    targets = {node: [] for node in graph}
    for a, b in graph.edges:
        if graph.nodes[a]["player"] != graph.nodes[b]["player"]:
            targets[a].append(b)
            targets[b].append(a)

    components = {}
    for group in owned:
        for component in nx.connected_components(graph.subgraph(group)):
            ordered = sorted(component, key=territory.get)
            for node in ordered:
                components[node] = ordered

    pairs, kinds = [], []
    attack, fortify = {}, {}

    def add(src, dst, kind):
        pairs.append((src, dst))
        kinds.append(kind)

    for node, i in territory.items():
        if features[i][1] > 1:
            for dest in targets[node]:
                attack[node, dest] = len(pairs)
                add(i, territory[dest], 0)
            for dest in components[node]:
                if dest != node:
                    fortify[node, dest] = len(pairs)
                    add(i, territory[dest], 1)
            features[i][2:] = [len(targets[node]), len(components[node]) - 1]
        add(i, dummy, 3)
    for owner, group in enumerate(owned):
        for node in group:
            add(n + owner, territory[node], 2)
        add(n + owner, dummy, 3)
    for i in range(dummy):
        add(dummy, i, 3)

    return JACOB(
        x=torch.tensor(features, dtype=torch.float32, device=device),
        edge_index=torch.tensor(pairs, dtype=torch.long, device=device).t().contiguous(),
        node_type=torch.tensor([0] * n + [1] * players + [2], device=device),
        edge_type=torch.tensor(kinds, device=device),
        territory=territory,
        players=slice(n, dummy),
        attack=attack,
        fortify=fortify,
    )
