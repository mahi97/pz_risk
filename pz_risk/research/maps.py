"""Seeded starting positions from the archived wip branch (37d380a)."""

import argparse
import json
import math
import random

import networkx as nx


def generate_map(territories: int, players: int, *, edge_p: float = 0.5, unit_coef: float = 2.0, seed: int) -> nx.Graph:
    """Reproduce get_random_board and the ownership and unit draws in Board.reset.

    An undirected cycle connects the sampled G(n, p). Each player gets
    floor(territories * unit_coef) units, plus one unit on each remainder
    territory assigned to the last player. The allocation is sequential.
    Reuse the same Python and NetworkX versions for exact seeded replay.
    """
    for name, value in (("territories", territories), ("players", players), ("seed", seed)):
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
    if players < 2 or territories < 2 * players:
        raise ValueError("Require at least two players and at least two territories per player")
    if type(edge_p) not in (int, float) or not 0 <= edge_p <= 1:
        raise ValueError("edge_p must be between 0 and 1")
    if type(unit_coef) not in (int, float) or not 1 <= unit_coef < math.inf:
        raise ValueError("unit_coef must be finite and at least 1")

    quota = territories // players
    try:
        extra = int(territories * unit_coef) - quota
    except OverflowError as exc:
        raise ValueError("The product of territories and unit_coef is too large") from exc
    if 0 < extra < 3:
        raise ValueError("The archived allocator would call randint(1, 0). Increase unit_coef or territories.")

    rng = random.Random(seed)
    graph = nx.gnp_random_graph(territories, edge_p, seed=rng)
    nx.add_cycle(graph, range(territories))
    graph.graph.update(territories=territories, players=players, edge_p=edge_p, unit_coef=unit_coef, seed=seed)

    remaining = list(graph)
    for player in range(players):
        if player == players - 1:
            owned = remaining
        else:
            owned = rng.sample(remaining, quota)
            selected = set(owned)
            remaining = [node for node in remaining if node not in selected]

        # The historical cap depends on the initial pool, even for the last player.
        left = extra
        for index, node in enumerate(owned):
            bonus = left
            if left and index < len(owned) - 1:
                bonus = rng.randint(1, min(left, extra // 3))
            graph.nodes[node].update(player=player, units=1 + bonus, gid=1)
            left -= bonus
    return graph


def to_dict(graph: nx.Graph) -> dict:
    """Export a generated position as JSON-compatible parameters, nodes and undirected edges."""
    return {
        "parameters": dict(graph.graph),
        "nodes": [{"id": node, **attrs} for node, attrs in graph.nodes(data=True)],
        "edges": [list(edge) for edge in graph.edges],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--territories", type=int, required=True)
    parser.add_argument("--players", type=int, required=True)
    parser.add_argument("--edge-p", type=float, default=0.5)
    parser.add_argument("--unit-coef", type=float, default=2.0)
    parser.add_argument("--seed", type=int, required=True)
    try:
        graph = generate_map(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(to_dict(graph), separators=(",", ":")))


if __name__ == "__main__":
    main()
