import json
import random
import subprocess
import sys

import networkx as nx
import pytest

from pz_risk.research.maps import generate_map, to_dict


def test_archived_starting_position():
    # wip 37d380a, random.seed(17), get_random_board(8, 3, 16, True, 0.5), reset(3).
    state = random.getstate()
    graph = generate_map(8, 3, seed=17)
    assert random.getstate() == state
    assert set(graph.edges) == {
        (0, 4),
        (0, 1),
        (0, 7),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 6),
        (2, 3),
        (2, 6),
        (3, 4),
        (3, 7),
        (4, 5),
        (5, 6),
        (6, 7),
    }
    expected = [(1, 5), (0, 5), (0, 11), (2, 3), (2, 5), (2, 4), (1, 11), (2, 6)]
    for node, (player, units) in enumerate(expected):
        assert graph.nodes[node] == {"player": player, "units": units, "gid": 1}
    # Two remainder territories give player 2 a total of 18 rather than 16.
    assert [sum(d["units"] for _, d in graph.nodes(data=True) if d["player"] == i) for i in range(3)] == [16, 16, 18]


@pytest.mark.parametrize("edge_p, edges", [(0, 10), (1, 45)])
def test_connectivity_and_fractional_coefficient(edge_p, edges):
    graph = generate_map(10, 2, edge_p=edge_p, unit_coef=1.35, seed=42)
    assert not graph.is_directed()
    assert nx.is_connected(graph)
    assert graph.number_of_edges() == edges
    assert all(graph.has_edge(i, (i + 1) % 10) for i in range(10))
    assert sum(nx.get_node_attributes(graph, "units").values()) == 26


@pytest.mark.parametrize("key, value", [("territories", 8.0), ("players", True), ("seed", None)])
def test_integer_parameters(key, value):
    params = {"territories": 8, "players": 3, "seed": 17}
    params[key] = value
    with pytest.raises(TypeError, match=key):
        generate_map(**params)


@pytest.mark.parametrize(
    "params",
    [
        {"players": 1},
        {"territories": 5},
        {"edge_p": -0.1},
        {"edge_p": 1.1},
        {"edge_p": float("nan")},
        {"unit_coef": 0.9},
        {"unit_coef": float("inf")},
        {"unit_coef": 1e308},
    ],
)
def test_invalid_ranges(params):
    with pytest.raises(ValueError):
        generate_map(**({"territories": 8, "players": 3, "seed": 17} | params))


def test_empty_historical_draw():
    with pytest.raises(ValueError, match="randint"):
        generate_map(4, 2, unit_coef=1, seed=0)


def test_cli_json_round_trip():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pz_risk.research.maps",
            "--territories",
            "8",
            "--players",
            "3",
            "--edge-p",
            "0.5",
            "--unit-coef",
            "2",
            "--seed",
            "17",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    data = json.loads(result.stdout)
    assert data["parameters"] == {"territories": 8, "players": 3, "edge_p": 0.5, "unit_coef": 2, "seed": 17}
    assert data["nodes"][0] == {"id": 0, "player": 1, "units": 5, "gid": 1}
    assert len(data["edges"]) == 14
    assert data == to_dict(generate_map(**data["parameters"]))
