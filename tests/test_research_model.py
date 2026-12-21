"""Regression checks for the single-layer JACOB–HERAT benchmark port."""

import json

import networkx as nx
import pytest
import torch

from pz_risk.core import Board, GameState, Player
from pz_risk.research.__main__ import main
from pz_risk.research.herat import HERAT
from pz_risk.research.jacob import encode
from pz_risk.research.maps import generate_map
from pz_risk.research.policy import score_actions


def test_inference_example(capsys):
    with torch.random.fork_rng(devices=[]):
        main()
    data = json.loads(capsys.readouterr().out)
    assert data["weights"] == "random initialization"
    assert (data["parameters"], data["nodes"], data["edges"]) == (86043, 12, 64)
    assert len(data["player_values"]) == 3
    assert set(data["reinforce_player_0"]) == {"1", "2"}
    assert sum(data["reinforce_player_0"].values()) == pytest.approx(1)


def test_archive_reference_outputs():
    # Reference: get_geom_from_board + HATGNN at 37d380a, PyG 2.6.1, CPU.
    # Deterministic synthetic weights avoid relying on a particular RNG or checkpoint.
    graph = encode(generate_map(8, 3, seed=17), 3)
    model = HERAT(8).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.linspace(-0.2, 0.2, param.numel()).reshape_as(param))
        nodes, edges = model(*graph.inputs)
    assert graph.x[graph.players].tolist() == [[2, 16, 0, 0], [2, 16, 0, 0], [4, 18, 0, 0]]
    assert graph.x[1].tolist() == [0, 5, 4, 1]
    torch.testing.assert_close(nodes[graph.players], torch.tensor([0.04815303, 0.04815303, 0.05103897]))
    torch.testing.assert_close(edges[[graph.attack[0, 4], graph.fortify[1, 2]]], torch.tensor([-3.4488771, -2.0676248]))


@pytest.mark.parametrize("width, count", [(8, 603), (16, 1819), (64, 22555), (128, 86043)])
def test_architecture_and_gradients(width, count):
    graph = encode(generate_map(8, 3, seed=17), 3)
    model = HERAT(width)
    assert sum(p.numel() for p in model.parameters()) == count
    nodes, edges = model(*graph.inputs)
    assert nodes.shape == (12,)
    assert edges.shape == graph.edge_type.shape
    (nodes.square().mean() + edges.square().mean()).backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_relabeling_and_eliminated_player():
    board = nx.path_graph([10, 20, 30, 40, 50])
    for node in board:
        board.nodes[node].update(player=int(node == 40), units=1 if node == 20 else 2)
    graph = encode(board, 3)
    assert graph.x[graph.players].tolist() == [[4, 7, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0]]
    assert (10, 30) in graph.fortify  # Through a friendly intermediate territory.
    assert (10, 50) not in graph.fortify and (20, 10) not in graph.fortify
    assert set(graph.attack) == {(30, 40), (40, 30), (40, 50), (50, 40)}
    for pairs, kind in [(graph.attack, 0), (graph.fortify, 1)]:
        for (src, dst), i in pairs.items():
            assert graph.edge_type[i] == kind
            assert graph.edge_index[:, i].tolist() == [graph.territory[src], graph.territory[dst]]


@pytest.mark.parametrize("key, value", [("units", 0), ("player", -1), ("player", 2), ("units", 1.1)])
def test_reject_invalid_attributes(key, value):
    graph = generate_map(8, 2, seed=2)
    graph.nodes[3][key] = value
    with pytest.raises(ValueError, match=key):
        encode(graph, 2)


def test_current_environment_action_order(board_4node):
    board = board_4node
    # Bundled maps use one-based territory IDs.
    for i, node in enumerate(board.g):
        board.g.nodes[node].update(units=5, player=i // 2)
    model = HERAT(8).eval()
    graph = encode(board.g, 2)
    nodes, edges = model(*graph.inputs)
    for phase in [GameState.Reinforce, GameState.Attack, GameState.Fortify]:
        board.state = phase
        actions, logits, values = score_actions(model, board, 0)
        assert actions == board.valid_actions(0)[1]
        assert len(actions) == len(logits) and len(actions) > 1
        torch.testing.assert_close(values, nodes[graph.players])
        if phase == GameState.Reinforce:
            torch.testing.assert_close(logits, nodes[[graph.territory[t] for t in actions]])
        else:
            assert logits[0].item() == pytest.approx(0.1)
            for action, logit in zip(actions[1:], logits[1:]):
                idx = graph.attack[action[1]] if phase == GameState.Attack else graph.fortify[action[1:3]]
                torch.testing.assert_close(logit, edges[idx])


def test_current_environment_move_card_and_end():
    graph = generate_map(8, 3, seed=17)
    board = Board(graph, {"num_of_groups": 1, "num_of_wild": 0})
    board.players = [Player(i) for i in range(3)]
    model = HERAT(8).eval()
    board.last_attack = (1, 2)
    board.state = GameState.Move
    actions, logits, _ = score_actions(model, board, 0)
    assert actions[0] == 0 and len(actions) > 1
    assert logits.softmax(0).tolist() == [1.0] + [0.0] * (len(actions) - 1)
    board.state = GameState.Card
    assert score_actions(model, board, 0)[1].tolist() == [0.0, 1.0]
    board.state = GameState.EndTurn
    with pytest.raises(ValueError, match="no policy decision"):
        score_actions(model, board, 0)
