"""Map the research model's outputs to the installed PZ Risk environment."""

import torch

from pz_risk.core import Board, GameState
from pz_risk.research.herat import HERAT
from pz_risk.research.jacob import encode


def score_actions(model: HERAT, board: Board, player: int) -> tuple[list, torch.Tensor, torch.Tensor]:
    """Return legal actions, aligned categorical logits and a value for every seat.

    Use model.eval() for inference. Gradients are retained for policy training.
    The live environment still determines combat, card awards and other rules.
    """
    if not 0 <= player < len(board.players) or not board.player_nodes(player):
        raise ValueError("expected a living player on an initialized board")
    _, actions = board.valid_actions(player)
    if not actions:
        raise ValueError(f"no policy decision in phase {board.state.name}")

    graph = encode(board.g, len(board.players), device=next(model.parameters()).device)
    nodes, edges = model(*graph.inputs)
    if board.state == GameState.Reinforce:
        logits = nodes[[graph.territory[node] for node in actions]]
    elif board.state in (GameState.Attack, GameState.Fortify):
        if board.state == GameState.Attack:
            indices = [graph.attack[pair] for _, pair in actions[1:]]
        else:
            indices = [graph.fortify[src, dst] for _, src, dst, _ in actions[1:]]
        # In both phases Board.valid_actions lists the skip action first.
        logits = torch.cat((edges.new_tensor([0.1]), edges[indices]))
    elif board.state == GameState.Move:
        # The archived categorical policy has a single move logit, so it always
        # selects action 0 (keep all transferred units in the captured territory).
        logits = nodes.new_full((len(actions),), -torch.inf)
        logits[0] = 0
    elif board.state == GameState.Card:
        # Compatibility with the current game only. Archived evaluators award no cards.
        logits = nodes.new_tensor(actions)
    else:
        raise ValueError(f"unsupported phase {board.state.name}")
    return actions, logits, nodes[graph.players]
