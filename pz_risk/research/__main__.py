"""Run one reproducible JACOB–HERAT inference check with random weights."""

import json

import torch

from pz_risk.research.herat import HERAT
from pz_risk.research.jacob import encode
from pz_risk.research.maps import generate_map


def main() -> None:
    torch.manual_seed(17)
    board = generate_map(8, 3, seed=17)
    graph = encode(board, players=3)
    model = HERAT().eval()
    with torch.inference_mode():
        nodes, edges = model(*graph.inputs)
    if not torch.isfinite(nodes).all() or not torch.isfinite(edges).all():
        raise RuntimeError("non-finite HERAT scores")

    # The initial phase is reinforcement. Only territories owned by seat 0 are legal.
    choices = [t for t in board if board.nodes[t]["player"] == 0]
    logits = nodes[[graph.territory[t] for t in choices]]
    result = {
        "weights": "random initialization",
        "parameters": sum(p.numel() for p in model.parameters()),
        "nodes": nodes.numel(),
        "edges": edges.numel(),
        "player_values": nodes[graph.players].tolist(),
        "reinforce_player_0": dict(zip(choices, logits.softmax(0).tolist())),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
