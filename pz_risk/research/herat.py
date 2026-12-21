"""Single-layer HERAT from the archived HATGNN and EHATConv (wip, 37d380a).

The module names and tensor layouts match the original PyG 2.6.1 state
dictionary. Only PyTorch is needed to run this implementation.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _TypedLinear(nn.Module):
    """Apply a separate affine map to each node or edge type."""

    def __init__(self, num_types: int, inputs: int, outputs: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_types, inputs, outputs))
        self.bias = nn.Parameter(torch.empty(num_types, outputs))
        bound = inputs**-0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor, types: Tensor) -> Tensor:
        # One matrix multiplication per type, matching the archived PyG layer.
        out = x.new_zeros((x.size(0), self.bias.size(1)))
        for i, weight in enumerate(self.weight):
            mask = types == i
            out[mask] = x[mask] @ weight
        return out + self.bias[types]


def _incoming_softmax(logits: Tensor, dst: Tensor, num_nodes: int) -> Tensor:
    """Normalize attention over the incoming edges of each destination."""
    maxima = logits.new_full((num_nodes,), -torch.inf)
    maxima.scatter_reduce_(0, dst, logits.detach(), reduce="amax")
    weights = (logits - maxima[dst]).exp()
    totals = logits.new_zeros(num_nodes).index_add_(0, dst, weights)
    return weights / totals[dst]


class _EHATConv(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.hetero_lin = _TypedLinear(3, 4, width)
        self.edge_type_emb = nn.Embedding(4, 4)
        self.edge_attr_emb = nn.Linear(3 * width + 5, width, bias=False)
        self.att = nn.Linear(4 * width + 4, 1, bias=False)
        self.lin = nn.Linear(2 * width, width)

    def forward(self, x: Tensor, edge_index: Tensor, node_type: Tensor, edge_type: Tensor) -> tuple[Tensor, Tensor]:
        nodes = self.hetero_lin(x, node_type)
        src, dst = edge_index
        sender, receiver = nodes[src], nodes[dst]
        relation = F.leaky_relu(self.edge_type_emb(edge_type), 0.2)
        context = torch.cat((receiver, sender, receiver + sender, relation), dim=1)

        # The first layer starts with a scalar zero for each edge's prior state.
        prior = context.new_zeros((src.numel(), 1))
        edges = F.leaky_relu(self.edge_attr_emb(torch.cat((context, prior), dim=1)), 0.2)
        logits = F.leaky_relu(self.att(torch.cat((context, edges), dim=1)), 0.2)
        attention = _incoming_softmax(logits.squeeze(1), dst, nodes.size(0))
        messages = self.lin(torch.cat((sender, edges), dim=1)) * attention.unsqueeze(1)
        incoming = torch.zeros_like(nodes).index_add_(0, dst, messages)
        return nodes + incoming, edges


class HERAT(nn.Module):
    """Score nodes and directed edges of a JACOB graph in their input order.

    The manuscript baseline uses width 128 (86,043 parameters). The outputs
    are unnormalized scores. Action selection and value lookup are separate.
    """

    def __init__(self, width: int = 128):
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        self.conv1 = _EHATConv(width)
        self.node_classifier = _TypedLinear(3, width, 1)
        self.edge_classifier = _TypedLinear(4, width, 1)

    def forward(self, x: Tensor, edge_index: Tensor, node_type: Tensor, edge_type: Tensor) -> tuple[Tensor, Tensor]:
        """Map [N, 4] features, [2, E] source/destination indices and type IDs
        ([N] and [E]) to a pair of score vectors with shapes [N] and [E].
        """
        nodes, edges = self.conv1(x, edge_index, node_type, edge_type)
        nodes = F.dropout(F.relu(nodes), p=0.5, training=self.training)
        edges = F.dropout(F.relu(edges), p=0.5, training=self.training)
        return self.node_classifier(nodes, node_type).squeeze(1), self.edge_classifier(edges, edge_type).squeeze(1)
