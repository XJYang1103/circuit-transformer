"""Recurrent proposal head for extensions of a rooted DFS fragment."""

import torch
from torch import nn


class LongDraftHead(nn.Module):
    """Continue proposing nodes from the fixed backbone context at the root."""

    def __init__(self, backbone_width, position_width, num_nodes, state_width=256):
        super().__init__()
        self.initial = nn.Linear(backbone_width, state_width)
        self.tokens = nn.Embedding(num_nodes + 2, state_width)
        self.positions = nn.Linear(position_width, state_width, bias=False)
        self.recurrent = nn.GRUCell(state_width, state_width)
        self.output = nn.Linear(state_width, num_nodes)

    def initial_state(self, context):
        return self.initial(context).tanh()

    def advance(self, state, token, next_position):
        """Read the previous node and the DFS location of the next prediction."""
        features = self.tokens(token) + self.positions(next_position)
        state = self.recurrent(features, state)
        return state, self.output(state)
