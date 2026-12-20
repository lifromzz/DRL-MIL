"""Element-wise gated fusion of two bag representations."""

from torch import nn


class ResidualGatedFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn_a = nn.Sequential(nn.Linear(hidden_dim, hidden_dim))
        self.attn_b = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())

    def forward(self, gated, direct):
        direct = direct.detach()
        alpha = self.attn_b(direct)
        return alpha * direct + (1 - alpha) * self.attn_a(gated), alpha
