"""Backbone factories for one bag of shape [N, D]."""

from Models.abmil import Attention
from Models.ILRA import ILRA
from Models.TransMIL import TransMIL
from Models.WiKG import WiKG


def encoder(name, dim, classes, hidden_dim):
    if name == "abmil":
        return Attention(in_size=dim)
    if name == "ilra":
        return ILRA(feat_dim=dim, hidden_feat=hidden_dim, num_layers=2, num_heads=8, topk=1, ln=True)
    if name == "transmil":
        return TransMIL(input_dim=dim, n_classes=classes)
    if name == "wikg":
        return WiKG(dim_in=dim, dim_hidden=512, topk=6, agg_type="bi-interaction",
                    dropout=0.3, pool="mean")
    raise ValueError(f"Unknown backbone: {name}")
