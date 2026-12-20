"""DRL-MIL, single-stream baselines and controlled variants from the revised paper."""

from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from Models.attn import ResidualGatedFusion
from Models.model_loader import encoder


def wrong_class(logits, labels):
    """Exclude the true class even when all alternative logits are negative."""
    mask = F.one_hot(labels.reshape(-1), num_classes=logits.shape[-1]).bool()
    return logits.detach().masked_fill(mask, -torch.inf).argmax(dim=-1)


def adversarial_loss(logits, labels, target):
    if target == "uniform":
        return -logits.log_softmax(dim=-1).mean()
    if target == "top1":
        return F.cross_entropy(logits, logits.detach().argmax(dim=-1))
    if target != "confuse-other":
        raise ValueError(target)
    return F.cross_entropy(logits, wrong_class(logits, labels))


class MIL(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        d = args.hidden_dim
        self.direct = encoder(args.model, args.input_dim, args.nclass, d)
        self.direct_head = nn.Linear(d, args.nclass)
        self.single = args.variant in ("single", "matched")
        if self.single:
            if args.variant == "matched":
                # Match the registered parameters of two branches plus the two GFU projections.
                extra = sum(p.numel() for p in self.parameters()) + 2 * d * (d + 1)
                width = round((extra - d) / (2 * d + 1))
                self.mlp = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, d))
            return
        # Same starting weights as in the original implementation, independent parameters.
        self.gated = deepcopy(self.direct)
        self.gated_head = nn.Linear(d, args.nclass)
        if args.variant not in ("basic", "cbas", "mean", "direct-only"):
            self.gfu = ResidualGatedFusion(d)

    def forward(self, bag, scores=False):
        direct = self.direct(bag, scores=True) if scores else self.direct(bag)
        output = {}
        if scores:
            direct, output["direct_scores"] = direct
        if self.args.variant == "matched":
            direct = direct + self.mlp(direct)
        output["direct"] = direct
        output["direct_logits"] = self.direct_head(direct)
        probs = output["direct_logits"].softmax(dim=-1)
        if not self.single:
            gated = self.gated(bag, scores=True) if scores else self.gated(bag)
            if scores:
                gated, output["gated_scores"] = gated
            if hasattr(self, "gfu"):
                fused, output["alpha"] = self.gfu(gated, direct)
            elif self.args.variant == "mean":
                fused = 0.5 * (direct.detach() + gated)
            else:
                fused = gated
            output.update(gated=gated, fused=fused, gated_logits=self.gated_head(fused))
            if self.args.variant != "direct-only":
                probs = 0.5 * (probs + output["gated_logits"].softmax(dim=-1))
        output["probs"] = probs
        return output

    def loss(self, output, labels):
        labels = labels.reshape(-1)
        args = self.args
        ibc = F.cross_entropy(output["direct_logits"], labels)
        if self.single:
            return ibc
        ibc = ibc + F.cross_entropy(output["gated_logits"], labels)
        if args.variant in ("basic", "gfu"):
            return ibc
        if args.variant == "cosine":
            similarity = F.cosine_similarity(output["direct"], output["gated"], dim=-1)
            return ibc + 0.1 * similarity.square().mean()
        terms = []
        if args.direction in ("both", "d2g"):
            terms.append(adversarial_loss(self.gated_head(output["direct"].detach()), labels, args.target))
        if args.direction in ("both", "g2d"):
            terms.append(adversarial_loss(self.direct_head(output["gated"]), labels, args.target))
        cbas = sum(terms)
        return cbas if args.variant == "cbas-only" else ibc + args.beta * cbas

    def optimizers(self):
        if self.args.dual_optim:
            direct = list(self.direct.parameters()) + list(self.direct_head.parameters())
            ids = {id(p) for p in direct}
            groups = [direct, [p for p in self.parameters() if id(p) not in ids]]
        else:
            groups = [self.parameters()]
        optimizers = [torch.optim.Adam(group, lr=self.args.lr, weight_decay=self.args.wd)
                      for group in groups]
        schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.args.epochs, eta_min=5e-6) for optimizer in optimizers]
        return optimizers, schedulers
