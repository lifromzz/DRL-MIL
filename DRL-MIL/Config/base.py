"""Protocols and run identifiers shared by training, validation and analysis."""

from pathlib import Path
import random

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = {
    "bracs-official": ("BRACS", 7),
    "bracs-patient": ("BRACS_patient", 7),
    "cptac-patient": ("cptac_lung_patient", 3),
    "bracs-slide": ("BRACS_slide", 7),
    "cptac-slide": ("cptac_lung_slide", 3),
    "bracs-slide-legacy": ("BRACS_", 7),
    "cptac-slide-legacy": ("cptac_lung", 3),
}
SEEDS = (0, 1, 2, 3, 4)
DIMENSIONS = {"pg": 1536, "bt": 2048}
BACKBONES = ("abmil", "ilra", "transmil", "wikg")


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def fold_for(protocol, seed):
    return 0 if protocol == "bracs-official" else seed


def run_directory(args):
    tag = (f"{args.variant}_{args.profile}_ep{args.epochs}_{args.metric}_beta{args.beta}"
           f"_{args.direction}_{args.target}_{'dual' if args.dual_optim else 'shared'}"
           f"_lr{args.lr}_wd{args.wd}")
    return args.output / args.protocol / args.encoder / args.model / tag
