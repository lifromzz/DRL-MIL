"""Command-line options for the revised manuscript and its ablations."""

import argparse
from pathlib import Path

from Config.base import BACKBONES, DIMENSIONS, PROTOCOLS, ROOT, SEEDS


def get_argp():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=PROTOCOLS)
    parser.add_argument("--encoder", choices=DIMENSIONS, required=True)
    parser.add_argument("--features", required=True, type=Path, help="Directory containing <slide>.pt files")
    parser.add_argument("--model", required=True, choices=BACKBONES)
    parser.add_argument("--split-dir", type=Path, help="Override the directory containing fold CSVs")
    parser.add_argument("--output", default=ROOT / "outputs/runs", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--phase", choices=("fit", "test", "both", "check"), default="both",
                        help="Use fit during model selection. Test only after fixing the configuration.")
    parser.add_argument("--profile", choices=("main", "figures", "components"), default="main")
    parser.add_argument("--variant", default="full", choices=(
        "full", "single", "matched", "basic", "cbas", "gfu", "cosine", "cbas-only", "mean", "direct-only"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--metric", choices=("accuracy", "auc"))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--direction", choices=("both", "d2g", "g2d"), default="both")
    parser.add_argument("--target", choices=("confuse-other", "uniform", "top1"), default="confuse-other")
    parser.add_argument("--dual-optim", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float)
    parser.add_argument("--select-beta", action="store_true",
                        help="Fit 0.1, 0.3, 0.5, 0.7 on all five seeds and rank by mean validation accuracy")
    return parser
