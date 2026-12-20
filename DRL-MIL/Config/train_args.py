import math

import torch

from Config.args_base import get_argp
from Config.base import DIMENSIONS, PROTOCOLS, ROOT, SEEDS


def get_args(argv=None):
    parser = get_argp()
    args = parser.parse_args(argv)
    folder, args.nclass = PROTOCOLS[args.protocol]
    args.split_dir = args.split_dir or ROOT / "data" / folder
    args.input_dim = DIMENSIONS[args.encoder]
    args.hidden_dim = args.input_dim if args.model == "abmil" else 512
    if args.model == "ilra" and args.variant == "single":
        args.hidden_dim = 256
    args.wd = (0.0 if args.model == "ilra" else 1e-5) if args.wd is None else args.wd
    if args.profile == "figures" and args.protocol != "cptac-patient":
        parser.error("The figures use the CPTAC patient folds")
    if args.profile == "components" and (not args.protocol.endswith("-patient") or args.encoder != "pg"):
        parser.error("The component study uses patient folds and ViT features")
    if args.variant == "matched" and args.profile != "components":
        parser.error("Use --profile components for the matched single-stream baseline")
    if args.dual_optim and args.variant in ("single", "matched"):
        parser.error("Two optimizers require two streams")
    if args.epochs is None:
        short = args.profile == "components" or (args.profile == "figures" and args.variant != "single")
        args.epochs = 20 if short else 50
    args.metric = args.metric or ("accuracy" if args.profile == "main" else "auc")
    if args.epochs < 1 or not all(math.isfinite(x) for x in (args.beta, args.lr, args.wd)) or (
            args.lr <= 0 or args.beta < 0 or args.wd < 0):
        parser.error("Invalid epochs, learning rate, beta or weight decay")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    if args.select_beta and (args.phase != "fit" or sorted(args.seeds) != list(SEEDS)
                             or args.variant != "full" or args.metric != "accuracy"):
        parser.error("Use --select-beta with --phase fit, full DRL-MIL, validation accuracy and all seeds")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args
