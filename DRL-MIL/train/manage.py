"""Run from the inner DRL-MIL directory with python -m train.manage."""

from copy import copy

from Config.base import run_directory
from Config.train_args import get_args
from train.train_test import check, run_phase, save_json


def main(argv=None):
    args = get_args(argv)
    if args.phase == "check":
        return check(args)
    if args.select_beta:
        candidates = []
        for beta in (0.1, 0.3, 0.5, 0.7):
            candidate = copy(args)
            candidate.beta = beta
            summary = run_phase(candidate, testing=False)
            candidates.append(dict(beta=beta, validation_accuracy=summary["accuracy"]["mean"]))
        winner = max(candidates, key=lambda row: row["validation_accuracy"])
        report = dict(candidates=candidates, selected_beta=winner["beta"])
        for entry in candidates:
            candidate.beta = entry["beta"]
            save_json(run_directory(candidate) / "beta_selection.json", report)
        print(report)
        return
    if args.phase in ("fit", "both"):
        run_phase(args, testing=False)
    if args.phase in ("test", "both"):
        run_phase(args, testing=True)


if __name__ == "__main__":
    main()
