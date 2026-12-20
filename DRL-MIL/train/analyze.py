"""Compute the CPTAC patient-fold analyses on frozen, validation-selected models."""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from Config.base import BACKBONES, DIMENSIONS, run_directory
from Config.train_args import get_args
from Lightning.BagDataset_GPU import loader, partitions
from Lightning.Lightning_single_opti import MIL
from train.train_test import fingerprint, restore

RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)


def masks(scores, ratio):
    """Rows are the single baseline, Direct and Gated patch scores."""
    k = round(ratio * scores.shape[1])
    selected = torch.zeros_like(scores, dtype=torch.bool)
    b, d, g = selected.scatter_(1, scores.topk(k, dim=1).indices, True)
    added = (d | g) & ~b
    pool = ~(b | d | g)
    count = int(added.sum())
    joint = ((scores - scores.amin(1, keepdim=True)) /
             (scores.std(1, keepdim=True) + 1e-8)).sum(0)
    # Prefer low joint importance outside the union. Fill a shortfall from its complement.
    control = torch.zeros_like(added)
    for eligible in (pool, ~pool):
        candidates = torch.where(eligible)[0]
        take = min(count - int(control.sum()), len(candidates))
        if take:
            control[candidates[joint[candidates].topk(take, largest=False).indices]] = True
    info = dict(k=k, added=count, supplemented=max(0, count - int(pool.sum())),
                direct_baseline=100 * int((d & b).sum()) / k,
                gated_baseline=100 * int((g & b).sum()) / k,
                direct_gated=100 * int((d & g).sum()) / k,
                triple=100 * int((b & d & g).sum()) / k,
                added_pct=100 * count / k)
    return added, control, info


def inter_slide(reps):
    z = F.normalize(torch.cat(reps).double(), dim=1)
    if len(z) < 2:
        raise ValueError("At least two eligible slides are required")
    sim = (z @ z.T).abs()
    return float(100 * (sim.sum() - sim.trace()) / (len(z) * (len(z) - 1)))


def correct(output, y):
    return 100.0 * int(output["probs"].argmax(1).item() == y)


@torch.inference_mode()
def analyze_fold(opts, seed):
    models = {}
    for variant in ("single", "full", "gfu", "cbas-only"):
        argv = ["--protocol", "cptac-patient", "--profile", "figures", "--variant", variant,
                "--features", str(opts.features), "--model", opts.model, "--encoder", opts.encoder,
                "--device", opts.device, "--output", str(opts.output)]
        if opts.split_dir:
            argv += ["--split-dir", str(opts.split_dir)]
        if opts.epochs:
            argv += ["--epochs", str(opts.epochs)]
        args = get_args(argv)
        frames = partitions(args, seed, include_test=True)
        model = MIL(args).to(args.device).eval()
        restore(model, run_directory(args) / f"seed{seed}", fingerprint(args, frames, seed))
        models[variant] = model

    rows, similarities = [], []
    reps = {v: [] for v in ("full", "gfu", "cbas-only")}
    for bag, label, name in loader(frames["test"], args):
        if bag.shape[1] < 20:
            continue
        x, y = bag[0].to(args.device), label.item()
        base = models["single"](x, scores=True)
        full = models["full"](x, scores=True)
        scores = torch.stack([base["direct_scores"], full["direct_scores"], full["gated_scores"]])
        for variant in reps:
            m = models[variant]
            o = full if variant == "full" else m(x)
            a = o["direct_logits"].argmax(1) == m.direct_head(o["gated"]).argmax(1)
            b = o["gated_logits"].argmax(1) == m.gated_head(o["direct"]).argmax(1)
            reps[variant].append((o["direct"].cpu(), o["fused"].cpu(), 50 * (a.item() + b.item())))
        for ratio in RATIOS:
            added, control, info = masks(scores, ratio)
            row = dict(seed=seed, path=name[0], ratio=ratio, full_accuracy=correct(full, y), **info)
            if info["added"]:
                row.update(added_dual=correct(models["full"](x[added]), y),
                           added_single=correct(models["single"](x[added]), y),
                           control_dual=correct(models["full"](x[control]), y))
            rows.append(row)
    for variant, records in reps.items():
        if len(records) < 2:
            raise ValueError(f"Insufficient eligible test slides in fold {seed}")
        d, f, agreement = zip(*records)
        cosine = F.cosine_similarity(torch.cat(d).double(), torch.cat(f).double()).abs()
        similarities.append(dict(seed=seed, variant=variant, n=len(d), feature_cosine=100 * cosine.mean().item(),
                                 cross_agreement=sum(agreement) / len(d), inter_direct=inter_slide(d),
                                 inter_fused=inter_slide(f)))
    return rows, similarities


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=BACKBONES)
    parser.add_argument("--encoder", required=True, choices=DIMENSIONS)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, help="Override all budgets for a pipeline check")
    args = parser.parse_args(argv)
    result = args.output / "analysis" / args.encoder / args.model
    if args.epochs:
        result = result / f"ep{args.epochs}"
    result.mkdir(parents=True, exist_ok=True)
    rows, similarity = [], []
    for seed in range(5):
        details, sim = analyze_fold(args, seed)
        rows.extend(details)
        similarity.extend(sim)
    slides = pd.DataFrame(rows)
    slides.to_csv(result / "patch_slides.csv", index=False)
    group = slides.groupby(["seed", "ratio"])
    folds = group.mean(numeric_only=True)
    folds["n"] = group.size()
    folds["n_nonempty"] = group.added.apply(lambda x: (x > 0).sum())
    folds.to_csv(result / "patch_folds.csv")
    folds.groupby(level="ratio").mean().to_csv(result / "patch_means.csv")
    sim = pd.DataFrame(similarity)
    sim.to_csv(result / "similarity_folds.csv", index=False)
    sim.drop(columns="seed").groupby("variant").mean().to_csv(result / "similarity_means.csv")


if __name__ == "__main__":
    main()
