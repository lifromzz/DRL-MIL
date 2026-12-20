"""Train on one slide per update and evaluate the selected checkpoint once per split."""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from Config.base import fold_for, run_directory, seed_run
from Lightning.BagDataset_GPU import loader, partitions
from Lightning.Lightning_single_opti import MIL
from Lightning.metric_LG import metrics, summarize


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(args, frames, seed):
    fields = ("model", "encoder", "protocol", "variant", "profile", "epochs", "metric",
              "direction", "target", "dual_optim", "lr", "wd", "beta", "input_dim", "nclass")
    info = {k: getattr(args, k) for k in fields}
    info.update(seed=seed, fold=fold_for(args.protocol, seed), batch_size=1, eta_min=5e-6)
    for part in ("train", "val"):
        data = frames[part].to_csv(index=False, lineterminator="\n").encode()
        info[part + "_sha256"] = hashlib.sha256(data).hexdigest()
    return info


@torch.inference_mode()
def evaluate(model, batches, args, test=False):
    model.eval()
    names, labels, probabilities = [], [], []
    for bag, label, name in batches:
        if test and args.profile == "figures" and bag.size(1) < 20:
            continue
        output = model(bag[0].to(args.device))
        names.append(name[0])
        labels.append(label.item())
        probabilities.append(output["probs"][0].cpu().numpy())
    scores = metrics(labels, probabilities)
    p = np.asarray(probabilities)
    table = pd.DataFrame({"path": names, "STAS": labels, "prediction": p.argmax(1)})
    for i in range(args.nclass):
        table[f"prob_{i}"] = p[:, i]
    return scores, table


def fit(model, frames, args, seed, folder, config):
    train = loader(frames["train"], args, training=True)
    val = loader(frames["val"], args)
    optimizers, schedulers = model.optimizers()
    best, history = -float("inf"), []
    for epoch in range(1, args.epochs + 1):
        model.train()
        lr = optimizers[0].param_groups[0]["lr"]
        total = torch.zeros((), device=args.device)
        for bag, label, name in train:
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(bag[0].to(args.device)), label.to(args.device))
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss for {name[0]}")
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
            total += loss.detach()
        for scheduler in schedulers:
            scheduler.step()
        scores, table = evaluate(model, val, args)
        row = dict(epoch=epoch, lr=lr, loss=total.item() / len(train), **scores)
        history.append(row)
        print(f"seed={seed} epoch={epoch} val_{args.metric}={scores[args.metric]:.4f}", flush=True)
        if scores[args.metric] > best:
            best = scores[args.metric]
            temporary = folder / "best.pt.tmp"
            torch.save(dict(config=config, epoch=epoch, val=scores, model=model.state_dict()), temporary)
            temporary.replace(folder / "best.pt")
            table.to_csv(folder / "val_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)


def restore(model, folder, config):
    if not (folder / "history.csv").exists() or len(pd.read_csv(folder / "history.csv")) != config["epochs"]:
        raise ValueError(f"Missing or incomplete training history: {folder}")
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if saved["config"] != config:
        raise ValueError(f"Configuration or train/validation partition changed: {folder}")
    model.load_state_dict(saved["model"])
    return saved["epoch"], saved["val"]


def run_one(args, seed, testing):
    seed_run(seed)
    frames = partitions(args, seed, include_test=testing)
    config = fingerprint(args, frames, seed)
    folder = run_directory(args) / f"seed{seed}"
    model = MIL(args).to(args.device)
    if not testing:
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "best.pt").exists():
            raise FileExistsError(f"Run already exists: {folder}. Choose a new --output or --phase test.")
        save_json(folder / "config.json", config)
        fit(model, frames, args, seed, folder, config)
    epoch, validation = restore(model, folder, config)
    if testing:
        scores, table = evaluate(model, loader(frames["test"], args), args, test=True)
        table.to_csv(folder / "test_predictions.csv", index=False)
        save_json(folder / "test_metrics.json", dict(n=len(table), **scores))
    else:
        scores = validation
    return dict(seed=seed, fold=config["fold"], best_epoch=epoch, **scores)


def check(args):
    seen, all_slides, seen_patients = set(), None, set()
    for seed in args.seeds:
        frames = partitions(args, seed, include_test=True)
        union = set().union(*(set(frame.path) for frame in frames.values()))
        if all_slides is not None and union != all_slides:
            raise ValueError("Cohort differs across folds")
        all_slides = union
        if args.protocol != "bracs-official":
            test = frames["test"]
            if seen & set(test.path):
                raise ValueError("Repeated test slide")
            seen.update(test.path)
            if args.protocol.endswith("-patient"):
                if seen_patients & set(test.patient_id):
                    raise ValueError("Repeated test patient")
                seen_patients.update(test.patient_id)
        for frame in frames.values():
            dataset = loader(frame, args).dataset
            if seed != args.seeds[0]:
                continue
            for index in range(len(dataset)):
                dataset[index]
        print(f"Checked seed {seed}, {len(union)} slides", flush=True)
    if len(args.seeds) == 5 and args.protocol != "bracs-official" and seen != all_slides:
        raise ValueError("Incomplete five-fold test coverage")


def run_phase(args, testing):
    rows = [run_one(args, seed, testing) for seed in args.seeds]
    key = "test" if testing else "validation"
    suffix = "" if len(rows) == 5 else "_seeds_" + "_".join(map(str, args.seeds))
    folder = run_directory(args)
    pd.DataFrame(rows).to_csv(folder / f"{key}{suffix}.csv", index=False)
    if len(rows) == 5:
        summary = summarize(rows)
        save_json(folder / f"{key}_summary.json", summary)
        print(key, summary, flush=True)
        return summary
