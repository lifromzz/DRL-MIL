"""Profile one backbone on fold 0. Each timed phase runs in a fresh process."""

import argparse
import io
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from Config.base import BACKBONES, DIMENSIONS, ROOT, run_directory, seed_run
from Config.train_args import get_args
from Lightning.BagDataset_GPU import Bags, read_split
from Lightning.Lightning_single_opti import MIL
from train.train_test import save_json

MIB = 2 ** 20
COHORTS = ("bracs-official", "bracs-slide-legacy", "cptac-slide-legacy")


def estimate(model, args):
    from fvcore.nn import FlopCountAnalysis
    model.eval()
    with torch.no_grad():
        x = torch.zeros(1000, args.input_dim, device=args.device)
        analysis = FlopCountAnalysis(model, (x,)).unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False).tracer_warnings("none")
        ops = dict(analysis.by_operator())
        matrix = {"linear", "matmul", "bmm", "einsum", "conv", "addmm", "mm"}
        count = analysis.total() + sum(v for k, v in ops.items() if k in matrix)
    return dict(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                flops_at_1000=float(count), unsupported_ops=dict(analysis.unsupported_ops()))


def configure(opts, protocol):
    features = opts.cptac_features if protocol.startswith("cptac") else opts.bracs_features
    return get_args(["--protocol", protocol, "--model", opts.model, "--encoder", opts.encoder,
                     "--features", str(features), "--variant", opts.variant, "--device", "cuda",
                     "--output", str(opts.runs)])


def step(model, optimizer, x, y):
    if optimizer is None:
        with torch.no_grad():
            return model(x)["probs"]
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.detach()


def measure(opts):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_run(0)
    args = configure(opts, opts.cohort)
    model = MIL(args).float().cuda()
    info = estimate(model, args)
    training = opts.worker == "train"
    model.train(training)
    optimizer = model.optimizers()[0][0] if training else None
    if not training and opts.use_checkpoint:
        path = run_directory(args) / "seed0/best.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        info["checkpoint_mib"] = path.stat().st_size / MIB
    frame = read_split(args, 0, opts.worker)
    dataset = Bags(frame, args.features, args.input_dim)
    bags = []
    for x, y, _ in dataset:
        if len(x) >= 20:
            bags.append((x, torch.tensor([y])))
    if not bags:
        raise ValueError("No eligible bags")
    order = sorted(range(len(bags)), key=lambda i: len(bags[i][0]))
    for j in np.linspace(0, len(bags) - 1, 20, dtype=int):
        x, y = bags[order[j]]
        step(model, optimizer, x.cuda(), y.cuda())
    torch.cuda.synchronize()
    times, peaks = [], []
    repeats = 2 if training else 5
    for rep in range(repeats):
        indices = np.random.RandomState(rep).permutation(len(bags)) if training else range(len(bags))
        for i in indices:
            x, y = bags[i]
            before = torch.cuda.memory_allocated()
            gpu_x, gpu_y = x.cuda(), y.cuda()
            cache = torch.cuda.memory_allocated() - before
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = step(model, optimizer, gpu_x, gpu_y)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            peaks.append((torch.cuda.max_memory_allocated() - cache) / MIB)
            del result, gpu_x, gpu_y
    grad = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None)
    if training:
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, buffer)
        info["training_checkpoint_mib"] = buffer.tell() / MIB
    info.update(phase=opts.worker, protocol=opts.cohort, model=opts.model, encoder=opts.encoder,
                variant=opts.variant, fold=0, seed=0, precision="FP32", tf32=False,
                gpu=torch.cuda.get_device_name(0), cpu=platform.processor(), torch=str(torch.__version__),
                warmup=20, repeats=repeats, bags=len(bags), excluded=len(frame) - len(bags),
                seconds_per_pass=sum(times) / repeats, ms_per_bag=1000 * np.mean(times),
                peak_mib=max(peaks), gradient_mib=grad / MIB, restored=bool(opts.use_checkpoint and not training))
    save_json(opts.destination / f"{opts.cohort}_{opts.worker}.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=BACKBONES)
    parser.add_argument("--encoder", required=True, choices=DIMENSIONS)
    parser.add_argument("--variant", required=True, choices=("single", "full"))
    parser.add_argument("--bracs-features", type=Path, required=True)
    parser.add_argument("--cptac-features", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/runs")
    parser.add_argument("--use-checkpoint", action="store_true", help="Load seed-0 weights for inference")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/benchmark")
    parser.add_argument("--worker", choices=("train", "test"), help=argparse.SUPPRESS)
    parser.add_argument("--cohort", choices=COHORTS, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for synchronized latency and GPU memory measurements")
    opts.destination = opts.output / opts.model / opts.encoder / opts.variant
    opts.destination.mkdir(parents=True, exist_ok=True)
    if opts.worker:
        return measure(opts)
    import json
    rows = []
    for protocol in COHORTS:
        for phase in ("train", "test"):
            subprocess.run([sys.executable, "-m", "train.benchmark", *sys.argv[1:],
                            "--worker", phase, "--cohort", protocol], check=True)
            rows.append(json.loads((opts.destination / f"{protocol}_{phase}.json").read_text()))
    df = pd.DataFrame(rows)
    df.to_csv(opts.destination / "measurements.csv", index=False)
    df.groupby("phase").mean(numeric_only=True).to_csv(opts.destination / "three_cohort_means.csv")


if __name__ == "__main__":
    main()
