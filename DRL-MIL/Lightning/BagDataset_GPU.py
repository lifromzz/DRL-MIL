"""Read one offline feature bag at a time. Missing slides must never silently disappear."""

import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from Config.base import fold_for


def read_split(args, seed, part):
    fold = fold_for(args.protocol, seed)
    path = args.split_dir / f"fold{fold}_{part}.csv"
    frame = pd.read_csv(path, dtype={"path": str, "patient_id": str})
    if frame.empty or frame.path.isna().any() or frame.path.duplicated().any():
        raise ValueError(f"Expected unique, nonempty slide IDs in {path}")
    if frame.STAS.isna().any() or not frame.STAS.isin(range(args.nclass)).all():
        raise ValueError(f"Unexpected class labels in {path}")
    if args.protocol.endswith("-patient") and (
            "patient_id" not in frame or frame.patient_id.isna().any()):
        raise ValueError(f"Missing patient IDs in {path}")
    return frame


def partitions(args, seed, include_test):
    parts = ("train", "val", "test") if include_test else ("train", "val")
    frames = {part: read_split(args, seed, part) for part in parts}
    for key in (["path", "patient_id"] if args.protocol.endswith("-patient") else ["path"]):
        seen = set()
        for part, frame in frames.items():
            values = set(frame[key])
            if values & seen:
                raise ValueError(f"{key} overlap in {args.protocol} seed {seed}, {part}")
            seen.update(values)
    return frames


class Bags(Dataset):
    def __init__(self, frame, directory, dimension):
        self.rows = list(zip(frame.path, frame.STAS))
        self.files = []
        self.dimension = dimension
        record = Path(directory) / "encoder.json"
        if record.is_file():
            meta = json.loads(record.read_text(encoding="utf-8"))
            expected = "prov-gigapath" if dimension == 1536 else "bt_rn50_ep200"
            if (meta.get("encoder"), meta.get("dimension"), meta.get("serialization"),
                    meta.get("transform")) != (expected, dimension, "tensor", "256-center224-imagenet"):
                raise ValueError(f"Incompatible feature bank: {directory}")
        for name, _ in self.rows:
            if not name.strip() or Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError(f"Expected a bare slide name: {name}")
            base = Path(directory) / name
            path = Path(str(base) + ".pt")
            if not path.exists():
                path = Path(str(base) + ".h5")
            if not path.is_file():
                raise FileNotFoundError(f"Missing feature bag for {name} under {directory}")
            self.files.append(path)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        if path.suffix == ".h5":
            import h5py
            with h5py.File(path, "r") as stream:
                bag = torch.from_numpy(stream["features"][:])
        else:
            bag = torch.load(path, map_location="cpu", weights_only=True)
        if not (isinstance(bag, torch.Tensor) and bag.ndim == 2 and
                bag.shape[0] > 0 and bag.shape[1] == self.dimension and bag.is_floating_point()):
            raise ValueError(f"Expected a floating [N,{self.dimension}] tensor in {path}")
        bag = bag.float()
        if not torch.isfinite(bag).all():
            raise ValueError(f"Non-finite features in {path}")
        name, label = self.rows[index]
        return bag, int(label), name


def loader(frame, args, training=False):
    return DataLoader(Bags(frame, args.features, args.input_dim), batch_size=1, shuffle=training)
