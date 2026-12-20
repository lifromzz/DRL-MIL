"""Shared patch loading and per-slide feature serialization."""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision import transforms

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def patch_transform():
    return transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class PatchDataset(Dataset):
    def __init__(self, slide_dir, transform):
        self.paths = sorted(
            path for path in Path(slide_dir).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            if image.size != (256, 256):
                raise ValueError(f"Expected a 256x256 patch: {self.paths[index]}")
            return self.transform(image.convert("RGB"))


def add_common_arguments(parser, batch_size):
    parser.add_argument("--data_dir", required=True, help="Root containing one patch folder per slide")
    parser.add_argument("--repre_dir", required=True, help="Output feature directory")
    parser.add_argument("--bs", type=int, default=batch_size)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def extract_slides(encoder, transform, args, output_dir, select_features, *, dimension, dict_key=None):
    if args.bs < 1 or args.num_workers < 0:
        raise ValueError("bs must be positive and num_workers must be nonnegative")
    slides = sorted(path for path in Path(args.data_dir).iterdir() if path.is_dir())
    if not slides:
        raise ValueError("No slide subdirectories found in data_dir")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {"encoder": "prov-gigapath" if dimension == 1536 else "bt_rn50_ep200",
                "transform": "256-center224-imagenet", "dimension": dimension,
                "serialization": dict_key or "tensor"}
    record = output_dir / "encoder.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Encoder settings changed. Use a fresh output directory.")
    elif any(output_dir.glob("*.pt")):
        raise ValueError("Unversioned feature bags found. Use a fresh output directory.")
    else:
        record.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    device = torch.device(args.device)
    encoder.to(device).eval().requires_grad_(False)
    with torch.inference_mode():
        for slide in tqdm(slides, desc="Slides"):
            destination = output_dir / (slide.name + ".pt")
            dataset = PatchDataset(slide, transform)
            manifest = output_dir / (slide.name + ".patches.json")
            names = [p.name for p in dataset.paths]
            if destination.exists():
                if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")) != names:
                    raise ValueError(f"Patch list mismatch for {destination}. Use a fresh output directory.")
                continue
            if not len(dataset):
                tqdm.write(f"Skipping empty slide folder: {slide.name}")
                continue
            loader = DataLoader(dataset, batch_size=args.bs, shuffle=False,
                                num_workers=args.num_workers, pin_memory=device.type == "cuda")
            batches = []
            for images in loader:
                features = select_features(encoder(images.to(device, non_blocking=True)))
                if features.shape != (images.shape[0], dimension) or not torch.isfinite(features).all():
                    raise RuntimeError("Unexpected output shape or non-finite patch features")
                batches.append(features.cpu())
            features = torch.cat(batches, dim=0)
            payload = {dict_key: features} if dict_key else features
            # The sidecar records row order without changing the original .pt format.
            manifest.write_text(json.dumps(names, indent=2), encoding="utf-8")
            temporary = destination.with_suffix(".pt.tmp")
            torch.save(payload, temporary)
            temporary.replace(destination)


def identity(features):
    return features
