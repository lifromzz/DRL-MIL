"""Extract frozen pathology Barlow Twins ResNet-50 features (Kang et al.)."""

import argparse
import hashlib
from pathlib import Path

import torch

from common import add_common_arguments, extract_slides, patch_transform
from resnet_backbone import Bottleneck_Baseline, ResNet_Baseline

BT_SHA256 = "1ecf2f0888b598708e912cab689e797db099ec48df07d3b0b1fac04bc767f899"
STAGE_KEYS = {"stage3": "l3", "stage4": "l4", "stage34": "l34"}


def load_encoder(checkpoint):
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != BT_SHA256:
        raise ValueError("Expected the official pathology BT file bt_rn50_ep200.torch. "
                         "Check the download and SHA-256 in feature_extraction/README.md.")
    model = ResNet_Baseline(Bottleneck_Baseline, [3, 4, 6, 3])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, batch_size=128)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage", choices=list(STAGE_KEYS), default="stage4",
                        help="Use stage4 for the paper. Other stages are exploratory.")
    parser.add_argument("--output-format", choices=["legacy", "tensor"], default="tensor")
    args = parser.parse_args()
    model = load_encoder(args.checkpoint)

    def select_features(outputs):
        l3, l4 = outputs
        if args.stage == "stage3":
            return l3
        if args.stage == "stage4":
            return l4
        return torch.cat([l3, l4], dim=1)

    extract_slides(model, patch_transform(), args, Path(args.repre_dir) / args.stage,
                   select_features, dict_key=STAGE_KEYS[args.stage] if args.output_format == "legacy" else None,
                   dimension={"stage3": 1024, "stage4": 2048, "stage34": 3072}[args.stage])


if __name__ == "__main__":
    main()
