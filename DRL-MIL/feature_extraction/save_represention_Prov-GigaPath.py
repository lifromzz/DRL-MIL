"""Extract 1536-dimensional instance features with the Prov-GigaPath tile encoder."""

import argparse
import json
from pathlib import Path

import timm

from common import add_common_arguments, extract_slides, identity, patch_transform


def load_encoder(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    with (checkpoint_dir / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    if config["architecture"] != "vit_giant_patch14_dinov2" or config["model_args"].get("embed_dim") != 1536:
        raise ValueError("Expected the official Prov-GigaPath tile encoder configuration")
    return timm.create_model(
        model_name=config["architecture"],
        pretrained=False,
        checkpoint_path=str(checkpoint_dir / "pytorch_model.bin"),
        **config["model_args"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, batch_size=64)
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="Directory containing official config.json and pytorch_model.bin")
    args = parser.parse_args()
    model = load_encoder(args.checkpoint_dir)
    extract_slides(model, patch_transform(), args, args.repre_dir, identity, dimension=1536)


if __name__ == "__main__":
    main()
