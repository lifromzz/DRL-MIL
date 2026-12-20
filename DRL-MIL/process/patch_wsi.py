"""Segment tissue and export non-overlapping RGB patches at 2 microns/pixel."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import openslide
from PIL import Image

MPP = 2.0
SIZE = 256


def read_5x(slide, mpp=None):
    """Read in strips to bound the working set for slides without a 5x level."""
    if mpp is None:
        try:
            mpp = [float(slide.properties["openslide.mpp-" + axis]) for axis in "xy"]
        except (KeyError, ValueError) as error:
            raise ValueError("Missing MPP metadata. Supply verified --mpp X Y.") from error
    if not all(math.isfinite(v) and 0 < v <= MPP for v in mpp):
        raise ValueError("Expected native MPP between 0 (exclusive) and 2.0.")
    sx, sy = (MPP / v for v in mpp)
    width, height = slide.dimensions
    w, h = int(width / sx), int(height / sy)
    if min(w, h) < SIZE:
        raise ValueError("Slide is smaller than one full 5x patch")
    level = slide.get_best_level_for_downsample(min(sx, sy))
    ds = slide.level_downsamples[level]
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    block = max(1, int(2048 * ds / max(sx, sy)))
    for y in range(0, h, block):
        for x in range(0, w, block):
            dx, dy = min(block, w - x), min(block, h - y)
            region = slide.read_region((round(x * sx), round(y * sy)), level,
                                       (round(dx * sx / ds), round(dy * sy / ds)))
            tile = Image.new("RGB", region.size, "white")
            tile.paste(region, mask=region.getchannel("A"))
            rgb[y:y+dy, x:x+dx] = cv2.resize(np.asarray(tile), (dx, dy),
                                             interpolation=cv2.INTER_AREA)
    return rgb, list(mpp), level


def tissue_mask(rgb):
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    smooth = cv2.medianBlur(saturation, 7)
    _, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask.fill(0)
    for contour in contours:
        if cv2.contourArea(contour) >= 500:
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    return mask


def coordinates(mask):
    height, width = mask.shape
    for y in range(0, height - SIZE + 1, SIZE):
        for x in range(0, width - SIZE + 1, SIZE):
            if np.count_nonzero(mask[y:y+SIZE, x:x+SIZE]) > 0.8 * SIZE * SIZE:
                yield x, y


def export(path, output, mpp):
    dest = output / path.stem
    if dest.exists():
        raise FileExistsError(f"Use a new output directory or remove the old patch set: {dest}")
    with openslide.OpenSlide(str(path)) as slide:
        rgb, native, level = read_5x(slide, mpp)
    mask = tissue_mask(rgb)
    count = 0
    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp) / path.stem
        folder.mkdir()
        for x, y in coordinates(mask):
            Image.fromarray(rgb[y:y+SIZE, x:x+SIZE]).save(folder / f"y{y:08d}_x{x:08d}.png")
            count += 1
        if not count:
            raise ValueError(f"No patches passed the >80% tissue threshold: {path.name}")
        info = dict(native_mpp=native, level=level, target_mpp=MPP, size=SIZE,
                    stride=SIZE, count=count, width=rgb.shape[1], height=rgb.shape[0])
        (folder / "patches.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        folder.rename(dest)
    print(f"{path.stem}: {count} patches", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One WSI or a directory of WSIs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mpp", type=float, nargs=2, metavar=("X", "Y"),
                        help="Override native level-0 microns/pixel for every input")
    args = parser.parse_args()
    suffixes = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn"}
    paths = ([args.input] if args.input.is_file() else sorted(
        p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() in suffixes))
    if not paths or len({p.stem.casefold() for p in paths}) != len(paths):
        parser.error("Expected at least one WSI and unique slide names")
    args.output.mkdir(exist_ok=True, parents=True)
    for path in paths:
        export(path, args.output, args.mpp)


if __name__ == "__main__":
    main()
