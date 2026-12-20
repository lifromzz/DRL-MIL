# Frozen patch encoders

Use the [installation commands](../../README.md#start-from-a-fresh-clone) and run
from the inner `DRL-MIL` folder. Segment the slides once with
[patch_wsi.py](../process/patch_wsi.py). Both encoders must see the same 256 × 256
RGB patches in `<patch-root>/<slide_id>/<patch>.png`. Each slide ID must match
the `path` field in the CSV. Patch names are sorted lexicographically.

Each encoder is frozen in evaluation and inference mode. The common transform
takes the central 224 × 224 crop, converts RGB to [0,1], and normalizes using
mean (0.485, 0.456, 0.406) and SD (0.229, 0.224, 0.225). Images with other
dimensions are rejected. There is no slide encoder or fine-tuning stage.

## Pathology Barlow Twins ResNet-50

Use `bt_rn50_ep200.torch` from the [official Lunit release](https://github.com/lunit-io/benchmark-ssl-pathology/releases/tag/pretrained-weights).
Download the file into the ignored checkpoint folder and verify its hash with

```bash
python -c "from pathlib import Path; from torch.hub import download_url_to_file; Path('feature_extraction/Checkpoint').mkdir(parents=True, exist_ok=True); download_url_to_file('https://github.com/lunit-io/benchmark-ssl-pathology/releases/download/pretrained-weights/bt_rn50_ep200.torch', 'feature_extraction/Checkpoint/bt_rn50_ep200.torch', hash_prefix='1ecf2f0888b598708e912cab689e797db099ec48df07d3b0b1fac04bc767f899')"
python feature_extraction/save_represention.py --data_dir outputs/BRACS/patches --repre_dir outputs/BRACS/bt --checkpoint feature_extraction/Checkpoint/bt_rn50_ep200.torch --bs 1 --num_workers 0
```

The loader checks the full SHA-256 and strictly loads the ResNet-50 trunk.
The paper uses global average pooling after layer 4 and plain `[N,2048]` tensors
in `outputs/BRACS/bt/stage4`. `--stage stage3`, `--stage stage34` and
`--output-format legacy` are exploratory compatibility options. The historical
ImageNet ResNet-50 checkpoint is incompatible with the BT protocol.

Cite Kang et al., [Benchmarking Self-Supervised Learning on Diverse Pathology
Datasets](https://github.com/lunit-io/benchmark-ssl-pathology), CVPR 2023, and
Zbontar et al., [Barlow Twins](https://proceedings.mlr.press/v139/zbontar21a.html), ICML 2021.

## Prov-GigaPath tile encoder

Request access to the [official model](https://huggingface.co/prov-gigapath/prov-gigapath).
Log in with a read token after approval. Skip the login command if already
authenticated. Download the matching configuration and tile weights together.

```bash
python -c "from huggingface_hub import login; login()"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='prov-gigapath/prov-gigapath', allow_patterns=['config.json','pytorch_model.bin'], local_dir='feature_extraction/gigapath')"
python feature_extraction/save_represention_Prov-GigaPath.py --data_dir outputs/BRACS/patches --repre_dir outputs/BRACS/pg --checkpoint-dir feature_extraction/gigapath --bs 1 --num_workers 0
```

The tile checkpoint is about 4.54 GB. The script loads it locally using timm.
The resulting `[N,1536]` tensors are written directly to `outputs/BRACS/pg`.
Cite Xu et al., [A whole-slide foundation model for digital pathology from
real-world data](https://doi.org/10.1038/s41586-024-07441-w), Nature 2024.
See also the [official implementation](https://github.com/prov-gigapath/prov-gigapath)
and [BibTeX entries](references.bib).

## Check output and resume

Each bank has an `encoder.json` record, a `.pt` tensor per slide, and a matching
`.patches.json` for the ordered patch names. Existing tensors are skipped when
the settings and filenames match. Use a new directory if image contents or
model files change. A filename check cannot detect changes within images.
Do not reuse older ImageNet feature files. Empty slide folders are skipped at
extraction and missing bags raise an error in training. Increase `--bs` and
`--num_workers` as memory allows. The [encoder smoke tests](../tests/README.md)
use two temporary patches and no cohort data.
