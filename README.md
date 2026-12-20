# DRL-MIL: Reformulating Single-Stream MIL as Cross-Branch Adversarial Dual-Stream Learning for Improved WSI Classification

DRL-MIL trains two independent MIL encoders on the same slide. The Direct branch
predicts from its own embedding. The Gated branch uses a Gated Fusion Unit (GFU)
to combine its embedding with a detached Direct embedding. At inference, the
slide probability is the mean of the two branch softmax distributions.

This repository implements the revised manuscript protocol for ABMIL, ILRAMIL,
TransMIL and WiKG. See [protocol notes](DRL-MIL/PROTOCOL.md) for differences
between the written protocol and historical artifacts, including CPTAC subtype
counts and feature-bank sizes. The implementation is intended for new runs.
Historical scores have not been regenerated with this revision.

## Start from a fresh clone

Use Python 3.12. From the directory in which you want to clone the project, run

```bash
git clone https://github.com/lifromzz/DRL-MIL.git
cd DRL-MIL/DRL-MIL
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1`
in Windows PowerShell. Keep the inner `DRL-MIL` source directory as your working
directory for every command below. For the tested Windows CPU setup, run

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-preprocessing.txt -r process/requirements.txt -r process/requirements-wsi.txt -r feature_extraction/requirements.txt -r train/requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

For CUDA 12.4, replace `cpu` with `cu124` in the wheel index. For other platforms
see [PyTorch installation options](https://pytorch.org/get-started/previous-versions/).
The [constraints](DRL-MIL/constraints-preprocessing.txt) capture key tested versions.
If your platform lacks an OpenSlide binary wheel, install the native OpenSlide
library and the Python binding separately. The unit tests use generated inputs
and public split files. [Real encoder checks](DRL-MIL/tests/README.md) require weights.

## 1. Choose a data partition

All split files are included in [data](DRL-MIL/data). The training CLI selects
the corresponding CSVs automatically. The main DRL-MIL comparisons use the first
three rows. Use each encoder and its matching feature directory separately.

| CLI protocol | CSV directory | Evaluation |
| --- | --- | --- |
| `bracs-official` | `BRACS` | Fixed 395/65/87 train/validation/test slides, five seeds |
| `bracs-patient` | `BRACS_patient` | BRACS*, 189 patients, five patient-disjoint folds |
| `cptac-patient` | `cptac_lung_patient` | CPTAC, 441 cases, five patient-disjoint folds |
| `bracs-slide` | `BRACS_slide` | BRACS*, 547 slides, five stratified slide folds |
| `cptac-slide` | `cptac_lung_slide` | CPTAC, 2,136 slides, five stratified slide folds |

The split seed is 42. Model seeds are 0, 1, 2, 3 and 4. Each non-official run
uses the fold with its seed number. Both outer and inner splits are stratified
at the selected unit, giving approximately 64%/16%/20%. Only patient protocols
guarantee patient isolation. The original slide folds are available through
`bracs-slide-legacy` and `cptac-slide-legacy`.

To regenerate partitions in a separate folder, use the supplied manifests.
Only the last command needs the official [BRACS workbook](https://www.bracs.icar.cnr.it/download/).

```bash
python process/create_kflod.py --input-csv process/metadata/BRACS.csv --output-dir outputs/splits/BRACS_slide
python process/create_kflod.py --input-csv process/metadata/cptac_lung.csv --output-dir outputs/splits/cptac_lung_slide
python process/create_patient_split.py --dataset cptac --cptac-csv process/metadata/cptac_lung.csv --output-root outputs/splits
python process/create_patient_split.py --dataset bracs --bracs-xlsx inputs/BRACS.xlsx --output-root outputs/splits
```

See [grouping rules, identifiers and legacy splits](DRL-MIL/process/README.md).
Use `--split-dir outputs/splits/BRACS_slide` or the corresponding directory to
train on regenerated files. Checking the bundled folds requires no workbook.

## 2. Prepare patches and extract frozen features

Obtain WSIs from the dataset providers. The following example assumes all
BRACS slides are under `inputs/BRACS`, with the same base names as the CSVs.
[Download the encoder weights](DRL-MIL/feature_extraction/README.md) first.
Use separate slide and feature directories for each cohort.

```bash
python process/patch_wsi.py --input inputs/BRACS --output outputs/BRACS/patches
python feature_extraction/save_represention.py --data_dir outputs/BRACS/patches --repre_dir outputs/BRACS/bt --checkpoint feature_extraction/Checkpoint/bt_rn50_ep200.torch --bs 1 --num_workers 0
python feature_extraction/save_represention_Prov-GigaPath.py --data_dir outputs/BRACS/patches --repre_dir outputs/BRACS/pg --checkpoint-dir feature_extraction/gigapath --bs 1 --num_workers 0
```

[WSI preprocessing](DRL-MIL/process/patch_wsi.py) uses 5× (2.0 µm/pixel), Otsu
tissue segmentation and non-overlapping 256 × 256 patches with more than 80%
tissue. Both encoders use a 224 × 224 center crop and ImageNet normalization.
Each bag is a CPU tensor `[N,D]` stored as `<slide_id>.pt`. The matching
`.patches.json` records row order. The encoder batch size is independent of the
MIL training batch size of one slide.

| Encoder | Weights | D | Example feature directory |
| --- | --- | ---: | --- |
| `pg` | [Prov-GigaPath tile encoder](https://huggingface.co/prov-gigapath/prov-gigapath) | 1536 | `outputs/BRACS/pg` |
| `bt` | [Pathology Barlow Twins ResNet-50](https://github.com/lunit-io/benchmark-ssl-pathology/releases/tag/pretrained-weights) | 2048 | `outputs/BRACS/bt/stage4` |

The repository contains no WSIs, feature bags or pretrained weights. Access to
Prov-GigaPath is managed by its provider. See [encoder references](DRL-MIL/feature_extraction/references.bib).

## 3. Train and evaluate

Check the chosen feature bank and partitions before training. These examples
use the fixed paper hyperparameters. Use `--device cpu` to force CPU execution.
The default selects CUDA when available.

```bash
python -m train.manage --protocol bracs-patient --model abmil --encoder pg --features outputs/BRACS/pg --phase check
python -m train.manage --protocol bracs-patient --model abmil --encoder pg --features outputs/BRACS/pg
python -m train.manage --protocol bracs-official --model ilra --encoder bt --features outputs/BRACS/bt/stage4
```

Choose `--model abmil`, `ilra`, `transmil` or `wikg`. The default trains full
DRL-MIL for 50 epochs with Adam, learning rate 1e-4, cosine annealing to 5e-6,
weight decay 1e-5 (zero for ILRAMIL), and β = 0.1. The two encoders, classifiers
and GFU use one optimizer. Training uses one bag per step and shuffles only the
training partition. The best checkpoint maximizes validation accuracy. The first
epoch wins a tie. The test phase restores that checkpoint for each run.

For hyperparameter selection, run `--phase fit --select-beta`. This fits β in
{0.1, 0.3, 0.5, 0.7} and writes `beta_selection.json` using mean validation
accuracy across the five runs. With the winning value fixed, rerun the same
command with `--phase test --beta VALUE` in place of `--phase fit --select-beta`.
Keep the other settings and feature bank unchanged. Use a new `--output` for
retraining. Existing checkpoints are protected against accidental overwrite.

Results under `outputs/runs` include validation histories, selected weights,
per-slide probabilities, and per-run scores. Five-run summaries report the
mean, sample SD and two-sided Student-t 95% CI for overall accuracy, macro-OvR
AUC, macro-F1 and multiclass MCC, all in percentage points.

See [the experiment guide](DRL-MIL/train/README.md) for baselines, ablations,
20-epoch figure analysis, training budgets and [complexity measurements](DRL-MIL/train/README.md#complexity-measurements). The
[validation record](DRL-MIL/tests/README.md) describes what has been tested.

## License and contact

This project is intended for academic research purposes only. Please contact
the authors for commercial licensing. Refer to the original model providers
for pretrained model terms. For questions or issues, open a GitHub issue or
contact the authors.
