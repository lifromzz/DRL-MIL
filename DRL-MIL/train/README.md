# Training, selection and analysis

Run from the inner `DRL-MIL` directory after [installation](../../README.md#start-from-a-fresh-clone).
Each example takes one feature bank for a single dataset and encoder. Matching
files are `<slide_id>.pt` tensors with shape `[N,D]`. Legacy HDF5 bags with
dataset `features` are supported if `h5py` is installed. The loader checks shapes,
finiteness and missing files. For external bags without `encoder.json`, verify
the encoder and image transform yourself. A tensor width cannot identify its
pretraining method.

## Main protocol

Use `--protocol bracs-official`, `bracs-patient` or `cptac-patient` for the main
comparisons. Slide protocols are separate experiments. `--phase check` audits
partitions and loads each bag to check its contents. `--phase fit` reads only
training and validation data. `--phase test` loads the selected checkpoint.
With a fixed configuration, `--phase both` (default) fits all requested seeds
before testing. A single-seed run can use `--seeds 0`. The complete set is
`--seeds 0 1 2 3 4`.

```bash
python -m train.manage --model abmil --encoder pg --protocol cptac-patient --features outputs/CPTAC/pg --phase fit
python -m train.manage --model abmil --encoder pg --protocol cptac-patient --features outputs/CPTAC/pg --phase test
python -m train.manage --model transmil --encoder bt --protocol cptac-patient --features outputs/CPTAC/bt/stage4 --variant single
```

| Backbone | Bag width | Aggregation | Weight decay |
| --- | ---: | --- | ---: |
| `abmil` | D | One tanh attention head, hidden size D | 1e-5 |
| `ilra` | 512 | ILRAMIL, two gated blocks, rank 1, eight heads, LayerNorm, non-local pooling | 0 |
| `transmil` | 512 | Two Nyström layers, eight heads of width 64, 256 landmarks, six inverse iterations, dropout 0.1, PPEG | 1e-5 |
| `wikg` | 512 | Top 6 neighbors, bi-interaction, dropout 0.3, mean readout, LayerNorm | 1e-5 |

The table lists dual-stream widths. The vanilla single-stream ILRAMIL uses
256 dimensions as specified in the complexity section. Its parameter-matched
control retains the 512-dimensional encoder from the supplementary protocol.
D = 1536 for `pg` and 2048 for `bt`. WiKG uses every available node when a bag
has fewer than six instances. The historical WiKG registers three unused gate
layers. They count towards the supplementary parameter totals and receive no
gradients. The two branch encoders start with identical weights in distinct
parameter tensors, consistent with the earlier release.

The [GFU](../Models/attn.py) computes `a = sigmoid(W1 stopgrad(D) + b1)` and
`F = a * stopgrad(D) + (1-a) * (W2 G + b2)`. The [model and loss](../Lightning/Lightning_single_opti.py)
use two cross-entropies for Direct and fused Gated logits. CBAS applies the
Gated head to detached D, and the Direct head to raw G. Each cross-branch
target is the highest logit among incorrect classes. The total loss is
`IBC + beta * CBAS`. Only the Direct classification term updates the Direct
encoder. During regular evaluation the model averages the two softmax vectors
without executing the auxiliary paths.

## Selection and ablations

Use the same folds, seeds and feature bank for every candidate. The primary
metric is validation accuracy. The five-run beta sweep uses no test bags.

```bash
python -m train.manage --protocol bracs-patient --model abmil --encoder pg --features outputs/BRACS/pg --phase fit --select-beta --output outputs/sweep
```

Read `selected_beta` from `beta_selection.json`, fix that value and repeat for
the next hyperparameter if needed. Compare `validation_summary.json` files by
mean accuracy. Evaluate the final choice once with `--phase test --beta VALUE`
and the same `--output`. The first maximum wins ties. Explicit `--lr`, `--wd`,
`--metric` and `--epochs` override defaults. Use distinct output roots for
different cohorts or feature bank contents. A run directory contains the seed,
fold, training and validation CSV fingerprints, epoch history, selected model,
predictions and metrics. Checkpoint loading requires the same training and
validation partitions and settings. Patient IDs are used to check splits.
Metrics are computed over slide predictions.

| Experiment | CLI settings |
| --- | --- |
| Full model | `--variant full`, default shared Adam, β = 0.1 |
| Single-stream CE | `--variant single` |
| Dual basic | `--variant basic` for two independent heads and IBC |
| Dual + CBAS | `--variant cbas` for IBC and CBAS without GFU |
| Dual + GFU | `--variant gfu` for IBC with GFU |
| Only CBAS | `--variant cbas-only` for the unscaled auxiliary objective alone |
| Fusion alternatives | `--variant mean` for arithmetic mean of embeddings or `--variant direct-only` for unfused training and Direct inference |
| Supervision direction | `--direction d2g`, `g2d` or `both` |
| Adversarial target | `--target confuse-other`, `uniform` or `top1` (unconstrained cross-logit argmax) |
| Optimizers | `--dual-optim` puts Direct and Gated/GFU parameters in separate Adam optimizers sharing a loss and schedule |
| Training budget | `--encoder pg --epochs 50` or `--encoder pg --epochs 100` |

For the supplementary ViT patient-level component study, use
`--profile components` with `single`, `matched`, `basic`, `cbas`, `gfu`, `cosine` or
`full`. The cosine variant adds 0.1 times the squared cosine similarity
between the raw Direct and Gated embeddings to IBC. This profile uses 20 epochs and selects by validation macro-OvR AUC.
The matched control adds a residual two-layer GELU MLP after pooling. Its
hidden widths for BRACS*/CPTAC are 2308/2306, 13848/13846, 3377/3375 and
2694/2692 for ABMIL, ILRAMIL, TransMIL and WiKG respectively.

## CPTAC figures

Use `--profile figures` with the five CPTAC patient folds. The single-stream
reference uses 50 epochs and the dual variants use 20. All select the first
maximum validation macro-OvR AUC. The analysis includes test slides with
at least 20 patches. The following commands use ViT features for ABMIL.

```bash
python -m train.manage --protocol cptac-patient --model abmil --encoder pg --features outputs/CPTAC/pg --profile figures --variant single --phase fit
python -m train.manage --protocol cptac-patient --model abmil --encoder pg --features outputs/CPTAC/pg --profile figures --variant full --phase fit
python -m train.manage --protocol cptac-patient --model abmil --encoder pg --features outputs/CPTAC/pg --profile figures --variant gfu --phase fit
python -m train.manage --protocol cptac-patient --model abmil --encoder pg --features outputs/CPTAC/pg --profile figures --variant cbas-only --phase fit
python -m train.analyze --model abmil --encoder pg --features outputs/CPTAC/pg
```

Repeat with the other backbones and `--encoder bt --features outputs/CPTAC/bt/stage4`.
[Analysis](analyze.py) uses ABMIL attention, ILRAMIL pooling weights, the
last TransMIL CLS attention row excluding padding, or WiKG pre-readout node
norms. For each ratio from 0.1 to 0.5 in steps of 0.1, it takes `round(ratio*N)`
patches and reports overlap, added-patch accuracy and equal-size control
accuracy. Controls prioritize low combined standardized importance outside
the union and fill shortfalls from its complement. Empty added sets contribute
to overlap counts and are excluded from subset accuracy. The CSVs include
sample counts. The four similarity measures use the Direct, raw Gated and
fused representations. Statistics are averaged within folds and then equally
across the five folds. Results are under `outputs/runs/analysis`.

## Complexity measurements

The optional [benchmark](benchmark.py) needs CUDA, the two cohort banks for
one encoder, and fvcore. Run one model and variant at a time on an idle GPU.

```bash
python -m pip install -r train/requirements-benchmark.txt
python -m train.benchmark --model abmil --variant full --encoder pg --bracs-features outputs/BRACS/pg --cptac-features outputs/CPTAC/pg
```

Repeat with `--variant single` and the other models and banks. Each phase
launches in its own process. The benchmark uses seed 0, official BRACS and
the historical BRACS* and CPTAC slide fold 0, following the archived timing
protocol. It excludes bags with fewer than 20 patches. Each stage performs
20 warm-ups. Timed FP32 operations use one bag at a time with TF32 disabled
and CUDA synchronization before and after each bag. Training covers two
passes with Adam updates, inference covers five passes with averaged branch
probabilities for full DRL-MIL. Host loading and transfer occur outside timing.
The script caches the current partition on the host and subtracts the resident
GPU input and label allocation from peak allocated memory.

By default this measures a freshly initialized model. With `--use-checkpoint`
the inference process restores `seed0/best.pt` from the corresponding default
training run under `--runs`. Training checkpoint size includes Adam state.
The optional restored inference checkpoint has a separate size field.
FLOPs use 1,000 instances, count matrix and convolution multiply-adds as two
operations, and report unsupported operators separately. The output records
hardware, per-cohort measurements and equally weighted averages. Timings are
hardware dependent and exclude WSI preprocessing and feature extraction.
