# Reproduction checks

Follow the [environment setup](../../README.md#start-from-a-fresh-clone).
Run from the inner `DRL-MIL` source directory.

```bash
python -m unittest discover -s tests -v
```

The tests use the bundled manifests, generated Excel metadata, synthetic
images and temporary bags. No model downloads or private patient files are
required. The suite checks tissue filtering and crop normalization, patient
isolation, the new stratified and original slide folds, TCIA exceptions,
negative-logit CBAS targets, gradient paths, GFU and inference equations,
all four backbones and feature widths, parameter-matched controls, optimizer
settings, evaluation statistics and a training/restore/test cycle.

After [obtaining the weights](../feature_extraction/README.md), exercise the
actual extraction CLIs with temporary RGB patches.

```bash
python tests/smoke_features.py --resnet-checkpoint feature_extraction/Checkpoint/bt_rn50_ep200.torch --device cpu
python tests/smoke_features.py --gigapath-dir feature_extraction/gigapath --device cpu
```

## Checks on the revised implementation

- Twelve unit and integration tests passed on Windows with Python 3.12, CPU
  PyTorch 2.6.0, torchvision 0.21.0 and the constrained dependencies. The
  reference environment passed `pip check`.
- The official BRACS workbook matched the bundled official partition. All 30
  patient-level fold CSVs regenerated from the actual workbook and CPTAC
  manifest matched the checked-in files. Both slide protocols were also
  regenerated and checked against their respective files.
- One real BRACS WSI and one CPTAC WSI yielded 356 and 197 accepted patches.
  Two patches from each were passed through both real encoders, producing
  finite `[2,2048]` BT and `[2,1536]` PG bags. The downloaded Lunit checkpoint
  matched the local file byte for byte by SHA-256. A local, previously obtained
  Prov-GigaPath checkpoint was used.
- A one-epoch CPU check used all 395 training, 65 validation and 87 test slides
  of the official BRACS partition, with existing PG bags, seed 0 and the full
  dual-stream ABMIL model. It exercised selection, checkpoint restoration and
  slide-level prediction. Five-fold analysis and validation-only beta selection
  were exercised separately with small synthetic bags.
- Registered parameter counts and the supported-operator FLOP estimates were
  checked against archived profiles for the four models, two feature widths,
  two class counts and both single and dual streams. Timings were not reproduced.
- These checks establish implementation behavior. They do not establish the
  provenance of historic feature banks, reproduce reported classification
  scores, or replace full-cohort training. See [protocol notes](../PROTOCOL.md).
