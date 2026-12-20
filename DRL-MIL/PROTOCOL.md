# Protocol and historical artifacts

This revision follows the revised DRL-MIL method and supplementary algorithms.
It changes the executable protocol. Re-running it can produce different scores
from historical runs. The [previous release](https://github.com/lifromzz/DRL-MIL/tree/c9e8caabbc4d2701bd5beb43254508b09fee6058)
remains available for comparison.

## Data checks

- Official BRACS membership agrees with the workbook's `Set` column for all
  547 slides. One patient has slides in both official training and validation.
  The separately generated patient folds have no within-fold patient overlap.
- For CPTAC, the slide labels, source collection directories and available
  [TCIA metadata](https://pathdb.cancerimagingarchive.net/system/files/collectionmetadata/202407/cptac_metadata_07-09-2024.csv)
  support the counts below. The revised main text and Table 1 appear to reverse
  the LUAD and LUSC counts. The same column-order issue affects the supplementary
  patient counts. The original slide labels are retained.

| CPTAC slide partition | Normal (0) | LUAD (1) | LUSC/LSCC (2) | Total |
| --- | ---: | ---: | ---: | ---: |
| Stratified fold 0 train | 489 | 437 | 441 | 1367 |
| Validation | 122 | 109 | 110 | 341 |
| Test | 153 | 137 | 138 | 428 |
| Full cohort | 764 | 683 | 689 | 2136 |

These are slide counts. Patient-level folds have different slide totals.
There are 230 LUAD and 211 LUSC cases. Counts of patients with a given slide
label can overlap across labels, particularly for adjacent normal tissue.
The case labels used for stratification are mutually exclusive.

## Reproducibility limits

- The historical outer slide folds used ordinary KFold. The new stratified
  slide folds are a reconstruction of the written protocol with seed 42.
  The original folds are preserved separately. The bundled patient partitions
  and official split retain their historical membership.
- The revised pipeline uses a shared 5× patch grid and center crop for both
  encoders. The historical feature inventory contained 2,109,302 rows in each
  BRACS bank, and 5,433,958 PG versus 1,256,159 BT rows for CPTAC. These differ
  from the approximate patch counts in the paper. CPTAC had 2,135 PG and
  2,120 BT bags with at least 20 rows. Tensor sizes alone cannot establish
  extraction magnification, normalization or checkpoint provenance. Regenerate
  both banks from the same patches for a controlled comparison.
- The original public training path used validation AUC, allowed a zero-masked
  true logit to win CBAS, and passed Direct features into the Gated classifier
  without detaching. The revised path uses validation accuracy for the main
  protocol, masks the true logit with negative infinity and applies stop-gradient
  as specified by Algorithm 1.
- Archived 20-epoch configurations used learning rates 1e-5 for TransMIL and
  2e-4 for WiKG. The revised training tables specify 1e-4 for all four backbones.
  The CLI defaults follow those tables. Historical checkpoints and scores are
  not interchangeable with new protocol runs.
- The archived timing log associated with the matching aggregate timings lists
  an NVIDIA GeForce RTX 4090 and Xeon Platinum 8470Q. The manuscript specifies
  an L20 and Xeon Platinum 8457C. Confirm the hardware provenance before
  attributing the published measurements to a device. New benchmark runs
  record the actual GPU and processor reported by the host.
- Several captions describe shorter per-fold reruns. The standard profiles do
  not silently substitute shortened budgets. Use explicit `--epochs`, `--seeds`
  and a separate output root for an identified rerun. The captions alone do
  not identify every affected run.
- The implementation covers DRL-MIL, its four corresponding single-stream
  backbones, and the [listed ablations and figure analyses](train/README.md).
  External comparison methods and PseMix/RankMix training pipelines are outside
  this release. No claim is made that this code regenerates every table entry.
