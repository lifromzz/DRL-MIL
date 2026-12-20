# WSI preprocessing and five-fold partitions

## From WSI to RGB patches

Run from the inner `DRL-MIL` directory after the [environment setup](../../README.md#start-from-a-fresh-clone).

```bash
python process/patch_wsi.py --input inputs/BRACS --output outputs/BRACS/patches
```

The input can be one OpenSlide-readable WSI or a directory searched recursively
for SVS, TIFF, NDPI, MRXS and SCN files. Use unique slide stems matching the
manifest. The script reads native X/Y microns per pixel, selects an appropriate
pyramid level and resamples to 2.0 microns/pixel (5x). The level index varies
between scanners. If metadata are missing, pass verified native resolutions
with `--mpp X Y` for that slide. An override applies to every input in the call.

1. Convert the 5x RGB field to HSV. Smooth saturation with a 7 x 7 median filter.
2. Apply Otsu thresholding, then closing with a 20 x 20 rectangular kernel.
3. Fill external contours of area at least 500 pixels.
4. Scan full 256 x 256 windows on a 256-pixel grid, starting at the top left.
   Retain windows with strictly more than 80% tissue. Discard partial edges.

The output contains a subfolder per slide, lossless PNGs named by 5x coordinates
and a JSON record of the resolution and patch count. Reading uses bounded tiles.
The 5x image and segmentation arrays must fit into host memory. Use a fresh
destination to avoid mixing patch sets. Existing slide directories and slides
with no valid patches raise errors. Use both [encoders](../feature_extraction/README.md)
on the same output.

## Which split is which?

| Script | Unit | Outer test fold | Inner validation split |
| --- | --- | --- | --- |
| `create_patient_split.py` | Patient, then all slides | Five stratified case folds | Stratified by case label |
| `create_kflod.py` | Slide | Five stratified slide folds | Stratified by STAS |
| `create_kflod.py --legacy` | Slide | Original unstratified KFold | Stratified by STAS |

All use split seed 42. The new slide protocol takes the integer floor of 20%
of the remaining slides for validation, yielding 1,367/341/428 on CPTAC fold 0.
The legacy mode retains the original upward rounding. All five folds together
test each splitting unit once. Only the patient protocols enforce within-fold
patient isolation. The fixed official BRACS partition is supplied separately
in `data/BRACS` and uses the same fold 0 with five model seeds.

## Inputs and label conventions

- Slide-level CSV: columns `path,STAS`; ready-to-use ordered manifests are
  provided in [metadata/](metadata/README.md). `path` is a unique slide identifier,
  without the feature file's `.pt` suffix. Preserve the input row order to
  reproduce historical slide splits. Additional columns are retained.
- BRACS patient metadata: the official `BRACS.xlsx`, sheet `WSI_Information`,
  with `WSI Filename`, `Patient Id`, and `WSI label`. Obtain it from the
  [BRACS portal](https://www.bracs.icar.cnr.it/download/) using your dataset access,
  then save it as `inputs/BRACS.xlsx` or pass its actual path. It is not included
  in the clone. It is needed only to regenerate BRACS patient folds.
- CPTAC patient metadata: CSV with `path,STAS`, using bare slide IDs such as
  `C3L-00001-21` rather than full paths or `.svs` filenames.

BRACS slide labels retain `UDH=0, DCIS=1, IC=2, ADH=3, PB=4, N=5, FEA=6`.
The **case stratification label** is the most severe slide label under
`N < PB < UDH < FEA < ADH < DCIS < IC`; the slide labels are not replaced.
CPTAC case stratification uses the unique nonzero tumor subtype: `1=LUAD`,
`2=LUSC/LSCC`. Label `0` denotes adjacent normal; normal and tumor slides from
one case remain together.
Cases with conflicting tumor subtypes or without a tumor slide are rejected.

### CPTAC identifiers checked against TCIA

For standard `C3L-<digits>-<digits>` / `C3N-<digits>-<digits>` slide IDs, the final
numeric component is removed to obtain the case ID. The historical code retains
an unrecognized slide ID as a singleton grouping key. For the four nonstandard
IDs in the original 2,136-slide input, the official TCIA mapping confirms four
different patients, each represented by one slide in this input:

| Slide ID | Official case ID |
| --- | --- |
| `9f905736-f662-41d6-b3ac-16758d_D1_D1` | `11LU013` |
| `93e30fd5-e57e-4503-a175-863c7d_D1_D1` | `11LU016` |
| `5a84eae1-197e-4463-ad65-59becc_D1_D1` | `11LU022` |
| `2f2e5477-42a4-4906-a943-bf7f80_D1_D1` | `11LU035` |

Source: [TCIA CPTAC-LUAD image/subject table](https://pathdb.cancerimagingarchive.net/listofimages/528?page=0)
and [official CPTAC metadata](https://pathdb.cancerimagingarchive.net/system/files/collectionmetadata/202407/cptac_metadata_07-09-2024.csv),
checked on 2026-11-08. The four mappings are included in `cptac_patient_map.csv`.
Thus the original grouping has 441 cases, and these four fallback IDs do not
introduce patient leakage in the supplied cohort. Do not assume that singleton
fallback is valid for other unrecognized filenames.

The default reproduces historical grouping IDs and fold membership, with an
explicit warning for nonstandard IDs. For explicit official IDs, supply
`--cptac-patient-map process/cptac_patient_map.csv --strict-cptac`.
Strict mode rejects any remaining unrecognized ID. A mapping CSV may cover only
exceptions or all slides and must contain unique `path,patient_id` rows.
**Using official IDs changes the sorted patient order and can change the fold
assignments; it is a separate split version, not a replacement for published
historical folds.**

## Usage

Use the same source directory for these commands.

```bash
python -m pip install -c constraints-preprocessing.txt -r process/requirements.txt

# Slide-level, five folds; use a distinct output folder for each dataset.
python process/create_kflod.py --input-csv process/metadata/BRACS.csv --output-dir outputs/splits/BRACS_slide
python process/create_kflod.py --input-csv process/metadata/cptac_lung.csv --output-dir outputs/splits/cptac_lung_slide

# Patient-level; preserve historical fold assignments.
python process/create_patient_split.py --dataset bracs --bracs-xlsx inputs/BRACS.xlsx --output-root outputs/splits
python process/create_patient_split.py --dataset cptac --cptac-csv process/metadata/cptac_lung.csv --output-root outputs/splits

# Optional explicit official IDs; write this distinct split version elsewhere.
python process/create_patient_split.py --dataset cptac --cptac-csv process/metadata/cptac_lung.csv --cptac-patient-map process/cptac_patient_map.csv --strict-cptac --output-root outputs/official_ids
```

Each dataset produces `fold0_train.csv`, `fold0_val.csv`, `fold0_test.csv`,
through fold 4. Patient-level outputs are under `BRACS_patient/` and
`cptac_lung_patient/`, contain `path,STAS,patient_id`, and include a
`patient_split_summary.csv` with slide/patient/label counts. Existing files at
the chosen output location are overwritten. The two slide/label manifests are
bundled. The official workbook is external. Bundled paper-protocol slide folds are in
`data/BRACS_slide` and `data/cptac_lung_slide`. Add `--legacy` to reproduce the
older `data/BRACS_` and `data/cptac_lung` files in separate output folders.
The examples use `outputs/` so that historical files in `data/` stay intact.

To check the clone without model weights or restricted metadata, run:

```bash
python -m unittest discover -s tests -p test_splits.py -v
```

The tests exercise the real CLIs, compare the manifests' slide folds and CPTAC
patient folds to `data/`, audit official case grouping, and create a synthetic
BRACS workbook to check that input path. This synthetic workbook does not stand
in for the actual BRACS cohort. For another/smaller cohort, each stratification
class needs enough patients/rows for five outer folds and the inner stratified
split; scikit-learn will warn or fail if those conditions are not met.

## Cohort checks

BRACS contains 547 slides from 189 patients. CPTAC contains 2,136 slides from
441 cases. All 2,136 CPTAC assignments were checked against TCIA. The linked
metadata CSV covers 2,134 IDs. The remaining two, `C3N-02282-25` and
`C3N-02282-30`, are listed under `C3N-02282` in the
[TCIA image table](https://pathdb.cancerimagingarchive.net/?order=imageid&page=1908&search_api_fulltext=&sort=asc).
Neither patient protocol has within-fold patient overlap. In the new slide
folds, 79-93 BRACS patients and 355-367 CPTAC cases per fold occur in more
than one partition. See the [protocol notes](../PROTOCOL.md) for subtype counts
and the [validation record](../tests/README.md) for test coverage.
