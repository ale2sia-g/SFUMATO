# SFUMATO on H&E

Code to reproduce the H&E experiments of the manuscript: SFUMATO applied to foundation-model
embeddings (GigaPath, UNI2-h) of the H&E section of the Xenium FFPE Human Breast Cancer Rep1 sample,
and the comparison of the resulting semantic masks with the SFUMATO Xenium masks and the pathologist
annotations.

This folder contains code, configuration and documentation, plus one small reference file:
`reference/selected_tiles_grid.csv`, the grid (row, column) indices of the 9,846 tiles analysed in the
manuscript. No images, embeddings, annotations, masks, model weights or results are distributed; every
input and output path is set in `configs/he_breast.json`. The SFUMATO package in the repository root is
used unchanged; GigaPath and UNI2-h are needed only for the embedding extraction (step 02).

## Workflow

| Step | Script | Environment | Input | Output (`outputs/`) |
|---|---|---|---|---|
| 00 | `00_convert_slide.py` | CPU | H&E OME-TIFF | OpenSlide-readable copy of the slide (`paths.slide_openslide_tiff`) |
| 01 | `01_reference_tiles.py` | CPU | `reference/selected_tiles_grid.csv` | `01_tiles/tiles_coords.h5` |
| 02 | `02_extract_embeddings.py --encoder {gigapath,uni2h}` | GPU | slide copy, tiles | `02_embeddings/embeddings_<encoder>.h5` |
| 03 | `03_select_tiles.py` | CPU | tiles, transcripts | `03_selection/`: selected tiles, transcript rectangle |
| 04 | `04_sfumato_bgm.py --encoder ...` | GPU | embeddings, selected tiles | `04_sfumato/<encoder>/`: per-tile posteriors, clusters, colours |
| 05 | `05_aggregate_maps.py --encoder ...` | CPU | step 04 | `05_maps/<encoder>/`: subtile posteriors, colour map |
| 06 | `06_semantic_masks.py --encoder ...` | CPU, ~32 GB | step 05 | `06_masks/<encoder>/`: Invasive and DCIS masks |
| 07 | `07_agreement.py` | CPU, ~16 GB | step 06, Xenium and pathologist masks | `07_agreement/`: `dice.csv`, `regions.csv` |

`notebooks/example_breast_he.ipynb` shows the workflow and its outputs (dendrogram, colour map and masks on the
H&E image) for a first use.

Run every script from this folder, e.g. `python scripts/05_aggregate_maps.py --config configs/he_breast.json --encoder gigapath`.
Scripts never overwrite existing outputs.

**Entry point A – from embeddings available locally.** Run steps 01, 03-07; step 04 reads the embeddings
with `--embeddings`. Embedding files are HDF5 with datasets `coords` (N x 2, level-0 top-left of each
tile) and `cls` (N x D); rows are matched to the reference tiles by their coordinates, so a file with
additional tiles can be used.

**Entry point B – from the H&E image.** Run steps 00-07.

**Optional – tissue-based tile selection.** `optional_grandqc_selection.py` (GPU, after steps 00 and 03)
regenerates the published selection from the H&E image with GrandQC tissue segmentation (TRIDENT) and
reports the differences from the reference list in `outputs/optional_grandqc/comparison.json`. The
downstream steps always use the reference list.

## Method and parameters (`configs/he_breast.json`)

* **Tiles.** 256 x 256 px at 0.5 um/px, stride 128 px (50% overlap). On the level-0 H&E (0.363788 um/px)
  this is a regular grid from (0, 0) with tiles of 352 px and a step of 176 px (256 x 0.5 / 0.363788 =
  351.86 and 128 x 0.5 / 0.363788 = 175.93, rounded; effective 0.50021 um/px). Tile (row, col) has its
  top-left corner at (176 col, 176 row). Native tiles are resized to 256 px with `cv2.INTER_AREA`.
* **Encoders.** Both see the central 224 x 224 px of the 256 px tile: GigaPath through TRIDENT's
  transform (Resize 256, CenterCrop 224), UNI2-h through `CenterCrop(224)` followed by TRIDENT's UNI2-h
  transform. One CLS embedding per tile.
* **Tile selection.** The central 128 x 128 px of a tile lie at least 50% inside the GrandQC tissue
  polygons (TRIDENT, holes filled, tiles touching tissue) and at least 50% inside the transcript
  rectangle: 9,846 tiles, listed in `reference/selected_tiles_grid.csv` in the order of the published run
  (row, then column; the order matters for the SVD and the BGM initialisation). Step 03 re-checks the
  rectangle criterion and reports, but never removes, tiles that fail it.
* **Transcript rectangle** (also the evaluation region): bounding box, in Xenium pixels (0.2125 um/px),
  of all transcripts in `transcripts.csv.gz` after removing control features (`NegControl`, `BLANK`);
  coordinates = `x_location / 0.2125`, `y_location / 0.2125`, extremes taken on float32 values, negative
  minima clipped to 0. A Xenium pixel belongs to the region when its centre lies inside the rectangle.
* **SFUMATO.** TruncatedSVD with 20 components (random_state 8) of the CLS embeddings; SFUMATO's
  Bayesian Gaussian mixture with 33 components (diagonal covariance, Dirichlet-process prior 1, seed 8);
  complete-linkage cosine merging of the soft centroids cut at K = 17; SFUMATO colours (gist_ncar
  0.08-0.92) and logarithmic top-2 colour mixing (alpha 50). Clusters are numbered 1-17.
* **Aggregation on 64 x 64 px subtiles.** Each tile covers 4 x 4 subtiles. Each subtile takes the
  weighted mean of the posteriors of the tiles covering it, divided by the sum of the weights present, with

  ```python
  kernel = np.array([[ 9,  39,  39,  9],
                     [39, 169, 169, 39],
                     [39, 169, 169, 39],
                     [ 9,  39,  39,  9]], dtype=float) / 256
  ```

  (approximately 0.04, 0.15, 0.66). Maps and masks use the subtiles inside the central 128 px of the
  selected tiles.
* **Semantic masks.** Sum of the aggregated posteriors of the cluster group, projected onto the Xenium
  image (nearest subtile, no smoothing), two-threshold morphological reconstruction at 0.10 / 0.30 of the
  map maximum, removal of objects smaller than (3 b)^2 px and filling of holes smaller than (4 b)^2 px
  with b = 301.1765 Xenium px (the 128 px tile centre), restriction to the transcript rectangle. The
  reconstruction and cleanup functions are those of `make_masks/make_sfumato_semantic_masks_breast.py`.
* **Cluster groups (K = 17, 1-based).**

  | Encoder | Invasive carcinoma | DCIS | Not used |
  |---|---|---|---|
  | GigaPath | 5, 6, 7, 8 | 1, 2, 4 | 3 |
  | UNI2-h | 1, 2, 3 | 4, 5, 6, 8 | 7 |

* **Agreement.** Pairwise Dice 2|A ∩ B| / (|A| + |B|); three-way Dice 3|P ∩ X ∩ H| / (|P| + |X| + |H|);
  seven mutually exclusive regions of P ∪ X ∪ H (P = pathologist, X = SFUMATO Xenium, H = SFUMATO H&E)
  in pixels, mm² and percent of P ∪ X ∪ H; the X ∩ H ∩ ¬P region is also given as a percentage of X ∩ H.

## Input data

All data are public; download them locally and set the paths in `configs/he_breast.json`.

* **H&E image and Xenium output** of the Xenium FFPE Human Breast Cancer Rep1 sample (Janesick et al.,
  Nature Communications 2023), from the 10x Genomics dataset page
  (https://www.10xgenomics.com/products/xenium-in-situ/preview-dataset-human-breast):
  `Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.ome.tif` (md5 `fc0d0d38b7c039cc0682e51099f8d841`),
  `Xenium_FFPE_Human_Breast_Cancer_Rep1_he_imagealignment.csv` (the matrix in the config) and the output
  bundle with `transcripts.csv.gz`.
* **Pathologist annotations** of the same section (Invasive, DCIS), from the resources accompanying
  Janesick et al., as a GeoJSON file in Xenium pixel coordinates.
* **SFUMATO Xenium masks.** Run SFUMATO at niche level with `configs/breastxeniumniche.json`
  (repository root, K = 13), then

  ```bash
  python make_masks/make_sfumato_semantic_masks_breast.py \
      --bin-csv <results>/K13/SVD10/breastxenium_niche_BGM33to13_BIN40_F8_SVD10_binlevel_FULL.csv \
      --transcript-proba-csv <results>/K13/SVD10/breastxenium_niche_BGM33to13_BIN40_F8_SVD10_transcripts_proba_FULL.csv \
      --annotation-geojson <pathologist annotations>.geojson \
      --out-dir semantic_masks_breast_BIN40_F8 --image-size 35416 25778 --pixel-size-um 0.2125 \
      --invasive-clusters p5 p6 --dcis-clusters p1 p2 p3 p4 \
      --bin-size 40 --sigma 80 --low-threshold 0.10 --high-threshold 0.30
  ```

  (`p1`-`p6` = niches 0-5 of the manuscript). The output folder contains `Invasive_mask.png`,
  `DCIS_like_mask.png` and the rasterised annotations `Invasive_annotation_mask.png`,
  `DCIS_like_annotation_mask.png`; set `paths.xenium_semantic_masks_dir` to it.

## Installation

* CPU steps (00, 03, 05-07): `pip install -r requirements_cpu.txt` (Python 3.13).
* GPU steps (02, 04, optional GrandQC selection): `pip install -r requirements_gpu.txt` (Python 3.12,
  CUDA GPU; torch CUDA build from pytorch.org). Step 04 uses SFUMATO's own torch BGM from the
  repository root.
* Model weights are downloaded by TRIDENT from Hugging Face on first use: GigaPath
  (`prov-gigapath/prov-gigapath`) and UNI2-h (`MahmoodLab/UNI2-h`) are gated – request access on their
  model pages and log in (`huggingface-cli login`, or set `HF_TOKEN`). The GrandQC tissue weights
  (optional selection only) are downloaded by TRIDENT. `HF_HOME` sets the download location.

Resources: steps 02 and 04 need one CUDA GPU (minutes per encoder for the 9,846 tiles); steps 06-07
work on full-resolution 35416 x 25778 px masks (memory as in the table above).

## Outputs used in the manuscript

* `05_maps/<encoder>/map_K17_xenium.png`, `subtiles_K17.csv`: SFUMATO colour maps and aggregated posteriors.
* `06_masks/<encoder>/he_mask_<Invasive|DCIS>.png`: H&E semantic masks.
* `07_agreement/dice.csv`: pairwise and three-way Dice; `07_agreement/regions.csv`: the seven agreement
  regions (pixels, mm², percentages).
