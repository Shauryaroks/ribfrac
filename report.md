# Rib Fracture Detection & Classification on RibFrac — Progress Report

Status as of 2026-11-16 (updated after E4/E5). Research prototype only; nothing here is a clinical claim.

**Research question:** can a lightweight Swin Transformer give a good trade-off between rib fracture
detection/classification performance and computational cost?

| Phase | Status |
|---|---|
| 1. Repository and dataset inspection | Done |
| 2. Data pipeline (loading, annotations, checks, split, preprocessing, evaluation) | Done, tested |
| 3. Baseline: Stage 1 detector and Stage 2 CNN classifier (E1) | Done (validation results below) |
| 4. ViT-Tiny (E2) and Swin-Tiny (E3) | Done (validation results in §7) |
| 5. Lightweight Swin and distillation (E4, E5) | Done (validation results in §7) |
| 6. Final evaluation on the test set, efficiency benchmarks, comparison table | Done (Stage 2 test evaluation + bootstrap CIs) |
| 7. Streamlit demo and documentation | Not started |

---

## 1. Environment

| Item | Value |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop, **6 GB** (the brief said an RTX 4060 with 8 GB; the real card has less memory) |
| RAM / CPU | 15 GB / 12 threads |
| Python env | `.venv`, Python 3.12 (made with uv; the system Python is 3.14) |
| Key packages | torch 2.15.0+cu132, MONAI 1.6.1, timm 1.0.31, SimpleITK, scikit-image, nibabel |

## 2. Dataset findings

- On disk: **RibFrac Training Part 1 only**, 300 CT scans (`RibFrac1`–`RibFrac300`) with instance masks and
  `ribfrac-train-info-1.csv`. Part 2, the official validation set and the test set are not available locally,
  and the official test labels were never released.
- **Annotations are instance segmentation masks, not boxes.** A voxel value of k > 0 means fracture instance k
  of that scan, and the CSV maps `(public_id, label_id)` to `label_code`.

| label_code | Meaning | Instances |
|---|---|---|
| 1 | Displaced | 450 |
| 2 | Non-displaced | 417 |
| 3 | Buckle | 197 |
| 4 | Segmental | 142 |
| -1 | Ignore / type unknown | **1646** |
| 0 | Background row (one per scan) | 300 |

- More than half of the instances have code -1. They count as fractures for detection but are left out of type
  classification, which leaves 1,206 typed instances across 4 imbalanced classes.
- Every scan contains at least one fracture, so there are no fracture-free scans to draw negatives from.

**Check over all 300 scans** (`src/data/validate.py`): 0 problems.

- All files read cleanly.
- Every image matches its mask in size, spacing, origin and orientation.
- The fracture ids in every mask match the CSV.

| Property | Range |
|---|---|
| In-plane size | 512 × 512 (all scans) |
| Slices | 239 – 721 |
| Spacing x/y, z | 0.56 – 0.98 mm, 0.625 – 1.25 mm |
| HU range | −3024 – 3071 |
| Instance size (5th/50th/95th percentile) | 200 / 3,228 / 13,016 voxels |

Image files store their orientation in the NIfTI qform and label files store it in the sform. The two give
identical affines, which was checked by hand and then through SimpleITK for all scans. The overlays
(`results/data_check/overlays/`) show the masks sitting on the ribs in axial, coronal and sagittal views.

## 3. Data split

Official validation and test data are missing, so the 300 scans are split **by scan** into 240 train /
30 val / 30 test (`src/data/split.py`). The split is stratified: out of 2,000 seeded random assignments, the
one whose class mix in val and test best matches the overall mix is kept. A plain random split would have left
only 5 segmental fractures in test.

| Split | -1 | Displaced | Non-displaced | Buckle | Segmental | Total |
|---|---|---|---|---|---|---|
| train | 1312 | 355 | 332 | 162 | 112 | 2273 |
| val | 162 | 44 | 44 | 15 | 16 | 281 |
| test | 172 | 51 | 41 | 20 | 14 | 298 |

Results are therefore **not directly comparable to the RibFrac leaderboard**, which uses the official test set.

## 4. Architecture decision

Three options were compared: full 3D detection, 2.5D input (adjacent slices as channels) and pure 2D slices.
The chosen design has two stages:

1. **Stage 1, finding candidates (3D):** a small 3D U-Net (MONAI) segments fracture voxels in 64³ patches at
   1 mm spacing. A sliding window covers the whole scan, the output is split into connected components, and
   each component becomes a candidate with a score.
2. **Stage 2, re-scoring and classification (2.5D):** for each candidate, three orthogonal 2D slices (axial,
   coronal, sagittal) through its centre are fed as the 3 RGB channels of an ImageNet-pretrained timm backbone.
   The single output layer has 5 values: [0] fracture or not (trained on every candidate, and used as the
   detection confidence) and [1:5] the fracture type (trained only on fractures with a known type).

Why this design:

- Detection stays genuinely 3D and uses the official evaluation format.
- The backbone comparison (ResNet / ViT / Swin) happens in Stage 2, where pretrained 2D weights exist and the
  6 GB GPU is not a constraint.

## 5. Preprocessing

`src/data/preprocessing.py`:

- Scans are resampled to **1 mm isotropic** spacing, linear for images and nearest-neighbour for masks.
- The cache holds raw HU as int16 plus the original and cached geometry, about 52 GB.
- No fracture instance was lost in resampling in any of the 300 scans.
- The bone window (−200 to 1000 HU) is applied at load time and is a config setting.
- Predictions are mapped back to the original grid for evaluation (`to_original_grid`).

## 6. Evaluation

- The official RibFrac-Challenge evaluation code is vendored **unmodified** in `src/evaluation/ribfrac_official/`,
  with its Apache-2.0 licence and source commit.
- **Detection:** a prediction is a hit when IoU > 0.2. FROC sensitivity is reported at 0.5 / 1 / 2 / 4 / 8 false
  positives per scan, and the average of those five is the main metric.
- **Classification:** the official macro F1, target-aware F1 and prediction-aware F1. On top of that, per-type
  precision, recall and F1, AUROC and a confusion matrix are computed on detected fractures with a known type.
- Two problems in the official code were handled in the wrapper (`src/evaluation/detection.py`) without
  editing the official file:
  1. **NumPy 2 overflow.** Ground-truth counts are uint8, and under NumPy 2 their `sum()` wraps at 256,
     which gave an impossible recall of 8.16. The wrapper converts the counts to Python ints.
  2. **Gaps in prediction ids.** The official code assumes ids 1..n without gaps. A tiny candidate can
     disappear when mapped back to the original grid, so the wrapper renumbers the survivors.
- `rescore()` reuses each candidate's saved official match (IoU and the fracture it hits) to evaluate new
  Stage 2 scores. A unit test shows it gives exactly the same result as the full official evaluation.

## 7. Results so far (validation set, 30 scans)

### Stage 1: 3D U-Net

| Setting | Value |
|---|---|
| Model | MONAI UNet, channels 16-32-64-128, 0.60 M parameters |
| Training | 64³ patches (50% centred near a fracture), DiceCE loss, AdamW, cosine LR, mixed precision |
| Epochs | Stopped early at 69; best at epoch 54 (validation patch Dice 0.755), about 2 min per epoch |
| GPU peak (training) | 0.1 GB; speed is limited by reading patches from disk, not by the GPU |
| Inference | about 16 s per scan (sliding window over the whole scan) |

| Split | Max recall | False positives per scan at max recall |
|---|---|---|
| train | 0.731 | 126.8 |
| val | 0.726 | 124.3 |
| test | 0.698 | 129.5 |

The test row was produced while generating Stage 2 candidates. The test split has not been used to choose any
model or setting.

On its own, Stage 1 scores **0 at every official false-positive level**. Its confidences are saturated: even at
the strictest threshold (0.99) there are still 16.3 false positives per scan, at a recall of 0.662.

### Stage 2 candidate crops

`src/data/stage2_crops.py`: three planes, extracted at 80 × 80 px and randomly cropped to 64 px during
training. Candidates with IoU > 0.2 are labelled fracture, those with IoU = 0 not-fracture, and those in between
are left out of training. Every real fracture in the training scans is added as an extra positive.

| Split | Crops | Fracture | Not fracture | In between |
|---|---|---|---|---|
| train | 34,365 | 1,665 candidates + 2,273 real fractures | 30,096 | 331 |
| val | 3,933 | 204 | 3,684 | 45 |
| test | 4,094 | 208 | 3,827 | 59 |

### E1: ResNet18 Stage 2 (CNN baseline)

| Setting | Value |
|---|---|
| Backbone | `resnet18.a1_in1k` (ImageNet-pretrained), 11.18 M parameters, 224 px input |
| Training | Sampling balanced 50/50 between fracture and not, BCE plus class-weighted CE, AdamW, OneCycle LR, mixed precision, batch 64 |
| Epochs | Stopped early at 23; best at epoch 15, 28 s per epoch, 1.0 GB GPU peak |

**Detection (official FROC):**

| False positives per scan | 0.5 | 1 | 2 | 4 | 8 | **Average** |
|---|---|---|---|---|---|---|
| Stage 1 only | 0 | 0 | 0 | 0 | 0 | 0 |
| **Stage 1 + E1** | 0.547 | 0.569 | 0.588 | 0.637 | 0.651 | **0.599** |

**Classification:**

| Metric | Value |
|---|---|
| Official macro F1 / target-aware F1 / prediction-aware F1 | 0.335 / 0.508 / 0.514 |
| Accuracy on the 109 detected fractures with a known type | 0.587 |
| Macro AUROC (one-vs-rest) | 0.720 |

| Type | Precision | Recall | F1 | Count |
|---|---|---|---|---|
| Displaced | 0.61 | 0.71 | 0.66 | 42 |
| Non-displaced | 0.64 | 0.63 | 0.63 | 40 |
| Buckle | 0.50 | 0.50 | 0.50 | 12 |
| Segmental | 0.33 | 0.20 | 0.25 | 15 |

**Observations:**

- Stage 2 removes most false positives: more than half the fractures are found at 0.5 false positives per scan.
- **Stage 1 recall is now the main limit.** Stage 1 never finds more than 72.6% of fractures, and E1 already
  reaches 65.1% at 8 false positives per scan, so any Stage 2 backbone can gain at most about 7 points.
- Segmental is the weakest type. A segmental fracture means two breaks on the same rib, which a single 64 mm
  crop rarely shows.
- Buckle and segmental have only 12–15 validation examples each, so their per-type numbers are noisy.
- E1 overfits: training loss keeps falling, but the validation FROC levels off after about epoch 6.

### E2 ViT-Tiny and E3 Swin-Tiny: backbone comparison (validation)

Same crops and the same recipe as E1 (AdamW at learning rate 3e-4, OneCycle schedule, batch 64, 30 epochs at
most, early-stop patience 8). Only the backbone changes. Table: `results/stage2_val_comparison.csv`.

| | E1 ResNet18 | E2 ViT-Tiny | E3 Swin-Tiny |
|---|---|---|---|
| Parameters | 11.18 M | **5.53 M** | 27.52 M |
| Best epoch / epochs run | 15 / 24 | 21 / 30 | 24 / 30 |
| Training time per epoch | 28 s | **23 s** | 107 s |
| Training GPU peak | **1.02 GB** | 1.25 GB | 5.05 GB |
| Recall @ 0.5 / 1 / 2 / 4 / 8 FP per scan | **0.547** / 0.569 / 0.588 / 0.637 / 0.651 | 0.510 / 0.534 / 0.579 / 0.637 / **0.665** | 0.539 / **0.594** / **0.626** / **0.651** / **0.665** |
| **FROC average recall** | 0.599 | 0.585 | **0.615** |
| Official macro / target-aware / prediction-aware F1 | **0.335 / 0.508 / 0.514** | 0.243 / 0.355 / 0.360 | 0.298 / 0.492 / 0.497 |
| Type accuracy on detected fractures (n = 109) | **0.587** | 0.486 | 0.578 |
| Type macro AUROC | **0.720** | 0.680 | 0.688 |
| Type F1: displaced / non-displaced / buckle / segmental | **0.66 / 0.63** / 0.50 / **0.25** | 0.58 / 0.52 / 0.30 / 0.10 | **0.66** / 0.61 / **0.64** / 0.09 |

Notes:

- **Detection:** Swin-Tiny is best (FROC 0.615) but only slightly ahead of ResNet18 (0.599). Recall at 4–8
  false positives per scan is close to the Stage 1 ceiling of 0.726 for all three.
- **Classification:** ResNet18 is best overall. Swin-Tiny is far better on buckle (F1 0.64) but almost never
  gets segmental right. ViT-Tiny is the weakest at typing, as expected for a patch-16 ViT trained on about 4k
  positive examples.
- **Cost:** Swin-Tiny has 5× the parameters of ViT-Tiny, uses 4× the training memory of ResNet18 and trains
  about 4× slower. That gap is what the lightweight Swin (E4/E5) is meant to close.
- **Uncertainty:** with 30 validation scans (281 fractures, 12–16 per rare type), differences of 1–2 FROC points
  are within noise. No confidence intervals or significance tests have been computed yet; a bootstrap over
  scans is planned for the final evaluation.
- **Recipe:** all models use E1's CNN-oriented recipe. Transformers often fine-tune better at a lower learning
  rate, so E2 and E3 may be under-tuned. A small learning-rate sweep would make the comparison fairer.

### E4 and E5: lightweight Swin, without and with distillation (validation)

- **Student:** Swin-Tiny reduced in depth. Stages 1–2 are unchanged, stage 3 keeps its first 2 of 6 blocks,
  and stage 4 (which alone holds about 14 M parameters) is dropped. That leaves **5.05 M parameters**, 18% of
  Swin-Tiny's. 88 of 92 weight tensors are copied from ImageNet Swin-Tiny; only the final norm and the head are
  new. Configs: `configs/stage2_swin_light.yaml` (E4) and `configs/stage2_swin_light_kd.yaml` (E5).
- **Distillation (E5):** the frozen, fine-tuned E3 Swin-Tiny is the teacher and sees the same augmented batch.
  Loss = 0.5 × normal loss + 0.5 × distillation loss at temperature T = 2. The distillation loss is a soft
  fracture target from the teacher plus a type KL divergence on fracture samples, each scaled by T².
- The training recipe is otherwise the same as E1–E3.

| | E3 Swin-Tiny (teacher) | E4 Swin-light | E5 Swin-light + KD |
|---|---|---|---|
| Parameters | 27.52 M | **5.05 M** | **5.05 M** |
| Best epoch / epochs run | 24 / 30 | 28 / 30 | 21 / 30 |
| Training time per epoch / GPU peak | 107 s / 5.05 GB | **76 s / 3.55 GB** | 109 s / 4.43 GB (includes the teacher) |
| Recall @ 0.5 / 1 / 2 / 4 / 8 FP per scan | 0.539 / **0.594** / **0.626** / **0.651** / 0.665 | 0.530 / 0.555 / 0.591 / 0.644 / 0.655 | **0.549** / 0.567 / 0.605 / 0.641 / **0.668** |
| **FROC average recall** | **0.615** | 0.595 | 0.606 |
| Official macro / target-aware / prediction-aware F1 | **0.298 / 0.492 / 0.497** | 0.196 / 0.469 / 0.473 | 0.244 / 0.484 / 0.489 |
| Type accuracy on detected fractures / macro AUROC | **0.578** / 0.688 | 0.459 / 0.689 | 0.550 / **0.708** |
| Type F1: displaced / non-displaced / buckle / segmental | **0.66** / 0.61 / 0.64 / 0.09 | 0.48 / 0.51 / **0.70** / **0.12** | 0.61 / **0.64** / 0.57 / 0.07 |

**All five Stage 2 models (validation, 30 scans)**

| Model | Parameters | FROC average recall | Official macro F1 | Type accuracy on hits |
|---|---|---|---|---|
| E1 ResNet18 | 11.18 M | 0.599 | **0.335** | **0.587** |
| E2 ViT-Tiny | 5.53 M | 0.585 | 0.243 | 0.486 |
| E3 Swin-Tiny | 27.52 M | **0.615** | 0.298 | 0.578 |
| E4 Swin-light | **5.05 M** | 0.595 | 0.196 | 0.459 |
| E5 Swin-light + KD | **5.05 M** | 0.606 | 0.244 | 0.550 |

Notes:

- **Compression:** E5 keeps 98.5% of the teacher's detection FROC (0.606 vs 0.615) with 18% of its parameters.
  It beats ViT-Tiny (similar size) and ResNet18 (2.2× larger) on detection.
- **Distillation helps.** Compared with E4, E5 gains about 1 point of FROC (0.595 → 0.606), 9 points of type
  accuracy (0.459 → 0.550) and 5 points of official macro F1. Most of the gain is in classification.
- **Classification:** ResNet18 is still the best at typing fractures. Every Swin variant is weak on segmental
  fractures (F1 ≤ 0.12); see the crop-size limitation in §11.
- **Uncertainty:** as for E1–E3, differences of 1–2 FROC points are within the noise of a 30-scan validation
  set, and confidence intervals are still to be computed.
- **Training speed:** E4 trains slower than ResNet18 (76 s vs 28 s per epoch) despite fewer parameters, because
  windowed attention at high resolution is compute-heavy. Training time is not inference cost; see the inference efficiency table below.

### Inference efficiency (Stage 2 classifiers)

`python -m src.evaluation.benchmark configs/stage2_*.yaml` → `results/stage2_efficiency.csv` (+ `.json` protocol).
Protocol: RTX 4050 Laptop 6 GB, eval mode, input 3×224×224, fp16 autocast on GPU, 20 warm-up + 100 timed
iterations (25 at batch 64), CUDA-synchronised; CPU = fp32, 4 threads, batch 1. MACs from `torch.utils.flop_counter`.

| Model | Params (M) | Weights fp32 (MB) | GMACs | GPU lat. b1 (ms) | GPU thr. b64 (img/s) | Peak mem b64 (MB) | CPU lat. b1 (ms) |
|---|---|---|---|---|---|---|---|
| E1 ResNet18 | 11.18 | 42.7 | 1.81 | 1.46 | 2422 | 736 | 56.1 |
| E2 ViT-Tiny | 5.53 | 21.1 | 1.25 | 3.03 | 3305 | 148 | 36.4 |
| E3 Swin-Tiny | 27.52 | 105.0 | 4.49 | 7.92 | 498 | 990 | 148.6 |
| E4/E5 Swin-light | 5.05 | 19.3 | 2.31 | 4.30 | 665 | 858 | 81.1 |

Findings:
- Swin-light vs Swin-Tiny: 5.5× fewer parameters and weights, 1.9× fewer MACs, 1.8× lower batch-1 latency
  (GPU and CPU), but only **1.3× higher batch-64 throughput** and 13% less peak memory. Dropping stage 4 removes
  most *parameters* but stages 1–2 (high-resolution windows) dominate *compute and activations*, so depth
  reduction alone gives limited speed-up. Shrinking width (`embed_dim`) or input size would target that.
- ViT-Tiny and ResNet18 are far faster than any Swin variant on this GPU; ResNet18 also has the best
  classification. E5's advantage is parameter/storage count with near-teacher FROC, not raw speed.
- Stage 2 cost is small next to Stage 1 (sliding-window 3D U-Net over the whole scan); end-to-end per-scan
  timing is not measured here.

### Final held-out test evaluation (30 scans, run once)

Each model's `best.pt` (selected on validation) was evaluated **once** on the test split:
`python -m src.training.train_stage2 configs/stage2_<m>.yaml --eval test`. Table: `results/stage2_test_comparison.csv`.
95% CIs: scan-level paired bootstrap, 200 resamples (`python -m src.evaluation.bootstrap ... --n 200`,
`results/stage2_test_bootstrap.json`); 200 not 1000 because each official re-score takes ~15 s per resample.
Stage 1 test max recall (the ceiling for all models): 0.698. Hits with a known type: 111.

| Model | Val FROC | Test FROC [95% CI] | Δ vs E3 [95% CI] | R@0.5 | R@1 | R@2 | R@4 | R@8 | Test macro F1 [95% CI] | Type acc. on hits |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 ResNet18 | 0.599 | 0.481 [0.34, 0.58] | [-0.07, +0.08] | 0.366 | 0.431 | 0.478 | 0.537 | 0.593 | 0.218 [0.14, 0.28] | 0.351 |
| E2 ViT-Tiny | 0.585 | 0.443 [0.34, 0.57] | [-0.12, +0.08] | 0.000 | 0.477 | 0.521 | 0.594 | 0.622 | 0.204 [0.16, 0.25] | 0.369 |
| E3 Swin-Tiny | 0.615 | 0.441 [0.37, 0.61] | — | 0.000 | 0.466 | 0.540 | 0.587 | 0.611 | **0.260** [0.19, 0.30] | **0.432** |
| E4 Swin-light | 0.595 | **0.522** [0.42, 0.62] | [-0.02, +0.11] | 0.408 | 0.483 | 0.535 | 0.568 | 0.617 | 0.198 [0.14, 0.24] | 0.396 |
| E5 Swin-light + KD | 0.606 | 0.512 [0.37, 0.60] | [-0.04, +0.09] | 0.423 | 0.461 | 0.513 | 0.567 | 0.597 | 0.210 [0.14, 0.26] | 0.387 |

Findings:
- **No FROC difference is statistically resolved**: every Δ-vs-E3 interval contains 0. With 30 test scans the
  CIs are ~±0.1 wide, so the val ranking (E3 > E5 > E1 > E4 > E2) and test ranking cannot be distinguished.
- **The official FROC is driven by the 0.5 FP/scan point here.** The official code thresholds only on
  `np.arange(0, 1, 0.01)`; candidates with prob ≥ 0.99 cannot be separated. On test, E2 and E3 put 0.70 and 0.60
  FP/scan above 0.99, so R@0.5 = 0 and their average drops by ~0.08. At 1–8 FP/scan all five models are within
  ~0.05 of each other. This is a calibration effect (over-confident false positives), not a ranking signal;
  reported unmodified because it is the official metric. Temperature scaling on validation would remove it.
- **Type classification**: E3 has the best test macro F1 and is significantly better than E4 (Δ CI [-0.10, -0.01]);
  other pairs overlap. Type accuracy dropped from ~0.55 (val) to ~0.35–0.43 (test) for all models.
- **Val → test drop** (FROC ~0.60 → ~0.44–0.52) reflects both the lower Stage 1 ceiling (0.726 → 0.698) and the
  high variance of 30-scan subsets.
- Conclusion for the research question, stated cautiously: on this data the 5 M-parameter lightweight Swin
  (with or without KD) detects about as well as Swin-Tiny (27.5 M) at 1.8× lower single-image latency, but
  neither this nor the KD benefit seen on validation is statistically established with 30 test scans.

## 8. Tests

12 tests, all passing (`.venv/bin/python -m pytest tests`). They cover:

- CSV and mask parsing, bounding boxes and centroids, and detection of id mismatches;
- conversion between array indices and physical coordinates, using RibFrac-like orientations;
- resampling keeping each instance's physical position, and the round trip back to the original grid;
- the official evaluator on perfect, empty and false-positive predictions, and with more than 255 fractures
  (the overflow regression);
- `rescore()` giving the same result as the full official evaluation;
- on real data: cached masks mapped back to the original grid score a perfect 1.0 recall; positive patches
  contain fracture; validation patches are the same every time.

## 9. How to reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt --index-strategy unsafe-best-match
# unzip ribfrac-train-*-1.zip into data/raw/, copy ribfrac-train-info-1.csv to data/raw/
.venv/bin/python -m src.data.validate configs/dataset.yaml        # checks + instance table
.venv/bin/python -m src.data.split configs/dataset.yaml           # stratified patient-level split
.venv/bin/python -m src.data.preprocessing configs/dataset.yaml   # 1 mm cache (~6 min, 52 GB)
.venv/bin/python -m src.training.train_stage1 configs/stage1_unet.yaml
for s in val test train; do .venv/bin/python -m src.evaluation.eval_stage1 experiments/stage1_unet --split $s; done
.venv/bin/python -m src.data.stage2_crops configs/stage2_crops.yaml
.venv/bin/python -m src.training.train_stage2 configs/stage2_resnet18.yaml
.venv/bin/python -m src.training.train_stage2 configs/stage2_resnet18.yaml --eval val
```

Random seeds are fixed (42). Each experiment folder keeps its config, `last.pt`/`best.pt` (training resumes
automatically), `log.csv` and TensorBoard logs.

## 10. Project layout

```
configs/      dataset.yaml, stage1_unet.yaml, stage2_crops.yaml, stage2_base.yaml, stage2_{resnet18,vit_tiny,swin_tiny,swin_light,swin_light_kd}.yaml
src/data/     annotations.py, validate.py, split.py, preprocessing.py, dataset.py, stage2_crops.py
src/models/   detector.py (3D U-Net + whole-scan detection), classifier.py (timm backbones)
src/training/ train_stage1.py, train_stage2.py (also --eval)
src/evaluation/ detection.py (official-metric wrapper + rescore), eval_stage1.py, ribfrac_official/ (vendored)
src/visualization/ overlay.py
tests/        test_annotations.py, test_preprocessing_eval.py, test_real_roundtrip.py
results/data_check/  scans.csv, instances.csv, problems.csv, split.csv, overlays/, stage2_crops_val.png
experiments/  stage1_unet/, E1_resnet18/, E2_vit_tiny/, E3_swin_tiny/, E4_swin_light/, E5_swin_light_kd/
```

## 11. Limitations

- Only 300 of the 420 official training scans are available, and evaluation uses a local 30-scan split, so
  results are not comparable to the leaderboard.
- Small validation and test sets (30 scans each) mean wide uncertainty, especially for buckle and segmental.
- Stage 2 sees three 2D planes, not a full 3D volume, and gets less context than a 3D classifier would.
- Stage 1's random negative patches are mostly air, which likely causes its many false positives on bone.
- Efficiency covers the Stage 2 classifier only; end-to-end per-scan time (dominated by Stage 1) is not measured.

## 12. Next steps

1. ~~E2 ViT-Tiny and E3 Swin-Tiny~~ (done, see §7). Optional: a learning-rate sweep for the transformers.
2. ~~E4/E5~~ (done, see §7). Optional: tune the distillation settings (alpha, T) or train E4 for longer, since its best epoch was 28 of 30.
3. Optionally, improve Stage 1 recall (sample negatives from bone, tune the threshold), then re-run the Stage 2
   experiments on the new candidates so the comparison stays fair.
4. ~~Efficiency benchmarks~~ (done, see §7). Remaining: the E6 quantisation and E7 resolution ablations, and the consolidated comparison table.
5. ~~Final test evaluation~~ (done, see §7). Remaining: the Streamlit demo and the README.
