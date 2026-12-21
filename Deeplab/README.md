# 2.5D DeepLabV3+ Brain CT Hemorrhage Segmentation & Active Learning Pipeline

A multi-class **Intracranial Hemorrhage (ICH)** semantic segmentation and epistemic uncertainty-guided **Active Learning (AL)** pipeline built on a high-resolution **2.5D DeepLabV3+ (ResNet-34)** backbone for head non-contrast CT (NCCT). This branch isolates the complete DeepLabV3+ workflow: the earlier baseline, the Stride-8 Focal Tversky baseline (Kaggle Edition), and the Monte Carlo Dropout active learning loop.

---

## Pipeline Architecture

```mermaid
flowchart TD
    subgraph Data["1. Multi-Window 2.5D CT & Zero-Leakage Split"]
        BHSD["BHSD Labeled (192 Volumes)"]
        UNLABELED["BHSD Unlabeled (1,980 Scans: 562 anybleed, 1,418 nobleed)"]
        SPLIT{"Patient-Stratified Split (Seed 42)"}
        TRAIN["Train (134 Volumes / 3,502 Sampled Slices)"]
        VAL["Validation (28 Volumes / 924 Slices)"]
        DEV["Dev Holdout (30 Volumes / 977 Slices)"]
        BHSD --> SPLIT
        SPLIT --> TRAIN & VAL & DEV
    end

    subgraph Baseline["2. 2.5D DeepLabV3+ Baseline (Stride-8 ASPP)"]
        INPUT["9-Ch Input: (z-1, z, z+1) x (Brain, Subdural, Bone)"]
        MODEL["DeepLabV3+ ResNet-34 (22.46M Params, Dropout p=0.2)"]
        LOSS["0.5x Focal CE + 4.0x Per-Slice Focal Tversky"]
        CKPT["Best Macro Dice & Per-Class Specialist Checkpoints"]
        TRAIN --> INPUT --> MODEL --> LOSS --> CKPT
        VAL -.-> CKPT
    end

    subgraph AL["3. MC-Dropout Active Learning Loop"]
        MCD["MC-Dropout Inference (T=10, Frozen BN, AMP fp16)"]
        SCORE["FG-Only Uncertainty: Entropy, BALD, Variance"]
        GATE["Quality Gates: Brain HU >= 60, Area >= 50px, H >= 0.10, <=2 Slices/Study"]
        BAND["3-Band Stratified Query Selection (Bands A / B / C)"]
        RND["Random Selection Control"]
        BUF["Buffer-Preserved Fine-Tuning (100 Slices, 60 Rare, LR=1e-5)"]
        EVAL["Label-Efficiency Curves & Entropy Drift Analysis"]
        CKPT --> MCD
        UNLABELED --> MCD
        MCD --> SCORE --> GATE
        GATE --> BAND & RND
        BAND --> BUF --> EVAL
        RND --> EVAL
        VAL -.-> EVAL
    end
```

---

## Branch Contents

```text
Deeplab/
├── README.md                      # Pipeline documentation, benchmarks, and usage guide
├── deeplabv3_pipeline.ipynb       # Primary Stride-8 Focal Tversky baseline (Kaggle Edition)
├── AL(DeepLab)_pipeline.ipynb     # MC-Dropout active learning discovery, selection & retraining
└── deeplabv3_baseline_ce_dice.ipynb   # Earlier baseline (Weighted CE + Multiclass Soft Dice)
```

| Notebook | Role | Key Highlights |
| :--- | :--- | :--- |
| [`deeplabv3_pipeline.ipynb`](./deeplabv3_pipeline.ipynb) | **Primary Baseline (Kaggle Edition)** | Self-contained training & evaluation; ResNet-34 Stride-8 ASPP, Weighted Focal CE + Per-Slice Focal Tversky loss, per-class specialist checkpoints & ensemble, 1-click zip export (`deeplabv3_kaggle_outputs.zip`) |
| [`AL(DeepLab)_pipeline.ipynb`](./AL%28DeepLab%29_pipeline.ipynb) | **Active Learning Pipeline** | Loads Phase 2 DeepLabV3+ checkpoint; discovers 1,980 unlabeled scans; runs 10-pass MC-Dropout scoring, quality gating, 3-band stratified vs. random/top-K sampling, anti-forgetting buffer fine-tuning, and label-efficiency plotting |
| [`deeplabv3_baseline_ce_dice.ipynb`](./deeplabv3_baseline_ce_dice.ipynb) | **Legacy Baseline (Archive)** | Initial 35-epoch DeepLabV3+ baseline using `Weighted CE + Soft Dice` (`alpha_ce=1.0`, `beta_dice=1.0`); retained for ablation comparison (demonstrates EDH zero-Dice collapse) |

---

## Clinical Hemorrhage Subtypes & Label Mapping

The network resolves **5 intracranial hemorrhage subtypes** plus background (6 output classes). Raw BHSD NIfTI mask IDs are explicitly remapped to standardized target classes prior to training:

| Target ID | Code | Subtype Description | BHSD Raw ID | Train Pixels (%) | Inv-Freq Weight |
| :---: | :---: | :--- | :---: | :---: | :---: |
| **0** | `BG` | Background (healthy parenchyma, CSF ventricles, skull, air) | `0` | 1,176,788,380 (99.6911%) | 1.00 |
| **1** | `IPH` | Intraparenchymal Hemorrhage (hyperdense blood in parenchyma) | `2` | 1,533,773 (0.1299%) | 27.70 |
| **2** | `SAH` | Subarachnoid Hemorrhage (thin, diffuse bleed in sulci / basal cisterns) | `4` | 521,874 (0.0442%) | 47.49 |
| **3** | `EDH` | Epidural Hemorrhage (convex lens-shaped extra-axial bleed; severe imbalance) | `1` | 234,378 (0.0199%) | 70.86 |
| **4** | `SDH` | Subdural Hemorrhage (crescentic collection crossing suture lines) | `5` | 838,105 (0.0710%) | 37.47 |
| **5** | `IVH` | Intraventricular Hemorrhage (blood pooling inside cerebral ventricles) | `3` | 517,922 (0.0439%) | 47.67 |

Class weights are derived strictly from the training split using square-root smoothed inverse frequencies (`WEIGHT_POWER = 0.5`), normalized to background, and capped at `MAX_CLASS_WEIGHT = 75.0`.

---

## 2.5D Multi-Window Input Representation

Raw CT volumes in Hounsfield Units (HU) are transformed into a standardized **9-channel input tensor** $[B, 9, H, W]$ centered on slice $z$ using 3 consecutive slices $(z-1, z, z+1)$ rendered across 3 diagnostic HU windows:

$$\text{Windowed HU} = \text{clip}\left(\frac{\text{HU} - (\text{WL} - \text{WW}/2)}{\text{WW}},\, 0,\, 1\right)$$

| Window | Window Level (WL) | Window Width (WW) | HU Range | Diagnostic Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Brain** | `40` | `80` | `[0, 80] HU` | Soft-tissue parenchymal contrast (IPH, IVH) |
| **Subdural** | `75` | `215` | `[-32.5, 182.5] HU` | Extra-axial bleeds against the calvarium (SDH, EDH, SAH) |
| **Bone** | `400` | `1800` | `[-500, 1300] HU` | Skull fractures, skull-base landmarks, calcifications |

---

## Dataset Strategy & Zero-Leakage Stratification

All DeepLabV3+ experiments use **BHSD** with strict **patient-level multilabel greedy stratification** (`RANDOM_SEED = 42`) to prevent multi-scan subject leakage (e.g., patients with multiple CT acquisitions):

| Cohort | Volumes | Slices | Role |
| :--- | :---: | :---: | :--- |
| **Train (`train_manifest.csv`)** | 134 | 4,503 total (3,502 training slices / 438 batches/ep) | Supervised baseline training & AL anti-forgetting buffer |
| **Validation (`val_manifest.csv`)** | 28 | 924 | Model selection (strictly by Macro Dice across classes 1–5) & AL evaluation |
| **Dev Holdout (`dev_manifest.csv`)** | 30 | 977 | Isolated holdout split & fallback manifest |
| **BHSD Unlabeled (`Dataset/unlabeled/`)** | 1,980 | 68,817 (2.5D) | Active learning pool (`562 anybleed` coarse positive, `1,418 nobleed` coarse normal) |

---

## Baseline Training Pipeline (`deeplabv3_pipeline.ipynb`)

### Architecture & Uncertainty Readiness
- **Model:** DeepLabV3+ with ImageNet-pretrained `resnet34` encoder (**22,457,558 parameters**).
- **High-Resolution ASPP Bottleneck:** `encoder_output_stride = 8` and `decoder_atrous_rates = (6, 12, 18)` preserve $4\times$ more spatial resolution in the ASPP bottleneck (64×64 feature map) to resolve thin hemorrhages (SAH, EDH).
- **MC-Dropout Compliance:** ASPP decoder dropout (`decoder_dropout = 0.2`) verified at startup by `count_and_validate_dropout()` with a hard assertion ($p \ge 0.2$) and activated at inference via `enable_mc_dropout()` while keeping BatchNorm layers frozen in `eval()`.

### Imbalance-Aware Objective & Configuration

| Setting | Primary Baseline (`deeplabv3_pipeline.ipynb`) | Legacy Baseline (`deeplabv3_baseline_ce_dice.ipynb`) |
| :--- | :--- | :--- |
| **Encoder / Stride** | `resnet34` / `output_stride = 8` | `resnet34` / default |
| **Atrous Rates** | `(6, 12, 18)` | Default |
| **Decoder Dropout** | `0.2` (verified) | `0.2` |
| **Loss Function** | `0.5 * WeightedFocalCE(gamma=1.5)` + `4.0 * PerSliceFocalTversky(alpha=0.3, beta=0.7, gamma=1.33, excl. BG)` | `1.0 * WeightedCE` + `1.0 * MulticlassSoftDice` |
| **FG Dice Class Weights** | `[IPH: 1.0, SAH: 1.5, EDH: 5.0, SDH: 1.8, IVH: 1.2]` | Uniform foreground |
| **Minority Oversampling** | `EDH: 50.0, SDH: 8.0, SAH: 6.0, IVH: 2.5, IPH: 2.0, BG: 0.4` | Class-aware sampler |
| **Prediction Calibration** | Relative logits $\sigma(z_c - z_0)$ thresholds `{IPH: 0.50, SAH: 0.35, EDH: 0.30, SDH: 0.35, IVH: 0.45}` | Argmax |
| **Optimizer / Schedule** | AdamW (`lr=3e-4`, `wd=1e-4`), 3-ep linear warmup + cosine decay to `1e-6`, `grad_clip=1.0` | AdamW (`lr=3e-4`), CosineAnnealingLR |
| **Batch / Epochs / Patience** | `8` / `60` (early stopped at 46, best at **26**) / `20` | `8` / `35` (best at **19**) / — |
| **Precision / Seed** | Mixed precision (`fp16` AMP) / `42` | `42` |

> **Implementation note:** The earlier combined README summarized the Focal Tversky parameters as `(alpha=0.7, beta=0.3, gamma=1.5)`. The actual notebook code uses `TVERSKY_ALPHA = 0.3` (FP weight), `TVERSKY_BETA = 0.7` (FN weight — $2.33\times$ stronger penalty on missed bleeds), `TVERSKY_GAMMA = 1.33`, and `FOCAL_GAMMA = 1.5` (for the Focal CE term).

### Outputs Packaged by Kaggle Run
`deeplabv3_pipeline.ipynb` exports all artifacts in `outputs/` to `deeplabv3_kaggle_outputs.zip`:
- `outputs/checkpoints/best_model.pth` (best Macro Dice checkpoint)
- Per-class specialist checkpoints: `best_model_{iph,sah,edh,sdh,ivh}.pth`
- `outputs/metrics/validation_metrics.csv`
- `outputs/figures/` (training curves, confusion matrix, GT vs. prediction overlays)

---

## Active Learning Pipeline (`AL(DeepLab)_pipeline.ipynb`)

Implements the epistemic uncertainty-guided active learning loop on top of the Phase 2 DeepLabV3+ checkpoint (`outputs_kaggle/checkpoints/best_model.pth`):

1. **Unlabeled Pool Discovery:** Scans `Dataset/unlabeled/` (`anybleed` = 562 scans, `nobleed` = 1,418 scans; 68,817 total 2.5D slices).
2. **MC-Dropout Epistemic Scoring:** Runs `MCDropoutScorer` with $T=10$ stochastic forward passes (`probability_mode="softmax"`, AMP `fp16`, `batch_size=4`) with BatchNorm frozen in `eval()` mode. Computes predictive entropy $\mathcal{H}(\bar{p})$, BALD mutual information, and epistemic variance.
3. **Foreground-Only Spatial Aggregation:** Aggregates uncertainty strictly over the predicted lesion region ($\Omega_{\text{fg}}$) so dominant background voxels do not dilute lesion uncertainty.
4. **Quality Floors & Study Diversity Gates:**
   - HU pre-filter: skips empty calvarium slices (max Brain HU `< 60`)
   - Minimum predicted lesion area: `min_pred_area = 50` px
   - Minimum foreground entropy: `min_entropy = 0.10`
   - Study diversity cap: `max_slices_per_study = 2` slices per scan
5. **3-Band Stratified Query Selection:** Avoids the top-K entropy-ceiling artifact trap by allocating budget across three uncertainty bands (compared against `TopKSampler` and `RandomSampler`):
   - **Band A (High Uncertainty):** $\mathcal{H} \ge 0.50$
   - **Band B (Medium Uncertainty):** $0.30 \le \mathcal{H} < 0.50$
   - **Band C (Subtle / Boundary Uncertainty):** $0.10 \le \mathcal{H} < 0.30$
6. **Buffer-Preserved Fine-Tuning (`ActiveLearningManager`):** Rehearses an anti-forgetting memory buffer of **100 slices** from the initial training cohort (**60 rare lesion slices**) and fine-tunes at a low learning rate (`fine_tune_lr = 1e-5`, `fine_tune_epochs = 2`, `batch_size = 4`). Default loop configuration runs `rounds = 2` with `budget_per_round = 50`.
7. **Diagnostic Figures Saved to `outputs/active_learning/figures/`:**
   - `stratified_vs_topk.png`
   - `uncertainty_overlay.png`
   - `label_efficiency_curves.png`
   - `entropy_drift.png`

---

## Experimental Results

### 1. Held-Out Validation Set — Primary Baseline (`deeplabv3_pipeline.ipynb`)

Evaluated on **28 validation volumes (924 slices)** at best checkpoint (**Epoch 26**, early stopped at Epoch 46):

| Class ID | Class | Dice | IoU | Precision | Recall |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | `Background` | 0.9990 | 0.9980 | 0.9991 | 0.9989 |
| 1 | `IPH` | 0.8015 | 0.6688 | 0.8124 | 0.7909 |
| 2 | `SAH` | 0.3296 | 0.1973 | 0.2993 | 0.3668 |
| 3 | `EDH` | 0.0034 | 0.0017 | 0.0053 | 0.0025 |
| 4 | `SDH` | 0.4571 | 0.2963 | 0.4048 | 0.5250 |
| 5 | `IVH` | 0.6516 | 0.4833 | 0.6271 | 0.6781 |
| — | **Macro (5 Hemorrhage Classes, excl. BG)** | **0.4486** | **0.3295** | — | — |

### 2. Per-Class Specialist Checkpoints & Multi-Checkpoint Ensemble

| Class | Peak Checkpoint Epoch | Single-Model Peak Dice | Ensemble Dice | Ensemble IoU | Ensemble Precision | Ensemble Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `IPH` | 31 | 0.8156 | 0.8168 | 0.6903 | 0.7996 | 0.8348 |
| `SAH` | 29 | 0.3602 | 0.3530 | 0.2143 | 0.3270 | 0.3834 |
| `EDH` | 10 | 0.1006 | 0.1143 | 0.0606 | 0.1338 | 0.0997 |
| `SDH` | 26 | 0.4571 | 0.4499 | 0.2903 | 0.4066 | 0.5036 |
| `IVH` | 40 | 0.6907 | 0.6891 | 0.5256 | 0.7040 | 0.6748 |
| **Macro (excl. BG)** | — | — | **0.4846** | — | — | — |

### 3. Comparison vs. Legacy Baseline (`deeplabv3_baseline_ce_dice.ipynb`)

Evaluated on the same **28 validation volumes (924 slices)** at best checkpoint (**Epoch 19/35**):

| Model Variant | Macro Dice | Macro IoU | IPH | SAH | EDH | SDH | IVH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy (`Weighted CE + Soft Dice`) | 0.4534 | 0.3347 | 0.8115 | 0.4136 | **0.0000** | 0.3790 | 0.6630 |
| Primary (`Stride-8 + Focal Tversky`, Ep 26) | 0.4486 | 0.3295 | 0.8015 | 0.3296 | **0.0034** | 0.4571 | 0.6516 |
| Primary Specialist Ensemble | **0.4846** | — | **0.8168** | 0.3530 | **0.1143** | 0.4499 | **0.6891** |

Moving to Stride-8 ASPP with Per-Slice Focal Tversky eliminated the hard zero-Dice EDH collapse (reaching `0.1006` peak / `0.1143` ensemble Dice on EDH) and boosted SDH from `0.3790` to `0.4571`.

### 4. Active Learning Cached Run (`AL(DeepLab)_pipeline.ipynb`)

From the cached outputs embedded in the notebook:

- **Pool Scoring (`scores.parquet`):** `699` slices scored (`314 anybleed`, `385 nobleed`); **`306` slices (`43.8%`)** passed quality floor (`>= 50 px`, `H >= 0.10`) and study-cap eligibility.
- **Example Stratified Sample (`budget = 40`, across 12 scans):** Band A (`>= 0.50`): **11** slices | Band B (`0.30–0.50`): **11** slices | Band C (`0.10–0.30`): **18** slices.
- **Cached Benchmark History (`active_learning_history.csv`):**

| Round | Strategy | Total Annotated Slices | Macro Dice | EDH Dice | IPH Dice | IVH Dice |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | Active Learning (Stratified) | 0 | 0.4461 | 0.0034 | 0.7982 | 0.6489 |
| 0 | Random Selection (Control) | 0 | 0.4461 | 0.0034 | 0.7982 | 0.6489 |
| 1 | Active Learning (Stratified) | 10 | 0.4529 | 0.0086 | 0.7965 | 0.6529 |
| 1 | Random Selection (Control) | 10 | 0.4535 | 0.0060 | 0.7992 | 0.6545 |

---

## Setup & Usage

### Running the Primary Baseline on Kaggle (`deeplabv3_pipeline.ipynb`)
1. Set **Accelerator** to `GPU T4 x2` (or `GPU P100`) and enable **Internet** (installs `segmentation-models-pytorch` and `nibabel`).
2. Attach the `brain-ct-ich-dataset` input dataset under `/kaggle/input/`.
3. Run all cells. The notebook automatically discovers the dataset path, builds zero-leakage splits, trains for up to 60 epochs with early stopping, evaluates the validation set and specialist ensemble, and exports `deeplabv3_kaggle_outputs.zip`.

### Running the Active Learning Pipeline (`AL(DeepLab)_pipeline.ipynb`)
Required Python packages: `torch`, `numpy`, `pandas`, `nibabel`, `opencv-python`, `matplotlib`, `seaborn`, `tqdm`, `pyarrow` (for `scores.parquet`).

> **External local dependencies:** `AL(DeepLab)_pipeline.ipynb` is not fully standalone on this branch. Before running it, ensure your working directory contains:
> - Trained checkpoint at `outputs_kaggle/checkpoints/best_model.pth`
> - Dataset & splits at `Dataset/unlabeled/` (`anybleed/`, `nobleed/`) and `data_splits/{train_manifest,train_slices,val_manifest,dev_manifest}.csv`
> - Helper package modules imported by the notebook (not tracked in this branch): `src.models.deeplab`, `src.data.{unlabeled,dataset,transforms}`, and `src.active_learning.{uncertainty,pool_scorer,selector,loop,visualize}`.

---

## Contributors

- **Jyot Shah** ([@Jyot-Shah](https://github.com/Jyot-Shah))
- **Tamanna Chauhan** ([@tamcee](https://github.com/tamcee))
- **Tejashree Venkatesh** ([@tejashree2405](https://github.com/tejashree2405))
- **Bhavesh Shastri** ([@lazyGoliath](https://github.com/lazyGoliath))
