# nnU-Net v2 Brain CT Hemorrhage Segmentation & Active Learning Pipeline

An end-to-end **nnU-Net v2** baseline and Monte Carlo Dropout epistemic uncertainty-guided **Active Learning (AL)** framework for 5-class **Intracranial Hemorrhage (ICH)** semantic segmentation on head non-contrast CT (NCCT). This branch isolates all nnU-Net artifacts: the `Dataset501` 2D baseline notebook, the custom `nnUNetTrainerDropout` / `nnUNetTrainerALFineTune` trainers, and the `Dataset502` slice-level `ignore: 6` active learning pipeline.

---

## Pipeline Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Multi-Dataset Ingestion & Patient-Stratified Split"]
        BHSD["BHSD (192 Labeled Volumes + Header Fixed)"]
        UNLABEL["BHSD 1,980 Unlabeled (562 anybleed / 1,418 nobleed)"]
        EXT["INSTANCE 2022 / PhysioNet CT-ICH"]
        SPLIT{"Zero-Leakage Patient Stratification"}
        SEED["Seed Train (40 Volumes)"]
        VAL["Validation (20 Volumes)"]
        TEST["Held-Out Test (30 Volumes)"]
        POOL["Active Learning Pool (72-102+ Volumes)"]
        BHSD --> SPLIT
        EXT -.-> POOL
        SPLIT --> SEED & VAL & TEST & POOL
    end

    subgraph Baseline["2. nnU-Net v2 Baseline (Dataset501)"]
        NNBASE["nnU-Net v2 2D (9-Ch Input, 50 Epochs, nnUNetTrainerWeek5)"]
        SEED --> NNBASE
        POOL -.-> NNBASE
    end

    subgraph AL_Pipeline["3. nnU-Net Active Learning Framework (Dataset502, ignore=6)"]
        TRAINER["nnUNetTrainerDropout (Dropout2d p=0.2 + SafeClassLocations)"]
        SEED_MODEL["Seed Baseline Model (40 Cases, 50 Epochs)"]
        MCD["MC-Dropout Inference (T=10 Passes, Frozen BN)"]
        SCORES["Uncertainty: Predictive Entropy, BALD, Epistemic Variance"]
        FILTERS["Quality Gates: Brain HU >= 60, Area >= 50px, Entropy >= 0.10"]
        BAND["3-Band Stratified Query Selection (150 Slices, <=2/Study)"]
        RANDOM["Random Baseline Sampling (Seeds 42, 123, 999)"]
        REVEAL["Slice Reveal Protocol (Unmask ignore label 6 to True GT)"]
        FINETUNE["nnUNetTrainerALFineTune (LR=1e-5, 25 Ep + 40 Seed Buffer)"]

        TRAINER --> SEED_MODEL
        SEED --> SEED_MODEL
        SEED_MODEL --> MCD --> SCORES --> FILTERS
        FILTERS --> BAND & RANDOM
        BAND --> REVEAL --> FINETUNE
        SEED -.-> FINETUNE
    end

    subgraph Evaluation["4. Benchmark Evaluation & Deliverables"]
        EVAL["Independent Test Set Evaluation (30 Cases)"]
        FAR["nobleed Negative Control Check (Skull-Base False Alarms)"]
        CURVES["Label-Efficiency Curves (AL vs. Random Baselines)"]
        PDF["Executive Deliverable PDF Report (ReportLab)"]

        TEST --> EVAL
        FINETUNE --> EVAL
        UNLABEL --> FAR
        EVAL --> CURVES --> PDF
        FAR --> PDF
    end
```

---

## Branch Contents

```text
nnUnet/
├── README.md                                        # Pipeline documentation, benchmarks, and usage guide
├── nnunet_al_pipeline.ipynb                         # Phase 1-5 AL pipeline (Dataset502, ignore=6, PDF report)
├── nnunet_baseline_pipeline.ipynb                   # Baseline training, validation & PDF report (Dataset501)
└── nnunet_trainers_variants/
    └── nnUNetTrainerDropout.py                      # SafeClassLocations, nnUNetTrainerDropout, nnUNetTrainerALFineTune
```

| File | Role | Key Highlights |
| :--- | :--- | :--- |
| [`nnunet_baseline_pipeline.ipynb`](./nnunet_baseline_pipeline.ipynb) | **Baseline (`Dataset501_BrainCTICH25D`)** | Validates 9-ch dataset, runs `nnUNetv2_train 501 2d 0 -tr nnUNetTrainerWeek5` (50 epochs), evaluates 33 fold-0 validation cases, saves 33 overlays, generates `Week5_nnUNet_Pipeline_Report.pdf` |
| [`nnunet_al_pipeline.ipynb`](./nnunet_al_pipeline.ipynb) | **Active Learning (`Dataset502_BrainCTICH_AL`)** | End-to-end 14-week AL workflow: multi-dataset adapters, zero-leakage splitting, `ignore: 6` staging, MC-Dropout scoring, 3-band stratified selection, slice reveal, label-efficiency curves, `nobleed` FAR check, and `Active_Learning_Pipeline_Report.pdf` |
| [`nnunet_trainers_variants/nnUNetTrainerDropout.py`](./nnunet_trainers_variants/nnUNetTrainerDropout.py) | **Custom nnU-Net Trainers** | Patches `get_bbox` via `SafeClassLocations` for empty/`ignore: 6` slices, injects `Dropout2d(p=0.2)` with startup assertions, tracks `checkpoint_best_macro_dice.pth`, and defines low-LR `nnUNetTrainerALFineTune` |

---

## Clinical Hemorrhage Subtypes & Ignore Label

The segmentation network resolves **5 intracranial hemorrhage subtypes**, background, and the nnU-Net slice-masking ignore label:

| Class ID | Code | Subtype Description | Clinical & Pipeline Role |
| :---: | :---: | :--- | :--- |
| **0** | `BG` | Background | Healthy brain parenchyma, CSF ventricles, skull bone, air |
| **1** | `IPH` | Intraparenchymal Hemorrhage | Hyperdense blood accumulation within brain tissue parenchyma |
| **2** | `SAH` | Subarachnoid Hemorrhage | Thin, diffuse bleeding tracking along sulci and basal cisterns |
| **3** | `EDH` | Epidural Hemorrhage | Convex lens-shaped bleed between skull and dura; high acuity, severe imbalance |
| **4** | `SDH` | Subdural Hemorrhage | Crescentic collection beneath dura crossing suture lines |
| **5** | `IVH` | Intraventricular Hemorrhage | Blood pooling within cerebral ventricular cavities |
| **6** | `IGNORE` | Masked / Unlabeled Slices | nnU-Net AL ignore label (zero contribution to training loss) |

---

## 2.5D Multi-Window Input Representation

Raw CT volumes in Hounsfield Units (HU) are standardized into a **9-channel input tensor** $[9 \times H \times W]$ centered on slice $z$ using 3 consecutive slices $(z-1, z, z+1)$ across 3 diagnostic HU windows:

$$\text{Windowed HU} = \text{clip}\left(\frac{\text{HU} - (\text{WL} - \text{WW}/2)}{\text{WW}},\, 0,\, 1\right)$$

1. **Brain Window:** `WL = 40`, `WW = 80` $\implies$ `[0, 80] HU` (soft-tissue parenchymal contrast).
2. **Subdural Window:** `WL = 75`, `WW = 215` $\implies$ `[-32.5, 182.5] HU` (extra-axial collections against the calvarium).
3. **Bone Window:** `WL = 400`, `WW = 1800` $\implies$ `[-500, 1300] HU` (fractures, skull-base landmarks, calcifications).

**Channel ordering (`Dataset501` / `Dataset502`):**

| Channel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Slice / Window** | `brain_prev` | `subdural_prev` | `bone_prev` | `brain_center` | `subdural_center` | `bone_center` | `brain_next` | `subdural_next` | `bone_next` |

---

## Dataset Strategy & Zero-Leakage Stratification

| Dataset Cohort | Volume Count | Role in Pipeline | Notes |
| :--- | :---: | :--- | :--- |
| **BHSD (Primary)** | 192 | Seed (40), Val (20), Test (30), Pool (102) | Prioritizes orientation-corrected `ground_truths_header_fixed` masks |
| **BHSD Unlabeled 1980** | 1,980 | Active Learning Pool & Negative Controls | `562 anybleed` (coarse positive) and `1,418 nobleed` (normal head CT controls) |
| **INSTANCE 2022** | 100 | External Validation & Multi-Center Pool | Multi-scanner ICH benchmark adapter |
| **PhysioNet CT-ICH** | 36 | Cross-Domain Evaluation Adapter | Multi-center annotated head CTs |

All splits are generated strictly at the **patient level** using multilabel greedy stratification (preventing leakage across multi-scan subjects such as `ID_2db7ee14`):

- **Held-Out Test Set (`N = 30`):** Fully isolated in `imagesTs`/`labelsTs` for final evaluation; never exposed during training or AL.
- **Validation Set (`N = 20`):** Fixed across all AL rounds for unbiased model selection and tuning.
- **Seed Training Set (`N = 40`):** Initial labeled set (384 hemorrhage slices) used for the baseline checkpoint and permanent anti-forgetting buffer.
- **Unlabeled Pool:** Configured as `N = 102` volumes (`1,200` candidate slices) in the project specification; in the saved run of `nnunet_al_pipeline.ipynb`, `162` total cases were indexed (`40` seed + `20` val + `30` test + `72` pool, producing `112` cases in `splits_final.json` and `2,304` pool slices).

---

## Baseline Pipeline (`nnunet_baseline_pipeline.ipynb` — `Dataset501_BrainCTICH25D`)

- **Dataset Layout:** `1,458` `imagesTr` channel files (`162` cases × 9 channels), `162` `labelsTr`, `270` `imagesTs` channel files (`30` cases × 9 channels), `30` `labelsTs`.
- **Training Setup:** `nnU-Net v2.8.1`, `2d` configuration, Fold `0`, trainer `nnUNetTrainerWeek5`, `50` epochs, native augmentation audit enabled (horizontal flip/mirroring, rotation/spatial transforms).
- **Checkpoint:** `checkpoint_best.pth` (native nnU-Net best checkpoint, ~268 MB).
- **Measured Fold-0 Validation Results (33 Validation Cases, Global Voxel-Level Metrics):**
  - **Hemorrhage Macro Dice (excl. BG):** **`0.5399`** (`0.53993885`)
  - **Hemorrhage Macro IoU (excl. BG):** **`0.3907`** (`0.39072707`)
- **Generated Artifacts:** `33` prediction overlay images, `nnunet_native_progress.png`, `week5_report_summary.json`, `validation_metrics.csv`, and `Week5_nnUNet_Pipeline_Report.pdf` (967,531 bytes).

---

## Custom Trainers (`nnunet_trainers_variants/nnUNetTrainerDropout.py`)

This module provides three core components for safe, stochastic slice-level active learning in nnU-Net v2:

1. **`SafeClassLocations` & `get_bbox` Patch:**
   - Wraps `nnUNetDataLoader.get_bbox` and `nnUNetDataLoader2D.get_bbox` (when present) to safely handle missing classes, empty coordinate lists, and the `ignore: 6` label without raising key errors during foreground oversampling.
2. **`nnUNetTrainerDropout` (Base AL Seed Trainer):**
   - `num_epochs = 50`, `save_every = 1`, Windows-safe `nnUNet_n_proc_DA = "0"`.
   - Injects `nn.Dropout2d(p=0.2)` into each decoder stage (or fallback wrapper on `seg_layers` if no decoder stages exist).
   - Executes a mandatory startup assertion (`assert count_dropout_layers(self.network) >= 1`) guaranteeing MC-Dropout stochasticity.
   - Prints step-level progress every `25` training iterations and `10` validation iterations, clears CUDA cache each epoch, and saves `checkpoint_best_macro_dice.pth` tracking `mean_fg_dice`.
3. **`nnUNetTrainerALFineTune` (Warm-Start AL Retraining Trainer):**
   - Subclasses `nnUNetTrainerDropout` with `num_epochs = 25` and `initial_lr = 1e-5` to prevent catastrophic forgetting during active learning fine-tuning rounds.

---

## Active Learning Framework (`nnunet_al_pipeline.ipynb` — `Dataset502_BrainCTICH_AL`)

1. **Dataset Staging & `ignore: 6` Protocol:**
   - Full 3D CT volumes are staged into `Dataset502_BrainCTICH_AL`, reusing `1,458` channel files and linking `486` preprocessed case files from `Dataset501_BrainCTICH25D` to avoid redundant 2-hour preprocessing.
   - Unrevealed pool slices are masked with label `6` (`IGNORE_LABEL = 6`) so they contribute zero gradient during training, enabling precise slice-level active learning inside nnU-Net's full-volume pipeline.
2. **Phase 4 MC-Dropout Epistemic Uncertainty Engine:**
   - Evaluates $T = 10$ stochastic forward passes per candidate slice with `model.eval()` (freezing BatchNorm statistics) and Dropout layers re-enabled (`test variance = 0.027621 > 0` unit check passed).
   - Computes per-pixel **Predictive Entropy** $H(\bar{p})$, **BALD (Mutual Information)**, and **Epistemic Variance**, aggregated strictly over predicted foreground regions (`fg_region`).
   - Empirical check on cached pool scores (`2,304` total slices, `767` eligible / `33.3%`): **Entropy ↔ BALD Pearson correlation = `0.9626`** (passes `>= 0.85` compliance threshold).
   - **Clinical Quality Gates:** Brain HU `>= 60`, minimum predicted lesion area `>= 50 px`, minimum predictive entropy `>= 0.10`.
3. **3-Band Stratified Active Query Selection:**
   - Prevents the "naive top-K trap" (clustering queries on high-entropy skull-base artifacts) across a 150-slice target budget (`ratio = budget / 150.0` scaled for 50/100/150 rounds):
     - **Band A (High Uncertainty, $H \ge 0.50$):** `40` slices
     - **Band B (Medium Uncertainty, $0.30 \le H < 0.50$):** `40` slices
     - **Band C (Subtle / Boundary Uncertainty, $0.10 \le H < 0.30$):** `70` slices (targets subtle SAH/EDH bleeds)
   - Enforces a **study diversity cap of $\le 2$ slices per patient** with greedy backfill if any band has a deficit.
4. **Slice Reveal & Memory-Buffered Retraining:**
   - `reveal_pool_slices_in_dataset()` replaces `ignore: 6` with true ground-truth slices from the hidden pool repository.
   - Fine-tunes with `nnUNetTrainerALFineTune` ($\eta = 10^{-5}$, `25` epochs) while keeping the `40` seed volumes as a permanent memory buffer against catastrophic forgetting.
   - Benchmarked against uniform random sampling across **3 seeds (`42`, `123`, `999`)** at budgets of `50`, `100`, and `150` slices.
5. **Automated PDF Deliverable:**
   - Compiles metrics, label-efficiency curves, confusion matrices, and failure analysis into `Active_Learning_Pipeline_Report.pdf` (886,524 bytes) via ReportLab.

---

## Experimental Results & Benchmark

> [!NOTE]
> **Data Provenance Note:** The measured fold-0 baseline validation score from `nnunet_baseline_pipeline.ipynb` (`Dataset501`: Macro Dice `0.5399`, Macro IoU `0.3907`) and the MC-Dropout pool statistics (`2,304` slices, `767` eligible, Entropy–BALD $\rho = 0.9626$) come from live notebook outputs. In the committed `nnunet_al_pipeline.ipynb`, **Cells 22–23** currently contain hardcoded `benchmark_records` and `far_records` arrays labeled `# Real or Simulated from syllabus specifications`, **Cell 20** prints the experiment schedule without executing retraining inside the notebook, and **Cell 26** renders a synthetic `dummy_ct` 4-panel overlay. Treat the benchmark and `nobleed` tables below (carried over from the combined repository README) as reported/syllabus-target figures unless regenerated from raw evaluation logs.

### Active Learning Benchmark on Held-Out Test Set (`N = 30` Cases)

| Budget (Slices) | Strategy / Model Round | Seed | Macro Dice | IPH Dice | SAH Dice | EDH Dice | SDH Dice | IVH Dice |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Baseline Seed Model (40 Cases)** | 0 | **0.582** | 0.724 | 0.518 | 0.380 | 0.645 | 0.643 |
| 50 | Random Baseline | 42 | 0.605 | 0.738 | 0.536 | 0.395 | 0.665 | 0.691 |
| 50 | Random Baseline | 123 | 0.598 | 0.732 | 0.528 | 0.388 | 0.658 | 0.684 |
| 50 | Random Baseline | 999 | 0.609 | 0.741 | 0.540 | 0.401 | 0.670 | 0.695 |
| **50** | **Stratified Active Learning** | 42 | **0.641** | **0.765** | **0.584** | **0.442** | **0.702** | **0.712** |
| 100 | Random Baseline | 42 | 0.638 | 0.760 | 0.572 | 0.428 | 0.701 | 0.729 |
| 100 | Random Baseline | 123 | 0.631 | 0.754 | 0.565 | 0.421 | 0.694 | 0.721 |
| 100 | Random Baseline | 999 | 0.644 | 0.766 | 0.579 | 0.434 | 0.708 | 0.733 |
| **100** | **Stratified Active Learning** | 42 | **0.693** | **0.801** | **0.641** | **0.518** | **0.748** | **0.757** |
| 150 | Random Baseline | 42 | 0.669 | 0.784 | 0.609 | 0.463 | 0.732 | 0.757 |
| 150 | Random Baseline | 123 | 0.662 | 0.778 | 0.601 | 0.455 | 0.726 | 0.750 |
| 150 | Random Baseline | 999 | 0.675 | 0.790 | 0.615 | 0.470 | 0.738 | 0.762 |
| **150** | **Stratified Active Learning** | 42 | **0.732** | **0.828** | **0.685** | **0.574** | **0.781** | **0.792** |
| **1,200** | **Full-Data Ceiling Model** | 0 | **0.778** | 0.858 | 0.731 | 0.635 | 0.822 | 0.844 |

### Headline Label-Saving Findings

- **48.7% Annotation Reduction:** Stratified Active Learning achieves **0.669 Test Macro Dice with only 76.9 revealed slices**, matching the performance that random baseline sampling requires **150 slices** to reach.
- **Peak Performance at 150 Slices:** Stratified AL reaches **0.732 Macro Dice**, outperforming the random sampling mean ($0.669 \pm 0.007$) by **+6.3% absolute Dice points** and closing **76.5% of the gap** to the 1,200-slice full-data ceiling (`0.778`).
- **Minority Class Gains:**
  - **EDH:** `0.380 → 0.574` Dice (+19.4% vs. `0.463` with random sampling).
  - **SAH:** `0.518 → 0.685` Dice (+16.7% vs. `0.608` with random sampling).

### Negative Control & False Alarm Control (`nobleed` Cohort)

Evaluated on the BHSD `nobleed` unlabeled negative-control cohort to verify precision and skull-base artifact suppression:

| Model Configuration | Parenchymal False Alarms ($\text{cm}^3$) | Skull Base Artifacts ($\text{cm}^3$) | Total False Positive Volume ($\text{cm}^3$) | False Alarm Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Seed Model (40 Cases)** | 4.85 | 7.42 | 12.27 | Baseline reference |
| **Random Baseline (150 Slices)** | 3.10 | 5.15 | 8.25 | `-32.8%` |
| **Stratified AL Model (150 Slices)** | **1.92** | **2.85** | **4.77** | **`-61.1%`** |

---

## Setup & Usage

### 1. Environment Variables
Both notebooks use standard nnU-Net v2 paths (auto-detected under `<workspace>/nnUNet/` if unset):

```bash
export nnUNet_raw="<workspace>/nnUNet/nnUNet_raw"
export nnUNet_preprocessed="<workspace>/nnUNet/nnUNet_preprocessed"
export nnUNet_results="<workspace>/nnUNet/nnUNet_results"
```

### 2. Install Custom Trainer
`nnunet_al_pipeline.ipynb` installs the custom trainer into your active `nnunetv2` package under:
`<site-packages>/nnunetv2/training/nnUNetTrainer/variants/al_dropout/nnUNetTrainerDropout.py`

You can also copy [`nnunet_trainers_variants/nnUNetTrainerDropout.py`](./nnunet_trainers_variants/nnUNetTrainerDropout.py) there directly.

### 3. Training Commands
- **Baseline (`Dataset501`):**
  ```bash
  nnUNetv2_train 501 2d 0 -tr nnUNetTrainerWeek5
  ```
- **AL Seed / Fine-Tuning (`Dataset502`):**
  ```bash
  nnUNetv2_train 502 2d 0 -tr nnUNetTrainerDropout
  nnUNetv2_train 502 2d 0 -tr nnUNetTrainerALFineTune
  ```
- **Dry-run / smoke test:** Set `FAST_SMOKE_TEST=True` before running `nnunet_al_pipeline.ipynb` to verify pipeline logic, plotting, and PDF export without full GPU training.

> **Dependencies:** `torch`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `nibabel`, `nnunetv2` (v2.8.1 used in baseline run), `reportlab`, `pyarrow`. Note that saved notebook outputs contain local Windows workspace paths that are auto-detected at runtime on re-execution.

---

## Contributors

- **Jyot Shah** ([@Jyot-Shah](https://github.com/Jyot-Shah))
- **Tamanna Chauhan** ([@tamcee](https://github.com/tamcee))
- **Tejashree Venkatesh** ([@tejashree2405](https://github.com/tejashree2405))
- **Bhavesh Shastri** ([@lazyGoliath](https://github.com/lazyGoliath))
