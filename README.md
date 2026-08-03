# Evaluating Lightweight Domain Adaptation Strategies for Robust Plant Disease Detection

This repository contains the complete implementation, experimental evaluation framework, and thesis outputs for the study on transferring deep learning models for plant disease detection from laboratory environments (Source Domain) to real-world field settings (Target Domain).

---

## 📌 Project Overview
- **Source Domain**: `PlantVillage` Dataset (Controlled lab conditions, clean backgrounds, high resolution).
- **Target Domain**: `PlantDoc` Dataset (Real-world fields, noisy backgrounds, variable lighting/shadows).
- **Goal**: Minimize the performance gap (Domain Shift) using lightweight domain adaptation strategies on a resource-constrained backbone (`MobileNetV2`).

---

## 📂 Project Folder Structure
```
.
├── .venv/                      # Python virtual environment (ignored in git)
├── requirements.txt            # Python package dependencies
├── README.md                   # Project documentation and phase status tracker (this file)
└── PlantDiseaseProject/        # Main project subdirectory
    ├── datasets/               # Symlinks or local directories for dataset splits
    │   ├── PlantVillage/
    │   │   ├── train/          # 70% of source domain data (8 classes)
    │   │   ├── val/            # 15% of source domain data (8 classes)
    │   │   └── test/           # 15% of source domain data (8 classes)
    │   └── PlantDoc/
    │       └── test/           # 100% target domain data for testing (8 classes)
    ├── models/                 # Saved weights (.pth) for each experimental phase
    │   ├── baseline/
    │   ├── augmentation/
    │   ├── finetune/
    │   ├── fmda/
    │   ├── msun/
    │   └── hybrid/
    ├── results/                # Generated tables, curves, heatmaps, and stats
    │   ├── confusion_matrices/
    │   ├── roc_curves/
    │   ├── gradcam/
    │   ├── metrics/
    │   └── comparison_tables/
    ├── notebooks/              # Jupyter notebooks for exploratory analysis and visualization
    ├── src/                    # Core source code files
    │   ├── data_loader.py      # Data reading, split utilities, and PyTorch loaders
    │   ├── preprocessing.py    # Normalization, resizing, and domain augmentations
    │   ├── train.py            # Generic training loops, optimizers, and schedulers
    │   ├── evaluate.py         # Inference pipeline, latency profiling, metrics reporting
    │   ├── gradcam.py          # Visual explainability activation map generator
    │   └── utils.py            # Logging configurations, directory management, and statistical tests
    ├── logs/                   # Folder where system and training execution logs are saved
    ├── thesis_outputs/         # Folder containing compiled PDF reports and charts
    ├── generate_report.py      # Script to build dissertation evaluation plan PDF report
    ├── download_datasets.py    # Script to download and structure the dataset
    └── update_progress.py      # CLI utility to automatically advance and log project phases
```

---

## 🗓️ Phase-by-Phase Step-by-Step Approach

### Phase 1: Environment & Workspace Initialization
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-06-24T15:23:45+0530
- **Description**: Setup directory trees, establish code structure placeholders, write the documentation, and install dependencies.
- **Log Location**: `logs/phase1_initialization.log`

---

### Phase 2: Data Preprocessing & Validation
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-07-03T12:56:36+0530
- **Description**: Configure image transformations, normalize source/target domains, crop leaves, and split datasets.
- **Tasks**:
  - [x] Download, filter, and structure the source (PlantVillage) and target (PlantDoc) dataset splits using `download_datasets.py`.
  - [x] Build dataset loader classes in `src/data_loader.py` supporting `PlantVillage` and `PlantDoc`.
  - [x] Implement standard preprocessing (resize to 224x224, normalization to ImageNet stats) in `src/preprocessing.py`.
  - [x] Validate class balancing and write dataset audit log (completed via `exploratory_analysis.ipynb`).
- **Log Location**: `logs/phase2_data_prep.log`

---

### Phase 3: Baseline Model Development
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-07-03T13:03:13+0530
- **Description**: Initialize the pretrained `MobileNetV2` backbone, modify classification head for 8 classes, and train on the Source Domain.
- **Tasks**:
  1. Freeze feature extraction layers, replace classifier head in `src/train.py`.
  2. Train baseline model on `PlantVillage` train split.
  3. Perform hyperparameter tuning on validation split (learning rate, weight decay, epoch schedules).
- **Log Location**: `logs/phase3_baseline_train.log`

---

### Phase 4: Domain Shift Quantification
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-07-03T13:07:32+0530
- **Description**: Run inference of baseline model on target field images to establish the performance baseline and measure drop.
- **Tasks**:
  1. Test model on `PlantVillage` test split (expected ~97% accuracy).
  2. Test model on `PlantDoc` field test split (expected ~68% accuracy).
  3. Calculate Domain Shift = $Accuracy_{Lab} - Accuracy_{Field}$.
- **Log Location**: `logs/phase4_domain_shift.log`

---

### Phase 5: Domain Adaptation Experiments
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-07-10T14:57:33+0530
- **Description**: Develop and execute the domain adaptation strategies sequentially.
- **Experiments**:
  - **Exp 1: Data Augmentation**: Color jittering, Gaussian blur, random rotations, shadows to match field noise.
  - **Exp 2: Fine-Tuning**: Adapt the baseline model on a 20% subset of target `PlantDoc` images.
  - **Exp 3: Background Recomposition**: Segregate foreground leaves, place on field backgrounds.
  - **Exp 4: Few-Shot Metric DA (FMDA)**: Train metric learning head using 10-20 images per class.
  - **Exp 5: Multi-Representation Subdomain Adaptation (MSUN)**: Joint subdomain feature alignment.
  - **Exp 6: CNN + MViT + Wasserstein DA**: Hybrid vision transformer with adversarial Wasserstein distance.
- **Log Location**: `logs/phase5_experiments.log`

---

### Phase 6: System Verification & Testing
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-07-10T14:57:39+0530
- **Description**: Run validation tests across unit, integration, explainability (Grad-CAM), and performance metrics.
- **Tasks**:
  1. Unit tests on loaders and augmentations.
  2. Run Explainability tests (Grad-CAM visual check to verify focus on lesions vs backgrounds).
  3. Measure latency (ms/image), parameter count, and size (MB) for resource efficiency analysis.
- **Log Location**: `logs/phase6_testing.log`

---

### Phase 7: Statistical Validation & Thesis Reporting
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-07-03T15:13:48+0530
- **Description**: Execute paired t-tests to evaluate performance changes, compile final performance comparison table, and generate visual charts.
- **Log Location**: `logs/phase7_stats_validation.log`

---

### Phase 8: Final Dissertation Document Compilation
- **Status**: `[COMPLETED]`
- **Updated At**: 2026-07-03T15:14:38+0530
- **Description**: Generate the full thesis chapter as a PDF containing methodology, diagrams, Gantt chart, metrics, and comparisons.
- **Log Location**: `logs/phase8_compilation.log`

---

## 🛠️ How to Update Progress & Generate Logs
To advance a phase and update the status in this README automatically:
```bash
python3 update_progress.py --phase <1-8> --status <pending|in_progress|completed>
```
*This updates the README file, updates timestamps, and creates logs under `logs/` reporting execution status changes.*
