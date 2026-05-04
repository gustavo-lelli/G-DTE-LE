# G-DTE: Hierarchical Classification of Transposable Elements

Code and datasets for the paper **"Global Deep-Tree Ensembles with Leaf Embeddings for Hierarchical Classification of Transposable Elements"** (BRACIS 2026).

## Repository Structure

```
G-DTE/
├── data/
│   ├── class_mapping.json                     # 4-level TE hierarchy (42 leaf classes)
│   ├── dataset_filtered.csv                   # Primary dataset
│   ├── mips_final_preprocessed.csv            # MIPS dataset
│   ├── repbase_final_preprocessed.csv         # Repbase dataset
│   └── mips_repbase_final_preprocessed.csv    # MIPS + Repbase combined
└── DTE/
    ├── run_and_report.py                      # Run all experiments and generate CSV tables
    ├── DTE.py                                 # Core Deep Tree Ensemble framework
    ├── HierarchicalEvaluator.py               # Evaluation metrics
    ├── TEFeatures.py                          # Tree Embedding feature generator
    ├── OSFeatures.py                          # Output Space feature generator
    ├── Hierarchy.py                           # Hierarchy utilities
    ├── DTEHierarchical_LCL.py                 # Local Classifier per Level
    ├── DTEHierarchical_LCPNB.py              # Local Classifier per Parent Node/Branch
    ├── mainTE_Flat.py                         # DTE Global (flat) experiment
    ├── mainTE_Flat_new.py                     # DTE Flat (improved) experiment
    ├── mainTE_LCL.py                          # DTE-LCL experiment
    ├── mainTE_LCPNB.py                        # DTE-LCPNB experiment
    ├── mainRF_Flat.py                         # Random Forest flat baseline
    └── mainRF_Global.py                       # Random Forest global baseline
```

## Requirements

- Python 3.10+
- Git LFS (for downloading datasets — see below)

```bash
pip install -r requirements.txt
```

## Cloning with Datasets

The CSV datasets are tracked via Git LFS. Make sure `git-lfs` is installed before cloning:

```bash
git lfs install
git clone <repo-url>
```

If you already cloned without LFS, run `git lfs pull` to fetch the dataset files.

## Datasets

All datasets use k-mer features (1-mer to 4-mer frequencies) extracted from TE sequences. Labels follow a 4-level hierarchy: **Class → Subclass → Order → Superfamily** (42 leaf classes). The class hierarchy is defined in `data/class_mapping.json`.

| File | Description |
|------|-------------|
| `aptedb.csv` | Primary dataset used in the paper |
| `mips_final_preprocessed.csv` | MIPS benchmark dataset |
| `repbase_final_preprocessed.csv` | Repbase benchmark dataset |
| `mips_repbase_final_preprocessed.csv` | Combined MIPS + Repbase |

## Running Experiments

`run_and_report.py` runs all method variants for the provided datasets and writes CSV result tables to `DTE/reports/`.

```bash
cd DTE/

# Single dataset
python run_and_report.py --datasets ../data/aptedb.csv

# All datasets
python run_and_report.py --datasets \
    ../data/aptedb.csv \
    ../data/mips_final_preprocessed.csv \
    ../data/repbase_final_preprocessed.csv \
    ../data/mips_repbase_final_preprocessed.csv

# Skip experiments that already produced output
python run_and_report.py --skip-existing --datasets ../data/aptedb.csv
```

### Output

For each dataset, three CSV files are written to `DTE/reports/`:

| File | Contents |
|------|----------|
| `results_{dataset}.csv` | Mean ± std per method per metric |
| `results_{dataset}_folds.csv` | Per-fold raw values |
| `timing_{dataset}.csv` | Train/predict/total time per method |

### Running a Single Method

```bash
cd DTE/
python mainTE_LCPNB.py --dataset ../data/dataset_filtered.csv --te --os --lo
```

Common flags: `--te` (Tree Embedding features), `--os` (Output Space features), `--lo` (leaves-only prediction).

## Methods

| Method | Script | Description |
|--------|--------|-------------|
| **RF Flat** | `mainRF_Flat.py` | Random Forest flat baseline |
| **RF Global** | `mainRF_Global.py` | Random Forest global baseline |
| **DTE Global** | `mainTE_Flat.py` | Single DTE on all 42 superfamilies |
| **DTE Flat** | `mainTE_Flat_new.py` | DTE flat with improved one-hot encoding |
| **DTE-LCL** | `mainTE_LCL.py` | One DTE per hierarchy level (top-down, 4 models) |
| **DTE-LCPNB** | `mainTE_LCPNB.py` | One DTE per parent node (specialized per branch) |

All DTE methods support three feature configurations via flags: `--os` (output space only), `--te --os` (tree embedding + output space), `--te --os --lo` (with leaves-only prediction).

## Evaluation

Results use 5-fold stratified cross-validation. Metrics include hierarchical precision (hP), coverage (hC), F-measure (hF), AUROC, AUPRC, weighted AUPRC, and pooled AUPRC, evaluated at leaf nodes.
