from HierarchicalEvaluator import HierarchicalEvaluator
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
import argparse
import json
import os
import time
from Hierarchy import Hierarchy

def keep_deepest_valid_onehot(y_combined, y_original):
    """
    y_combined: one-hot DF with columns ordered from shallow → deep
    y_original: DF with class_code1 … class_codeN (with -1 for missing levels)
    """
    out = pd.DataFrame(0, index=y_combined.index, columns=y_combined.columns)

    # number of hierarchy levels
    hierarchy_levels = y_original.shape[1]

    # iterate rows
    for i in range(len(y_original)):
        # 1. find deepest non -1 level
        deepest_level = None
        for lvl in range(hierarchy_levels, 0, -1):
            if y_original.iloc[i, lvl - 1] != -1:
                deepest_level = lvl
                break

        # 2. find the one-hot column for that deepest class
        deepest_class = int(y_original.iloc[i, deepest_level - 1])
        col_name = f"level_{deepest_level}_class_{deepest_class}"

        # 3. set only that column to 1
        if col_name in out.columns:
            out.loc[i, col_name] = 1

    return out

def extract_hierarchy_structure(y_data):
    """Extract hierarchy structure using class_mapping.json or fallback."""
    class_mapping_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'class_mapping.json')
    if os.path.exists(class_mapping_path):
        print("Using official class mapping for hierarchy structure")
        print(class_mapping_path)
        with open(class_mapping_path, 'r') as f:
            class_mapping = json.load(f)
        hierarchy_structure = {}
        coded_data = {name: [int(x) for x in code.split('/')] for name, code in class_mapping.items()}
        for level in range(1, 4):
            level_mapping = {}
            for name, levels in coded_data.items():
                if len(levels) > level:
                    parent = float(levels[level-1])
                    child = float(levels[level])
                    level_mapping.setdefault(parent, set()).add(child)
            if level_mapping:
                hierarchy_structure[level] = {p: sorted(c) for p, c in level_mapping.items()}
        return hierarchy_structure
    else:
        print("Warning: class_mapping.json not found, using data-based extraction")
        hierarchy_structure = {}
        class_columns = [col for col in y_data.columns if "class_code" in col]
        for level in range(1, len(class_columns)):
            parent_col = class_columns[level - 1]
            child_col = class_columns[level]
            level_mapping = {}
            for parent, children in y_data.groupby(parent_col)[child_col].unique().items():
                level_mapping[float(parent)] = sorted([float(c) for c in children])
            if level_mapping:
                hierarchy_structure[level] = level_mapping
        return hierarchy_structure

# ---------------------------------------------------------
# ARGUMENT PARSER (DTE args removed)
# ---------------------------------------------------------
parser = argparse.ArgumentParser(description="Run Global RF baseline classifier")
parser.add_argument("--dataset", type=str, required=True, help="Path to the CSV dataset")
parser.add_argument("--leaves_only", "--lo", action="store_true", help="Use only leaf nodes")
args = parser.parse_args()

leaves_only = args.leaves_only

# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------
dataset = pd.read_csv(args.dataset)

X = dataset.drop([t for t in dataset.columns if "class_code" in t], axis=1)
for col in ["Protein accession", "nameseq", "id"]:
    if col in X.columns:
        X = X.drop([col], axis=1)

y = dataset[[t for t in dataset.columns if "class_code" in t]]
hierarchy = Hierarchy(y)
class_columns = [col for col in y.columns if "class_code" in col]
hierarchy_levels = len(class_columns)

print(f"Dataset shape: X={X.shape}, y={y.shape}")
print(f"Hierarchy levels: {hierarchy_levels}")
print(f"Class columns: {class_columns}")

hierarchy_structure = extract_hierarchy_structure(y)
print(f"Hierarchy structure: {len(hierarchy_structure)} transitions detected")

most_specific_level = f"class_code{hierarchy_levels}"
stratify_column = y[most_specific_level]

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
fold_results = []
fold_times = []

evaluator = HierarchicalEvaluator()

print(f"\nConfiguration: Leaves-only={leaves_only}")

# ---------------------------------------------------------
# MAIN CROSS-VALIDATION LOOP
# ---------------------------------------------------------
for idx, (train_index, test_index) in enumerate(skf.split(X, stratify_column)):
    print(f"\n{'='*60}")
    print(f"FOLD {idx + 1}/3 - RF Global Baseline")
    print(f"{'='*60}")

    fold_train_x = X.iloc[train_index].reset_index(drop=True)
    fold_train_y = y.iloc[train_index].reset_index(drop=True)
    fold_test_x = X.iloc[test_index].reset_index(drop=True)
    fold_test_y = y.iloc[test_index].reset_index(drop=True)

    print(f"Train set: {fold_train_x.shape[0]} samples")
    print(f"Test set: {fold_test_x.shape[0]} samples")

    # ---------------------------------------------------------
    # BUILD ONE-HOT ENCODING FOR ALL LEVELS
    # ---------------------------------------------------------
    y_combined = pd.DataFrame()
    class_mappings = {}

    for level in range(1, hierarchy_levels + 1):
        level_col = f"class_code{level}"
        unique_classes = sorted(fold_train_y[level_col].unique().astype(int).tolist())
        class_mappings[level] = unique_classes

        for class_name in unique_classes:
            col_name = f"level_{level}_class_{class_name}"
            y_combined[col_name] = (fold_train_y[level_col] == class_name).astype(int)

    # ---------------------------------------------------------
    # TRAIN RF BASELINE
    # ---------------------------------------------------------
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        n_jobs=-1,
        random_state=42
    )
    y_combined = keep_deepest_valid_onehot(y_combined, fold_train_y)
#    y_combined = y_combined.loc[:, y_combined.sum() != 0]
    train_start = time.perf_counter()
    rf_model.fit(fold_train_x, y_combined)
    train_time = time.perf_counter() - train_start
    print("Predicting...")

    # RF returns list of proba arrays → flatten
    predict_start = time.perf_counter()
    proba_list = rf_model.predict_proba(fold_test_x)
    predict_time = time.perf_counter() - predict_start
    fold_times.append({'train': train_time, 'predict': predict_time})
#    print(proba_list)
    proba_fixed = []
    for p in proba_list:
        if p.shape[1] == 1:
            # Only one class → probability of class 1 is always 0
            proba_fixed.append(np.zeros((p.shape[0],)))
        else:
            proba_fixed.append(p[:, 1])

    flat_predictions = pd.DataFrame(
        np.column_stack(proba_fixed),
        columns=y_combined.columns
        )
 #   flat_predictions.to_csv("flat_predictions.csv")
    # ---------------------------------------------------------
    # CONVERT FLAT PREDICTIONS BACK TO HIERARCHICAL FORMAT
    # ---------------------------------------------------------
    level_starts = {}
    offset = 0
    for level in range(1, hierarchy_levels + 1):
        level_starts[level] = offset
        offset += len(class_mappings[level])

    final_predictions = np.zeros((fold_test_x.shape[0], hierarchy_levels))
    proba_per_level = {}
    level_class_mappings = {}

    for level in range(1, hierarchy_levels + 1):
        level_classes = class_mappings[level]
        start = level_starts[level]
        end = start + len(level_classes)

        level_probs = flat_predictions.iloc[:, start:end].values
        
        final_predictions[:, level - 1] = [
            level_classes[np.argmax(row)] for row in level_probs
        ]

        proba_per_level[level] = level_probs
        level_class_mappings[level] = {i: cls for i, cls in enumerate(level_classes)}
#    print(level_class_mappings)
#    print(hierarchy_structure)
    pred_columns = [f"class_code{i+1}" for i in range(hierarchy_levels)]
    predictions = pd.DataFrame(final_predictions, columns=pred_columns)
    #predictions = hierarchy.collapse_to_true_level(predictions)
#    predictions.to_csv("predictions_antes_flat.csv")

    predictions = hierarchy.enforce_hierarchy(predictions)
    print("Evaluating...")
#    predictions.to_csv("predictions_dps_flat.csv")
    results = evaluator.evaluate_fold_hierarchical(
        fold_test_y, predictions, proba_per_level, level_class_mappings,
        fold_idx=idx + 1, hierarchy_structure=hierarchy_structure
    )

    if results:
        fold_results.append(results)
        evaluator.print_fold_results(results, hierarchy_levels)

# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------
print(f"\n{'='*60}")
print("TIMING SUMMARY")
print(f"{'='*60}")
for i, t in enumerate(fold_times, 1):
    total = t['train'] + t['predict']
    print(f"Fold {i}: Train={t['train']:.2f}s, Predict={t['predict']:.2f}s, Total={total:.2f}s")
if fold_times:
    train_times = [t['train'] for t in fold_times]
    predict_times = [t['predict'] for t in fold_times]
    total_times = [t['train'] + t['predict'] for t in fold_times]
    print(f"Overall: Train={np.mean(train_times):.2f} ± {np.std(train_times):.2f}s, "
          f"Predict={np.mean(predict_times):.2f} ± {np.std(predict_times):.2f}s, "
          f"Total={np.mean(total_times):.2f} ± {np.std(total_times):.2f}s")

evaluator.print_overall_results(fold_results)

print(f"\nGlobal Structure: RF baseline with one-hot encoding ({y_combined.shape[1]} features)")
print(f"Configuration: Leaves-only={leaves_only}")
