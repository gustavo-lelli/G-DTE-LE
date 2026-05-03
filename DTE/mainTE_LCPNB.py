from DTEHierarchical_LCPNB import DTEHierarchical_LCPNB
from HierarchicalEvaluator import HierarchicalEvaluator
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import argparse
import time
# --- Argument parser ---
parser = argparse.ArgumentParser(description="Run hierarchical classification with DTEHierarchical_LCPNB")
parser.add_argument(
    "--dataset", 
    type=str, 
    required=True, 
    help="Path to the CSV dataset"
)
parser.add_argument(
    "--output_space_features", "--os",
    action="store_true",
    help="Include output space features (default: False)"
)
parser.add_argument(
    "--tree_embedding_features", "--te",
    action="store_true",
    help="Include tree embedding features (default: False)"
)
parser.add_argument(
    "--leaves_only", "--lo",
    action="store_true",
    help="Use only leaf nodes in DTE (default: False)"
)
args = parser.parse_args()

def extract_hierarchy_structure_from_mapping(class_mapping_path):
    """Extracts the correct hierarchy structure using the official class mapping."""
    import json
    import os

    if not os.path.exists(class_mapping_path):
        return {}

    with open(class_mapping_path, 'r') as f:
        class_mapping = json.load(f)

    hierarchy_structure = {}

    # Convert class codes to integer arrays
    coded_data = {}
    for name, code in class_mapping.items():
        levels = [int(x) for x in code.split('/')]
        coded_data[name] = levels

    # Build hierarchy level by level
    for level in range(1, 4):  # Levels 1, 2, 3 (transitions 0->1, 1->2, 2->3)
        level_mapping = {}

        for name, levels in coded_data.items():
            if len(levels) > level:  # Ensure sufficient depth
                parent = float(levels[level-1])  # Parent class at previous level
                child = float(levels[level])      # Child class at current level

                if parent not in level_mapping:
                    level_mapping[parent] = set()
                level_mapping[parent].add(child)

        # Convert sets to sorted lists
        if level_mapping:
            hierarchy_structure[level] = {parent: sorted(list(children))
                                         for parent, children in level_mapping.items()}

    return hierarchy_structure

def extract_hierarchy_structure(y_data):
    """Extracts hierarchy structure from class_mapping.json, or falls back to data-based extraction."""
    # Try official mapping first
    import os
    class_mapping_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'class_mapping.json')

    if os.path.exists(class_mapping_path):
        print("Using official class mapping for hierarchy structure")
        return extract_hierarchy_structure_from_mapping(class_mapping_path)
    else:
        print("Warning: class_mapping.json not found, using data-based extraction")
        hierarchy_structure = {}

        # Get class columns
        class_columns = [col for col in y_data.columns if "class_code" in col]
        hierarchy_levels = len(class_columns)

        # For each level transition
        for level in range(1, hierarchy_levels):
            parent_col = class_columns[level - 1]
            child_col = class_columns[level]

            # Build parent -> children mapping for this level
            level_mapping = {}

            # Group by parent to find which children appear
            grouped = y_data.groupby(parent_col)[child_col].unique()

            for parent, children in grouped.items():
                unique_children = [float(child) for child in children]
                if unique_children:
                    level_mapping[float(parent)] = sorted(unique_children)

            if level_mapping:  # Only add if there are mappings
                hierarchy_structure[level] = level_mapping

        return hierarchy_structure

# --- Load dataset ---
import os
dataset_prefix = os.path.splitext(os.path.basename(args.dataset))[0]
train = pd.read_csv(args.dataset)#[:500]

# --- Configuration ---
features = True
output_space_features = args.output_space_features
tree_embedding_features = args.tree_embedding_features
leaves_only = args.leaves_only
X = train.drop([t for t in train.columns if "class_code" in t], axis=1)
if "Protein accession" in X.columns:
    X = X.drop(["Protein accession"], axis=1)
if "nameseq" in X.columns:
    X = X.drop(["nameseq"], axis=1)
if "id" in X.columns:
    X = X.drop(["id"], axis=1)

y = train[[t for t in train.columns if "class_code" in t]]

class_columns = [col for col in y.columns if "class_code" in col]
hierarchy_levels = len(class_columns)

print(f"Dataset shape: X={X.shape}, y={y.shape}")
print(f"Hierarchy levels: {hierarchy_levels}")
print(f"Class columns: {class_columns}")

stratify_column = class_columns[-1]  # Most specific level

hierarchy_structure = extract_hierarchy_structure(y)
print(f"Hierarchy structure: {len(hierarchy_structure)} transitions detected")

print(f"\nConfiguration: Features={features}, OS={output_space_features}, TE={tree_embedding_features}, LO={leaves_only}")

# Create stratified folds and evaluate
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
fold_results = []
fold_times = []
evaluator = HierarchicalEvaluator()

for idx, (train_index, test_index) in enumerate(skf.split(train, train[stratify_column])):
    fold_train, fold_test = train.iloc[train_index], train.iloc[test_index]
    print(f"\n{'='*60}")
    print(f"FOLD {idx + 1}/3 - DTEHierarchical_LCPNB")
    print(f"{'='*60}")
    print(f"Train set: {len(fold_train)} samples")
    print(f"Test set: {len(fold_test)} samples")
    
    fold_train_x = fold_train.drop([t for t in fold_train.columns if "class_code" in t], axis=1)
    if "Protein accession" in fold_train_x.columns:
        fold_train_x = fold_train_x.drop(["Protein accession"], axis=1)
    if "nameseq" in fold_train_x.columns:
        fold_train_x = fold_train_x.drop(["nameseq"], axis=1)
    if "id" in fold_train_x.columns:
        fold_train_x = fold_train_x.drop(["id"], axis=1)
    
    fold_train_y = fold_train[[t for t in fold_train.columns if "class_code" in t]]
    
    fold_test_x = fold_test.drop([t for t in fold_test.columns if "class_code" in t], axis=1)
    if "Protein accession" in fold_test_x.columns:
        fold_test_x = fold_test_x.drop(["Protein accession"], axis=1)
    if "nameseq" in fold_test_x.columns:
        fold_test_x = fold_test_x.drop(["nameseq"], axis=1)
    if "id" in fold_test_x.columns:
        fold_test_x = fold_test_x.drop(["id"], axis=1)
    
    fold_test_y = fold_test[[t for t in fold_test.columns if "class_code" in t]]
    
    print(f"\nConfiguration: Features={features}, OS={output_space_features}, TE={tree_embedding_features}")

    model = DTEHierarchical_LCPNB(
        hierarchy_levels=hierarchy_levels,
        features=features,
        output_space_features=output_space_features,
        tree_embedding_features=tree_embedding_features,
        hierarchy_structure=hierarchy_structure,
        leaves_only=leaves_only
    )

    print("Training...")
    train_start = time.perf_counter()
    model.fit(fold_train_x, fold_train_y)
    train_time = time.perf_counter() - train_start

    model.print_feature_importances_per_depth(
        fold_train_x.columns,
        filepath=f"{dataset_prefix}_feature_importances_LCPNB.txt",
        fold=idx + 1
    )

    print("Predicting...")
    predict_start = time.perf_counter()
    predictions, proba_per_level, level_class_mappings = model.predict_proba(fold_test_x)
    predict_time = time.perf_counter() - predict_start
    fold_times.append({'train': train_time, 'predict': predict_time})

    print("Evaluating...")

    results = evaluator.evaluate_fold_hierarchical(
        fold_test_y, predictions, proba_per_level, level_class_mappings,
        fold_idx=idx + 1, hierarchy_structure=hierarchy_structure
    )
    
    if results:
        fold_results.append(results)
        
        # Print detailed results for this fold
        evaluator.print_fold_results(results, hierarchy_levels)
        
        # Print accuracy summary per level
        print(f"\n=== ACCURACY SUMMARY PER LEVEL ===")
        for level_idx in range(hierarchy_levels):
            level_correct = np.sum(predictions.values[:, level_idx] == fold_test_y.values[:, level_idx])
            level_total = len(fold_test_y)
            level_accuracy = level_correct / level_total
            print(f"Level {level_idx+1}: {level_correct}/{level_total} = {level_accuracy:.4f}")
        
        print(f"Predictions shape: {predictions.shape}")
        print(f"Test data shape: {fold_test_y.shape}")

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

# Print overall results using evaluator
evaluator.print_overall_results(fold_results)

print(f"\nHierarchy Structure: {hierarchy_levels} levels")
print(f"Configuration: Features={features}, OS={output_space_features}, TE={tree_embedding_features}")