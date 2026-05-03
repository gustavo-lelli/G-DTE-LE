import numpy as np
import pandas as pd
from DTE import DTE


class DTEHierarchical_LCPNB:
    """
    LCPNB (Local Classifier per Parent Node and Branch).

    One DTE per parent node. Prediction uses strict top-down greedy traversal:
      depth 0 : root DTE → predicts class_code1 for all samples
      depth 1 : DTE for predicted class_code1 → predicts class_code2
      depth 2 : DTE for predicted class_code2 → predicts class_code3
      ...

    DTEs are indexed by (depth, parent_class) to handle datasets where the same
    numeric class code appears at multiple hierarchy levels.
    """

    def __init__(
        self,
        hierarchy_levels,
        features=True,
        output_space_features=False,
        tree_embedding_features=True,
        hierarchy_structure=None,
		leaves_only=False
    ):
        assert features, "features must be True"
        # Both OS and TE may be False for a base RF+ET baseline (no DTE stacking)

        self.hierarchy_levels = hierarchy_levels
        self.features = features
        self.output_space_features = output_space_features
        self.tree_embedding_features = tree_embedding_features
        self.hierarchy_structure = hierarchy_structure or {}
        self.leaves_only = leaves_only

        # Keyed by (depth, parent_class) to avoid collisions when the same
        # numeric code appears at multiple hierarchy levels.
        self.parent_dte_models = {}      # {(depth, parent_class): DTE}
        self.parent_class_mappings = {}  # {(depth, parent_class): {col_idx: child_class}}
        self.nodes_by_depth = {}         # {depth: [parent_class, ...] sorted}

        self._build_hierarchy_mappings()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_hierarchy_mappings(self):
        """Build nodes_by_depth from hierarchy_structure."""
        self.nodes_by_depth = {0: ["root"]}
        for level in sorted(self.hierarchy_structure.keys()):
            self.nodes_by_depth[level] = sorted(self.hierarchy_structure[level].keys())

    def _get_node_info(self, depth):
        """Return (filter_col, predict_col) for a given depth.

        depth=0 (root): filter_col=None, predict_col="class_code1"
        depth=d:        filter_col="class_code{d}", predict_col="class_code{d+1}"
        """
        if depth == 0:
            return None, "class_code1"
        return f"class_code{depth}", f"class_code{depth + 1}"

    def _get_fallback_child(self, depth, parent_class):
        """First valid child for a node whose DTE was skipped."""
        if depth == 0:  # root → L1 classes
            l1 = sorted(self.hierarchy_structure.get(1, {}).keys())
            return l1[0] if l1 else 1.0
        children = self.hierarchy_structure.get(depth, {}).get(float(parent_class), [])
        return children[0] if children else None

    def _build_depth_global_class_mappings(self):
        """Build a global class-to-column mapping per depth covering ALL classes at each level.

        Returns:
            depth_global_map: {depth (0-based): {class_code: global_col_idx}}
            depth_global_classes: {depth (0-based): [class_code sorted]}
        """
        depth_global_map = {}
        depth_global_classes = {}

        for depth in range(self.hierarchy_levels):
            all_classes = set()
            if depth == 0:
                # Root level: all L1 classes are children of root
                for children in self.hierarchy_structure.get(1, {}).values():
                    all_classes.update(children)
                # Fallback: gather from all parent_class_mappings at depth 0
                for (d, _), mapping in self.parent_class_mappings.items():
                    if d == 0:
                        all_classes.update(mapping.values())
            else:
                for children in self.hierarchy_structure.get(depth, {}).values():
                    all_classes.update(children)
                # Fallback: gather from trained models at this depth
                for (d, _), mapping in self.parent_class_mappings.items():
                    if d == depth:
                        all_classes.update(mapping.values())

            sorted_classes = sorted(all_classes)
            depth_global_classes[depth] = sorted_classes
            depth_global_map[depth] = {cls: idx for idx, cls in enumerate(sorted_classes)}

        return depth_global_map, depth_global_classes

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, train_x, train_y):
        """Train one DTE per parent node across all depths."""
        train_x_r = train_x.reset_index(drop=True)
        train_y_r = train_y.reset_index(drop=True)

        # TruncatedSVD inside DTE: nb_components = int(pct * min(pca_input.shape)).
        # With smallest pct (~0.1), need at least 10 samples to avoid n_components=0.
        MIN_SAMPLES = 10

        for depth in range(self.hierarchy_levels):
            nodes_at_depth = self.nodes_by_depth.get(depth, [])
            if not nodes_at_depth:
                continue

            filter_col, predict_col = self._get_node_info(depth)

            for parent_class in nodes_at_depth:

                # Select training samples for this node
                if filter_col is None:
                    mask = np.ones(len(train_y_r), dtype=bool)
                else:
                    mask = (train_y_r[filter_col] == float(parent_class)).values

                parent_X = train_x_r[mask].reset_index(drop=True)
                parent_y_col = train_y_r[mask][predict_col].reset_index(drop=True)
                children_classes = sorted(parent_y_col.unique())

                if len(parent_X) < MIN_SAMPLES or len(children_classes) < 2:
                    continue

                # Binarize target (multi-label format required by DTE)
                y_binary = pd.DataFrame(index=parent_X.index)
                class_mapping = {}
                for i, cls in enumerate(children_classes):
                    y_binary[f"class_{cls}"] = (parent_y_col == cls).astype(int)
                    class_mapping[i] = cls

                key = (depth, parent_class)
                self.parent_class_mappings[key] = class_mapping

                dte = DTE(
                    task="mtr",
                    features=self.features,
                    output_space_features=self.output_space_features,
                    tree_embedding_features=self.tree_embedding_features,
                    leaves_only=self.leaves_only
                )
                try:
                    dte.fit(parent_X, y_binary)
                except Exception:
                    # Retry forcing n_components=1 to avoid TruncatedSVD n_components=0
                    # on small subsets where int(0.01 * n_samples) = 0
                    if self.tree_embedding_features:
                        dte = DTE(
                            task="mtr",
                            features=self.features,
                            output_space_features=self.output_space_features,
                            tree_embedding_features=self.tree_embedding_features,
                            leaves_only=self.leaves_only
                        )
                        dte.te_generator._get_nb_components = lambda pct, pca_inp: 1
                        try:
                            dte.fit(parent_X, y_binary)
                        except Exception as e2:
                            print(f"Warning: skipping parent {parent_class} (depth {depth}): {e2}")
                            del self.parent_class_mappings[key]
                            continue
                    else:
                        del self.parent_class_mappings[key]
                        continue
                self.parent_dte_models[key] = dte

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _predict_core(self, test_x):
        """Core prediction loop shared by predict() and predict_proba().

        Returns:
            predictions: np.array (n_samples, hierarchy_levels) with class codes
            proba_per_level: dict {level 1-based: np.array (n_samples, n_global_classes)}
            depth_class_mappings: dict {level 1-based: {col_idx: class_code}}
        """
        test_x_r = test_x.reset_index(drop=True)
        n_samples = test_x_r.shape[0]
        predictions = np.zeros((n_samples, self.hierarchy_levels))

        depth_global_map, depth_global_classes = self._build_depth_global_class_mappings()

        # proba matrices keyed by depth (0-based internally, returned as 1-based)
        proba_matrices = {
            depth: np.zeros((n_samples, len(depth_global_classes[depth])))
            for depth in range(self.hierarchy_levels)
            if depth_global_classes.get(depth)
        }

        for depth in range(self.hierarchy_levels):
            nodes_at_depth = self.nodes_by_depth.get(depth, [])
            if not nodes_at_depth:
                continue

            # Run all trained DTEs at this depth once (over all samples)
            depth_preds_dict = {}
            for parent_class in nodes_at_depth:
                key = (depth, parent_class)
                if key in self.parent_dte_models:
                    depth_preds_dict[parent_class] = (
                        self.parent_dte_models[key].predict(test_x_r)
                    )

            global_map = depth_global_map.get(depth, {})
            proba_matrix = proba_matrices.get(depth)

            for i in range(n_samples):
                parent_class = "root" if depth == 0 else float(predictions[i, depth - 1])

                if parent_class in depth_preds_dict:
                    preds = depth_preds_dict[parent_class]
                    class_mapping = self.parent_class_mappings.get((depth, parent_class), {})
                    if preds.shape[1] > 0 and class_mapping:
                        raw = preds.iloc[i].values
                        best_idx = int(np.argmax(raw))
                        predictions[i, depth] = class_mapping.get(
                            best_idx, next(iter(class_mapping.values()))
                        )
                        # Fill probability matrix
                        if proba_matrix is not None:
                            for col_idx, child_class in class_mapping.items():
                                g_col = global_map.get(child_class)
                                if g_col is not None and col_idx < len(raw):
                                    proba_matrix[i, g_col] = raw[col_idx]
                    else:
                        fallback = self._get_fallback_child(depth, parent_class)
                        predictions[i, depth] = (
                            fallback if fallback is not None
                            else (predictions[i, depth - 1] if depth > 0 else 1.0)
                        )
                else:
                    fallback = self._get_fallback_child(depth, parent_class)
                    predictions[i, depth] = (
                        fallback if fallback is not None
                        else (predictions[i, depth - 1] if depth > 0 else 1.0)
                    )

        # Convert to 1-based level keys and build class mappings for evaluator
        proba_per_level = {}
        depth_class_mappings = {}
        for depth in range(self.hierarchy_levels):
            level = depth + 1
            if depth in proba_matrices:
                proba_per_level[level] = proba_matrices[depth]
            classes = depth_global_classes.get(depth, [])
            depth_class_mappings[level] = {idx: cls for idx, cls in enumerate(classes)}

        return predictions, proba_per_level, depth_class_mappings

    def predict(self, test_x):
        """Predict using top-down traversal — guaranteed zero hierarchy violations."""
        predictions, _, _ = self._predict_core(test_x)
        pred_columns = [f"class_code{i + 1}" for i in range(self.hierarchy_levels)]
        return pd.DataFrame(predictions, columns=pred_columns)

    def predict_proba(self, test_x):
        """Predict with class probabilities per level.

        Returns:
            predictions_df: DataFrame with hard class code predictions (same as predict())
            proba_per_level: dict {level 1-based: np.array (n_samples, n_classes_at_level)}
            depth_class_mappings: dict {level 1-based: {col_idx: class_code}}
        """
        predictions, proba_per_level, depth_class_mappings = self._predict_core(test_x)
        pred_columns = [f"class_code{i + 1}" for i in range(self.hierarchy_levels)]
        predictions_df = pd.DataFrame(predictions, columns=pred_columns)
        return predictions_df, proba_per_level, depth_class_mappings

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def print_feature_importances_per_depth(self, feature_names, filepath=None, fold=None):
        """Print/write top-k feature importances aggregated across all nodes at each depth.
        Uses the optimal-layer RF+ET importances sliced to the original features only,
        so the ranking reflects what the final predictive model actually learned.

        If filepath is provided, writes to file (appends for fold > 1, overwrites for fold == 1).
        Otherwise prints to stdout.
        """
        feature_names = list(feature_names)
        n_original = len(feature_names)

        depth_arrays = {}
        for (depth, parent_class), dte_model in self.parent_dte_models.items():
            if not dte_model.models:
                continue
            rf, et = dte_model.models[dte_model.optimal_layer]
            avg_imp = (rf.feature_importances_[:n_original] + et.feature_importances_[:n_original]) / 2.0
            depth_arrays.setdefault(depth, []).append(avg_imp)

        lines = []
        lines.append(f"\n{'='*70}")
        if fold is not None:
            lines.append(f"FOLD {fold} - FEATURE IMPORTANCES PER DEPTH (optimal RF+ET layer, avg across nodes)")
        else:
            lines.append(f"FEATURE IMPORTANCES PER DEPTH (optimal RF+ET layer, avg across nodes)")
        lines.append(f"{'='*70}")

        for depth in sorted(depth_arrays.keys()):
            arrays = depth_arrays[depth]
            series = pd.Series(np.mean(arrays, axis=0), index=feature_names).sort_values(ascending=False)
            label = "root" if depth == 0 else f"L{depth} parents"
            lines.append(f"\n--- Depth {depth} ({label}, {len(arrays)} node(s)) ---")
            lines.append(f"{'Feature':<45} {'Importance':>10} {'%':>7}")
            lines.append("-" * 65)
            total = series.sum()
            for feat, imp in series.items():
                pct = (imp / total * 100) if total > 0 else 0
                lines.append(f"{str(feat):<45} {imp:>10.6f} {pct:>6.2f}%")
        lines.append(f"{'='*70}")

        output = "\n".join(lines)

        if filepath is not None:
            mode = 'w' if (fold is None or fold == 1) else 'a'
            with open(filepath, mode) as f:
                f.write(output + "\n")
        else:
            print(output)

    def get_performance_summary(self):
        summary = {}
        for (depth, parent_class), dte_model in self.parent_dte_models.items():
            summary[f"depth{depth}_parent_{parent_class}"] = {
                "optimal_layer": dte_model.optimal_layer,
                "performance": dte_model.performance,
                "n_children": len(self.parent_class_mappings.get((depth, parent_class), [])),
            }
        return summary
