import numpy as np
import pandas as pd
from sklearn.metrics import auc
from DTE import DTE

class DTEHierarchical_LCL:
	"""
	Local Classifier per Level (LCL) Implementation using DTE instances.
	
	In LCL, one DTE classifier is trained per LEVEL of the hierarchy.
	Each DTE learns to distinguish between all classes at that level.
	
	Prediction strategy (Top-down):
	1. Start at level 1, use DTE to predict among all level 1 classes
	2. Based on the prediction, move to the corresponding subtree at level 2
	3. Use DTE to predict among classes in that subtree
	4. Continue until reaching the leaf level
	"""
	
	def __init__(self,
		hierarchy_levels,
		features=True,
		output_space_features=False,
		tree_embedding_features=True,
		hierarchy_structure=None,
		leaves_only=False
	):
		try:
			assert features, "Features must always be True - valid configs: X+TE, X+OS, X+TE+OS"
			assert (output_space_features or tree_embedding_features), "Must enable at least one of: output_space_features OR tree_embedding_features"
			
			self.hierarchy_levels = hierarchy_levels
			self.features = features
			self.output_space_features = output_space_features
			self.tree_embedding_features = tree_embedding_features
			self.hierarchy_structure = hierarchy_structure or {}
			self.leaves_only = leaves_only
			
			# LCL specific structures
			self.level_dte_models = []
			self.level_classes = {}
			self.level_class_mappings = {}
			
			self._build_hierarchy_mappings()
			
		except Exception as e:
			raise

	def _build_hierarchy_mappings(self):
		"""Build parent-to-children and children-to-parent mappings for efficient local classifier per level prediction"""
		try:
			self.parent_to_children = {}
			self.children_to_parent = {}
			
			# Build mappings from hierarchy_structure
			# hierarchy_structure format: {level: {parent: [children]}}
			for level, level_mappings in self.hierarchy_structure.items():
				if isinstance(level_mappings, dict):
					for parent, children in level_mappings.items():
						self.parent_to_children[parent] = children
						for child in children:
							self.children_to_parent[child] = parent
		except Exception as e:
			print(f"Warning: Error building hierarchy mappings: {e}")
			# Initialize empty mappings as fallback
			self.parent_to_children = {}
			self.children_to_parent = {}

	def _extract_level_classes(self, y_data, level):
		"""Extract unique classes at a specific hierarchical level"""
		try:
			level_col = f"class_code{level}"
			unique_classes = sorted(y_data[level_col].unique())
			return unique_classes
		except Exception as e:
			raise

	def _prepare_level_data_for_dte(self, X, y, level):
		"""Prepare data for DTE training at a specific level"""
		try:
			# For LCL, each level learns to predict all classes at that level
			level_col = f"class_code{level}"
			y_level = y[[level_col]].copy()
			
			# Get unique classes for this level
			unique_classes = self._extract_level_classes(y, level)
			self.level_classes[level] = unique_classes
			
			# Convert to binary encoding for multi-label classification
			y_binary = pd.DataFrame()
			class_mapping = {}
			
			for i, class_name in enumerate(unique_classes):
				col_name = f"class{class_name}"
				y_binary[col_name] = (y_level[level_col] == class_name).astype(int)
				class_mapping[i] = class_name
			
			self.level_class_mappings[level] = class_mapping
			return X, y_binary, unique_classes
		except Exception as e:
			raise

	def fit(self, train_x, train_y):
		"""Fit the hierarchical LCL model using DTE instances for each level"""
		try:
			# Current features start with original features
			current_X = train_x.copy()
			
			for level in range(1, self.hierarchy_levels + 1):
				level_X, level_y, unique_classes = self._prepare_level_data_for_dte(current_X, train_y, level)
				
				# Create DTE instance for this level
				dte_model = DTE(
					task="mtr",
					features=self.features,
					output_space_features=self.output_space_features,
					tree_embedding_features=self.tree_embedding_features,
					leaves_only=self.leaves_only
				)
				
				# Train the DTE for this level
				#print("here")
				dte_model.fit(level_X, level_y)
				self.level_dte_models.append(dte_model)
		except Exception as e:
			raise

	def _predict_core(self, test_x):
		"""
		Core prediction loop shared by predict() and predict_proba().

		Returns:
			final_predictions: np.array shape (n_samples, n_levels) with class codes
			proba_per_level: dict {level (1-based): np.array shape (n_samples, n_classes_at_level)}
		"""
		n_samples = test_x.shape[0]
		final_predictions = np.zeros((n_samples, self.hierarchy_levels))
		proba_per_level = {}

		current_X = test_x.copy()

		for level in range(1, self.hierarchy_levels + 1):
			dte_model = self.level_dte_models[level - 1]
			level_probs = dte_model.predict(current_X)
			class_mapping = self.level_class_mappings[level]
			n_classes = len(class_mapping)
			proba_matrix = np.zeros((n_samples, n_classes))

			for i in range(n_samples):
				if level == 1:
					raw = level_probs.iloc[i].values.copy()
					prob_sum = np.sum(raw)
					if prob_sum > 0:
						raw = raw / prob_sum
					proba_matrix[i] = raw
					final_predictions[i, level - 1] = class_mapping[np.argmax(raw)]
				else:
					parent_class = final_predictions[i, level - 2]
					masked = self._apply_probability_mask(
						level_probs.iloc[i], class_mapping, parent_class, level
					)
					proba_matrix[i] = masked
					final_predictions[i, level - 1] = class_mapping[np.argmax(masked)]

			proba_per_level[level] = proba_matrix

		return final_predictions, proba_per_level

	def predict(self, test_x):
		"""Predict using probability masking to enforce hierarchical constraints."""
		try:
			final_predictions, _ = self._predict_core(test_x)
			pred_columns = [f"class_code_{i+1}" for i in range(self.hierarchy_levels)]
			return pd.DataFrame(final_predictions, columns=pred_columns)
		except Exception as e:
			raise

	def predict_proba(self, test_x):
		"""
		Return per-level probability matrices alongside hard predictions.

		Returns:
			predictions_df: DataFrame with hard class code predictions (same as predict())
			proba_per_level: dict {level (1-based int): np.array shape (n_samples, n_classes_at_level)}
				Probabilities are normalized and hierarchy-masked for levels > 1.
			level_class_mappings: dict {level: {col_idx: class_code}} — maps matrix columns to classes
		"""
		try:
			final_predictions, proba_per_level = self._predict_core(test_x)
			pred_columns = [f"class_code_{i+1}" for i in range(self.hierarchy_levels)]
			predictions_df = pd.DataFrame(final_predictions, columns=pred_columns)
			return predictions_df, proba_per_level, self.level_class_mappings
		except Exception as e:
			raise
	
	def _apply_probability_mask(self, sample_probs, class_mapping, parent_class, level):
		"""
		Apply probability masking: ZERO probabilities of non-valid children.

		Args:
			sample_probs: Series with probabilities for each class at this level
			class_mapping: dict mapping indices to class codes
			parent_class: predicted parent class from previous level
			level: current prediction level (2, 3, or 4)

		Returns:
			masked_probs: array with zeroed invalid probabilities, renormalized

		Note: hierarchy_structure key (level-1) maps the transition from (level-1) to level.
		e.g., when predicting at level 2, parent is at level 1, and the valid children
		are stored under hierarchy_structure[1] (transition 1->2), NOT hierarchy_structure[2].
		"""
		probs_array = sample_probs.values.copy()

		# Look up valid children: use key (level-1) — maps parent level to current level
		valid_children = set()
		transition_key = level - 1
		if (self.hierarchy_structure and
			transition_key in self.hierarchy_structure and
			parent_class in self.hierarchy_structure[transition_key]):
			valid_children = set(self.hierarchy_structure[transition_key][parent_class])

		# Apply masking: ZERO probabilities of non-valid children
		for idx, class_code in class_mapping.items():
			if class_code not in valid_children:
				probs_array[idx] = 0.0

		# Renormalize remaining probabilities
		prob_sum = np.sum(probs_array)
		if prob_sum > 0:
			probs_array = probs_array / prob_sum
		else:
			# Fallback: uniform distribution over valid children
			valid_indices = [idx for idx, cls in class_mapping.items() if cls in valid_children]
			if valid_indices:
				probs_array = np.zeros_like(probs_array)
				for idx in valid_indices:
					probs_array[idx] = 1.0 / len(valid_indices)
			else:
				# Ultimate fallback: first class
				probs_array = np.zeros_like(probs_array)
				probs_array[0] = 1.0

		return probs_array
	
	def _get_prediction_from_masked_probs(self, masked_probs, class_mapping):
		"""Get class prediction from masked and renormalized probabilities"""
		max_prob_idx = np.argmax(masked_probs)
		return class_mapping[max_prob_idx]


	
	def _guarantee_zero_violations(self, predictions):
		"""FINAL step: Force all predictions to be valid using hierarchy structure"""
		try:
			corrected = predictions.copy()
			n_samples = predictions.shape[0]
			
			for i in range(n_samples):
				# Build valid prediction from level 1 onwards
				for level in range(1, self.hierarchy_levels + 1):
					if level == 1:
						# Level 1: Ensure it's a valid parent for level 2
						current_pred = corrected[i, 0]
						if (level + 1) in self.hierarchy_structure:
							if current_pred not in self.hierarchy_structure[level + 1]:
								# Force to first available parent
								available_parents = list(self.hierarchy_structure[level + 1].keys())
								if len(available_parents) > 0:
									corrected[i, 0] = available_parents[0]
					else:
						# Level 2+: Must be valid child of parent
						parent = corrected[i, level-2]
						current_child = corrected[i, level-1]
						
						if level in self.hierarchy_structure and parent in self.hierarchy_structure[level]:
							valid_children = self.hierarchy_structure[level][parent]
							if current_child not in valid_children and len(valid_children) > 0:
								corrected[i, level-1] = valid_children[0]
						else:
							# Parent not in hierarchy - force to emergency child
							corrected[i, level-1] = 0.0
			
			return corrected
		except Exception as e:
			print(f"Error in guarantee_zero_violations: {e}")
			return predictions

	def _get_forced_valid_child(self, sample_probs, class_mapping, parent_class, level):
		"""FORCE selection of valid child - GUARANTEED to return valid child"""
		try:
			# Get valid children for this parent at this level
			valid_children = []
			if level in self.hierarchy_structure:
				valid_children = self.hierarchy_structure[level].get(parent_class, [])
			
			# ABSOLUTE ENFORCEMENT: Must have valid children
			if len(valid_children) == 0:
				print(f"Warning: No valid children for parent {parent_class} at level {level}")
				# Use first child from first available parent as emergency fallback
				if level in self.hierarchy_structure:
					for p, children in self.hierarchy_structure[level].items():
						if len(children) > 0:
							print(f"Emergency fallback: Using first child {children[0]} from parent {p}")
							return children[0]
				return 0.0  # Ultimate fallback
			
			# Find indices in the probability vector that correspond to valid children
			valid_indices = []
			valid_class_probs = []
			
			for idx, class_id in class_mapping.items():
				if class_id in valid_children:
					valid_indices.append(idx)
					valid_class_probs.append(sample_probs.iloc[idx])
			
			# GUARANTEED valid child selection
			if len(valid_indices) > 0:
				# Return the valid child with highest probability
				best_valid_idx = valid_indices[np.argmax(valid_class_probs)]
				return class_mapping[best_valid_idx]
			else:
				# Probabilities don't match hierarchy - force first valid child
				print(f"Warning: Prob mismatch for parent {parent_class}, forcing first valid child {valid_children[0]}")
				return valid_children[0]
			
		except Exception as e:
			print(f"Error in _get_forced_valid_child: {e}")
			# Emergency return first valid child if available
			if level in self.hierarchy_structure:
				valid_children = self.hierarchy_structure[level].get(parent_class, [])
				if len(valid_children) > 0:
					return valid_children[0]
			return 0.0

	def _enforce_absolute_hierarchy_constraints(self, predictions):
		"""ABSOLUTE post-processing to guarantee 0% violations - Level by level correction"""
		try:
			corrected_predictions = predictions.copy()
			n_samples = predictions.shape[0]
			
			# Apply constraints level by level to ensure consistency
			for i in range(n_samples):
				for level in range(2, self.hierarchy_levels + 1):  # Start from level 2
					parent_class = corrected_predictions[i, level-2]
					current_child = corrected_predictions[i, level-1]
					
					# Get valid children for this parent at this level
					valid_children = []
					if level in self.hierarchy_structure and parent_class in self.hierarchy_structure[level]:
						valid_children = self.hierarchy_structure[level][parent_class]
					
					# ABSOLUTE CONSTRAINT: Force correction if violation
					if len(valid_children) > 0:
						if current_child not in valid_children:
							# Force to first valid child
							old_child = current_child
							corrected_predictions[i, level-1] = valid_children[0]
							print(f"Sample {i}: Level {level} - Parent {parent_class}: {old_child} -> {valid_children[0]}")
							
							# Propagate correction to subsequent levels if needed
							if level < self.hierarchy_levels:
								for next_level in range(level + 1, self.hierarchy_levels + 1):
									next_parent = corrected_predictions[i, next_level-2]
									if next_level in self.hierarchy_structure and next_parent in self.hierarchy_structure[next_level]:
										next_valid = self.hierarchy_structure[next_level][next_parent]
										if len(next_valid) > 0:
											corrected_predictions[i, next_level-1] = next_valid[0]
					else:
						# No valid children mapped - this shouldn't happen with correct mapping
						print(f"WARNING: No valid children for parent {parent_class} at level {level}")
						corrected_predictions[i, level-1] = 0.0
			
			return corrected_predictions
			
		except Exception as e:
			print(f"Error in absolute constraint enforcement: {e}")
			return predictions

	def _get_constrained_probabilities(self, sample_probs, class_mapping, valid_children):
		"""Calculate probabilities constrained to valid children classes only"""
		try:
			# Find indices in the probability vector that correspond to valid children
			valid_indices = []
			valid_class_probs = []
			
			for idx, class_id in class_mapping.items():
				if class_id in valid_children:
					valid_indices.append(idx)
					valid_class_probs.append(sample_probs.iloc[idx])
			
			if len(valid_indices) == 0:
				# Fallback: return the highest prob class if no valid children found
				max_idx = np.argmax(sample_probs.values)
				return {
					'best_class': class_mapping[max_idx],
					'constrained_probs': sample_probs.values,
					'valid_children': valid_children
				}
			
			# Find the valid child with highest probability
			best_valid_idx = valid_indices[np.argmax(valid_class_probs)]
			best_class = class_mapping[best_valid_idx]
			
			return {
				'best_class': best_class,
				'constrained_probs': valid_class_probs,
				'valid_children': valid_children
			}
			
		except Exception as e:
			# Fallback to unconstrained prediction
			max_idx = np.argmax(sample_probs.values)
			return {'best_class': class_mapping[max_idx]}

	def _enforce_hierarchy_constraints(self, predictions):
		"""Enforce hierarchical constraints on predictions"""
		try:
			corrected_predictions = predictions.copy()
			n_samples = predictions.shape[0]
			
			for i in range(n_samples):
				for level in range(1, self.hierarchy_levels):
					parent = predictions[i, level-1]
					child = predictions[i, level]
					
					# Check if child is valid for parent
					if level in self.hierarchy_structure:
						valid_children = self.hierarchy_structure[level].get(parent, [])
						if child not in valid_children and len(valid_children) > 0:
							# Correct violation by choosing first valid child
							corrected_predictions[i, level] = valid_children[0]
			
			return corrected_predictions
		except Exception as e:
			print(f"Warning: Error enforcing hierarchy constraints: {e}")
			return predictions

	def get_performance_summary(self):
		"""Get performance summary for all DTE levels"""
		try:
			summary = {}
			for level, dte_model in enumerate(self.level_dte_models, 1):
				summary[f"level_{level}"] = {
					"optimal_layer": dte_model.optimal_layer,
					"performance": dte_model.performance,
					"n_trees": dte_model.n_trees_rf + dte_model.n_trees_et
				}
			return summary
		except Exception as e:
			return {}

	def get_feature_importances_per_level(self, feature_names):
		"""
		Extract feature importances from the base-layer (layer 0) RF+ET models
		for all levels. Layer 0 is always trained on the original features only,
		so feature_importances_ aligns directly with feature_names.

		Args:
			feature_names: list or Index of original feature column names

		Returns:
			dict {level (int, 1-based): pd.Series of importances sorted descending}
		"""
		importances_per_level = {}
		feature_names = list(feature_names)
		n_original = len(feature_names)

		for level_idx, dte_model in enumerate(self.level_dte_models):
			level = level_idx + 1  # 1-based
			if not dte_model.models:
				print(f"Warning: level {level} DTE has no trained layers.")
				continue
			rf, et = dte_model.models[dte_model.optimal_layer]
			rf_imp = rf.feature_importances_[:n_original]
			et_imp = et.feature_importances_[:n_original]
			avg_imp = (rf_imp + et_imp) / 2.0
			importances_per_level[level] = pd.Series(
				avg_imp, index=feature_names
			).sort_values(ascending=False)

		return importances_per_level

	def print_feature_importances_per_level(self, feature_names, filepath, fold):
		"""Write feature importances for all hierarchy levels to a file."""
		importances = self.get_feature_importances_per_level(feature_names)
		mode = 'w' if fold == 1 else 'a'
		with open(filepath, mode) as f:
			f.write(f"\n{'='*70}\n")
			f.write(f"FOLD {fold} - FEATURE IMPORTANCES PER LEVEL (optimal RF+ET layer)\n")
			f.write(f"{'='*70}\n")
			for level in sorted(importances.keys()):
				series = importances[level]
				f.write(f"\n--- Level {level} ---\n")
				f.write(f"{'Feature':<45} {'Importance':>10} {'%':>7}\n")
				f.write("-" * 65 + "\n")
				total = series.sum()
				for feat, imp in series.items():
					pct = (imp / total * 100) if total > 0 else 0
					f.write(f"{str(feat):<45} {imp:>10.6f} {pct:>6.2f}%\n")
			f.write(f"{'='*70}\n")