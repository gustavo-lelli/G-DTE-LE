"""
HierarchicalEvaluator - Evaluation class for hierarchical classifiers.
Contains all hierarchical and standard evaluation metrics.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from sklearn.preprocessing import label_binarize
import warnings

class HierarchicalEvaluator:
    """Evaluator for hierarchical classifiers with full metric suite."""
    
    def __init__(self):
        pass
    
    def evaluateHMCC(self, y_pred, y_true):
        """Evaluate hierarchical multi-class classification performance using micro AUC"""
        return self.micro_auc(y_pred, y_true)

    def micro_auc(self, y_pred, y_true):
        """Calculate micro AUC for evaluation."""
        try:
            if hasattr(y_pred, 'values'):
                y_pred = y_pred.values
            if hasattr(y_true, 'values'):
                y_true = y_true.values
            
            if y_pred.ndim == 1:
                y_pred = y_pred.reshape(-1, 1)
            if y_true.ndim == 1:
                y_true = y_true.reshape(-1, 1)
            
            y_true_df = pd.DataFrame(y_true) if not isinstance(y_true, pd.DataFrame) else y_true
            
            AUROC, AUPRC, AUPRC_w, pooled_AUPRC = self.multiclass_classification_measures(
                y_pred, 
                y_true_df
            )
            
            return AUROC
        except Exception as e:
            print(f"Error in micro_auc: {e}")
            return 0.0

    def calculate_all_hierarchical_metrics(self, y_true, y_pred):
        """Calculate all hierarchical evaluation metrics."""
        try:
            hP = self.hierarchical_precision(y_true, y_pred)
            hC = self.hierarchical_recall(y_true, y_pred)  # Coverage is same as recall
            hF = self.hierarchical_f_measure(y_true, y_pred)
            
            return {
                'hP': hP,
                'hC': hC,  # Coverage
                'hF': hF
            }
        except Exception as e:
            print(f"Error calculating hierarchical metrics: {e}")
            return {'hP': 0.0, 'hC': 0.0, 'hF': 0.0}

    def hierarchical_precision(self, y_true, y_pred):
        """Calculates Hierarchical Precision (hP)."""
        if len(y_true) == 0:
            return 0.0
        
        try:
            y_true = np.array(y_true)
            y_pred = np.array(y_pred)
            
            if y_true.ndim == 1:
                y_true = y_true.reshape(-1, 1)
            if y_pred.ndim == 1:
                y_pred = y_pred.reshape(-1, 1)
            
            n_samples, n_levels = y_true.shape
            total_precision = 0.0
            
            for i in range(n_samples):
                common_ancestors = 0

                for level in range(n_levels):
                    if y_pred[i, level] == y_true[i, level]:
                        common_ancestors += 1
                    else:
                        break

                # hP = correctly predicted prefix / total predicted levels
                total_precision += common_ancestors / n_levels
            
            return total_precision / n_samples if n_samples > 0 else 0.0
            
        except Exception as e:
            print(f"Error in hierarchical_precision: {e}")
            return 0.0

    def hierarchical_recall(self, y_true, y_pred):
        """Calculates Hierarchical Recall (hR)."""
        if len(y_true) == 0:
            return 0.0
        
        try:
            y_true = np.array(y_true)
            y_pred = np.array(y_pred)
            
            if y_true.ndim == 1:
                y_true = y_true.reshape(-1, 1)
            if y_pred.ndim == 1:
                y_pred = y_pred.reshape(-1, 1)
            
            n_samples, n_levels = y_true.shape
            total_recall = 0.0
            
            for i in range(n_samples):
                common_ancestors = 0
                
                for level in range(n_levels):
                    if y_pred[i, level] == y_true[i, level]:
                        common_ancestors += 1
                    else:
                        break
                
                # Recall is the ratio of common ancestors to total levels
                sample_recall = common_ancestors / n_levels
                total_recall += sample_recall
            
            return total_recall / n_samples if n_samples > 0 else 0.0
            
        except Exception as e:
            print(f"Error in hierarchical_recall: {e}")
            return 0.0

    def hierarchical_f_measure(self, y_true, y_pred):
        """Calculates Hierarchical F-measure (hF)."""
        try:
            hP = self.hierarchical_precision(y_true, y_pred)
            hR = self.hierarchical_recall(y_true, y_pred)
            
            if hP + hR == 0:
                return 0.0
            
            hF = 2 * (hP * hR) / (hP + hR)
            return hF
            
        except Exception as e:
            print(f"Error in hierarchical_f_measure: {e}")
            return 0.0

    def calculate_per_class_hierarchical_metrics(self, y_true, y_pred):
        """Calculate hierarchical metrics for each class at each level."""
        try:
            y_true = np.array(y_true)
            y_pred = np.array(y_pred)
            
            if y_true.ndim == 1:
                y_true = y_true.reshape(-1, 1)
            if y_pred.ndim == 1:
                y_pred = y_pred.reshape(-1, 1)
            
            n_samples, n_levels = y_true.shape
            per_class_metrics = {}
            
            for level in range(n_levels):
                level_true = y_true[:, level]
                level_pred = y_pred[:, level]
                
                unique_classes = np.unique(np.concatenate([level_true, level_pred]))
                
                for class_val in unique_classes:
                    class_key = f"level_{level+1}_class_{class_val}"
                    class_mask = (level_true == class_val)
                    class_samples = np.sum(class_mask)
                    
                    if class_samples == 0:
                        continue
                    
                    class_true_subset = y_true[class_mask]
                    class_pred_subset = y_pred[class_mask]
                    
                    # Calculate hierarchical metrics for this class
                    hP = self.hierarchical_precision(class_true_subset, class_pred_subset)
                    hR = self.hierarchical_recall(class_true_subset, class_pred_subset)
                    hF = 2 * (hP * hR) / (hP + hR) if (hP + hR) > 0 else 0.0
                    
                    per_class_metrics[class_key] = {
                        'hP': hP,
                        'hR': hR,
                        'hF': hF,
                        'samples': class_samples
                    }
            
            return per_class_metrics
            
        except Exception as e:
            print(f"Error calculating per-class hierarchical metrics: {e}")
            return {}

    def calculate_traditional_class_metrics(self, y_true, y_pred):
        """Calculate traditional precision, recall, F1-score for each class at each level."""
        try:
            y_true = np.array(y_true)
            y_pred = np.array(y_pred)
            
            if y_true.ndim == 1:
                y_true = y_true.reshape(-1, 1)
            if y_pred.ndim == 1:
                y_pred = y_pred.reshape(-1, 1)
            
            n_samples, n_levels = y_true.shape
            traditional_metrics = {}
            
            for level in range(n_levels):
                level_true = y_true[:, level]
                level_pred = y_pred[:, level]
                
                unique_classes = np.unique(np.concatenate([level_true, level_pred]))
                
                # Calculate metrics for each class using sklearn
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    precision, recall, f1, support = precision_recall_fscore_support(
                        level_true, level_pred, labels=unique_classes, average=None, zero_division=0
                    )
                
                for i, class_val in enumerate(unique_classes):
                    class_key = f"level_{level+1}_class_{class_val}"
                    traditional_metrics[class_key] = {
                        'precision': precision[i] if i < len(precision) else 0.0,
                        'recall': recall[i] if i < len(recall) else 0.0,
                        'f1_score': f1[i] if i < len(f1) else 0.0,
                        'support': support[i] if i < len(support) else 0
                    }
            
            return traditional_metrics
            
        except Exception as e:
            print(f"Error calculating traditional class metrics: {e}")
            return {}

    def accuracy(self, y_predicted, y_real):
        """Calculate accuracy score."""
        from sklearn.metrics import accuracy_score
        return accuracy_score(y_real, y_predicted)

    def pr_curve(self, y_predicted, y_real):
        """Returns a tuple of vectors (precision, recall, thresholds) of the same length."""
        from sklearn.metrics import precision_recall_curve
        return precision_recall_curve(y_real, y_predicted)

    def auprc(self, y_predicted, y_real):
        """Returns the area under the precision-recall curve, using a trapezoidal rule."""
        from sklearn.metrics import auc
        if sum(y_real) == 0: # No positive examples, so TP+FN=0, so recall=nan
            return 1         # => the positive examples (there are none) are correctly predicted
        else:
            precision, recall, _ = self.pr_curve(y_predicted, y_real)
            return auc(recall, precision)

    def avg_auroc(self, y_predicted, y_real):
        """For a multiclass classification problem, returns the average area under the ROC curve."""
        from sklearn.metrics import roc_curve, auc
        numClasses = y_real.shape[1]
        auroc = np.zeros(numClasses)
        for i in range(numClasses):
            fpr, tpr, _ = roc_curve(y_real.values[:,i], y_predicted[:,i])
            auroc[i] = auc(fpr, tpr)
        return np.nansum(auroc) / numClasses

    def avg_auprc(self, y_predicted, y_real, weights="mean"):
        """For a multiclass classification problem, returns the average area under the PR curve.
        
        @input weights
            If "mean", weighs the classes by 1/(number of classes)
            If "freq", weighs each class by its frequency in y_real
        """
        if weights == "mean":
            weights = 1/y_real.shape[1]
        elif weights == "freq":
            weights = np.sum(y_real, axis=0)
            weights = weights/sum(weights)
        scores_per_class = average_precision_score(y_real, y_predicted, average=None)
        return np.nansum( weights * scores_per_class )

    def pooled_auprc(self, y_predicted, y_real):
        """For a multiclass classification problem, returns the pooled area under the PR curve.

        The pooled AUPRC can be seen as the area under the average PRC, and corresponds to micro-
        averaging the precision and recall. See section 5.2.2 of "Decision trees for hierarchical
        multi-label classification" by C. Vens et al.
        """
        return average_precision_score(y_real, y_predicted, average="micro")

    def multiclass_classification_measures(self, y_pred, y_true, thresholds=np.linspace(0, 1, 51)):
        """The naive way to implement AUROC, AUPRC, AUPRC_w and pooled AUPRC.
        
        Iterates over the given thresholds, calculates TP and FP for each, and then uses
        these to calculate the classification measures (see also the HMC paper by Celine):
            - AUROC = Area Under Receiver Operating Characteristic:
                Calculates ROC curve for each class and then averages by number of classes.
            - AUPRC = average Area Under Precision-Recall Curve:
                Calculates PR curve for each class and then averages by number of classes.
            - AUPRC_w = weighted Area Under Precision-Recall Curve:
                Calculates PR curve for each class and then averages by class frequency.
            - pooled AUPRC = Area Under average Precision-Recall Curve:
                Aggregates TP and FP count for each threshold (corresponds to micro-averaging
                the precision and recall).
        Could be further optimized, but runs fine for the moment.

        @param y_pred: Numpy array containing the prediction probabilities for each (instance, class).
        @param y_true: Pandas dataframe containing the true labels for each (instance, class).
        @param thresholds: Decision boundaries for y_pred, used to get different points on the curves.
        @return: A tuple containing (AUROC, AUPRC, weighted AUPRC, pooled AUPRC)
        """
        from sklearn.metrics import auc
        
        # Some convenience variables
        num_samples = y_true.shape[0]
        num_classes = y_true.shape[1]
        num_positive = np.sum(y_true).values      # Number of positive examples per class
        num_negative = num_samples - num_positive # ^, but negative.
        freq = num_positive / num_samples         # Class frequencies
        num_classes_occuring = sum(freq != 0)

        # Init (preallocation)
        y_pred_thresholded = y_pred.copy() # Will hold the thresholded probabilities each step
        roc_tpr = np.zeros((len(thresholds), num_classes))
        roc_fpr = np.zeros((len(thresholds), num_classes))
        avg_precis = np.zeros((len(thresholds), num_classes)) # Precision values for each class
        avg_recall = np.zeros((len(thresholds), num_classes)) # Recall values for each class
        poo_precis = np.zeros(len(thresholds)) # Pooled precision values
        poo_recall = np.zeros(len(thresholds)) # Pooled recall values

        # ------------
        # Thresholding
        thresholds = sorted(thresholds, reverse=True)
        for i, threshold in enumerate(thresholds):

            # Retrieve the confusion metrics
            tp = sum((y_pred >= threshold) & (y_true.values == 1))
            fp = sum((y_pred >= threshold) & (y_true.values == 0))
            
            # AUROC -- division could be postponed until after the loop
            roc_tpr[i,:] = tp / num_positive # = tp / (tp + fn)
            roc_fpr[i,:] = fp / num_negative # = fp / (tn + fp)

            # Average AUPRC
            avg_precis[i,:] = tp / (tp + fp)
            avg_recall[i,:] = tp / num_positive # = tp / (tp + fn)

            # Pooled AUPRC
            poo_precis[i] = sum(tp) / (sum(tp) + sum(fp))
            poo_recall[i] = sum(tp) / (sum(num_positive))

        # ---------------------
        # Calculating the AUROC
        auroc = np.zeros(num_classes)
        for j in range(num_classes):
            if freq[j] != 0:
                auroc[j] = auc(roc_fpr[:,j], roc_tpr[:,j])
        AUROC = np.sum( auroc / num_classes_occuring )

        # -----------------------------
        # Calculating the average AUPRC
        auprc = np.zeros(num_classes)
        for j in range(num_classes):
            if freq[j] != 0:
                ind = ~np.isnan(avg_precis[:,j])
                precis = avg_precis[ind,j]
                recall = avg_recall[ind,j]
                # Extend to zero recall (by setting to last non-NaN value)
                precis = np.insert(precis, 0, precis[0])
                recall = np.insert(recall, 0, 0)
                auprc[j] = auc(recall, precis)

        weights = sum(y_true.values) / np.sum(y_true.values)
        AUPRC   = np.sum( auprc / num_classes_occuring )
        AUPRC_w = np.sum( auprc * weights )

        # ----------------------------
        # Calculating the pooled AUPRC
        ind = ~np.isnan(poo_precis)
        precis = poo_precis[ind]
        recall = poo_recall[ind]
        # Extend to zero recall (by setting to last non-NaN value)
        precis = np.insert(precis, 0, precis[0])
        recall = np.insert(recall, 0, 0)
        pooled = auc(recall, precis)

        return AUROC, AUPRC, AUPRC_w, pooled

    def CLUS_multiclass_classification_measures(self, y_pred, y_true, thresholds=np.linspace(0, 1, 51)):
        """Calculates the multiclass classification measures in the same way as CLUS.

        The PR curves are built with linear interpolation: between each calculated value
        of true positives (TP), CLUS considers all integer TP values in between, and uses
        a linear interpolation to get a floating value FP at the corresponding TP's.
        Formula: interFP = (FP - prevFP)/(TP - prevTP) * (interTP - prevTP)

        There is still a lot of room for optimization. A first point that should be addressed
        is sorting the predictions before each class run. Then we can iterate over the prediction
        list until we get a value bigger than the current threshold. For the corresponding code
        in CLUS, see the while loop in clus/error/ROCAndPRCurve.java/enumerateThresholdsSelected.
        (np.unique() might be useful, returns the sorted unique values of an array)
        """
        from sklearn.metrics import auc
        
        assert all([0 <= thr <= 1 for thr in thresholds]), "Thresholds should be in [0,1]!"

        # Some convenience variables
        num_positive = np.sum(y_true).values
        num_negative = len(y_true.index) - num_positive
        freq = num_positive / len(y_true.index) # Vector of class frequencies (as outputted by clus)
        num_samples = y_true.shape[0]
        num_classes = y_true.shape[1]
        num_classes_occuring = sum(freq != 0) # = sum( np.any(y_true.values == 1, axis=0) )

        # -----------------------------------------------------
        # Calculating the points on the precision-recall curves
        thresholds = sorted(thresholds, reverse=True)
        pooledTPFP = np.zeros((len(thresholds), 2))
        auprc = np.zeros(num_classes)
        auroc = np.zeros(num_classes)
        for col in range(num_classes):
            if freq[col] != 0: # Only consider classes occuring in y_true
                firstPoint = True
                true = y_true.values[:,col]
                pred = y_pred[:,col]
                classPrecis = []
                classRecall = []
                roc_tpr = [0]
                roc_fpr = [0]
                prevTP = 0
                prevFP = 0
                for i, threshold in enumerate(thresholds):
                    TP = sum(( true) & (pred >= threshold))
                    FP = sum((~true) & (pred >= threshold))

                    pooledTPFP[i,:] += [TP,FP]

                    if (TP != prevTP or FP != prevFP):
                        # For ROC
                        roc_tpr.append( TP/num_positive[col] )
                        roc_fpr.append( FP/num_negative[col] )

                        # For PR
                        if firstPoint:
                            classPrecis.append(TP/(TP+FP))
                            classRecall.append(TP/num_positive[col])
                            firstPoint = False
                        else:
                            # Taking some extra points (prevTP instead of prevTP+1) because
                            # we otherwise don't add the second point (the one after firstPoint)
                            interTP = range(prevTP, TP+1)
                            interFP = np.interp( interTP, [prevTP,TP], [prevFP,FP] ) # Linear interpol
                            classPrecis.extend( interTP / (interTP + interFP) )
                            classRecall.extend( interTP / num_positive[col] )
                        
                        prevTP = TP
                        prevFP = FP

                # Extend to zero recall
                classPrecis.insert(0, classPrecis[0])
                classRecall.insert(0, 0)

                auprc[col] = auc(classRecall, classPrecis)
                auroc[col] = auc(roc_fpr, roc_tpr) # should always have (0,0) and (1,1)

        # -----------------------------
        # Calculating the AUROC
        AUROC = np.sum( auroc / num_classes_occuring )

        # -----------------------------
        # Calculating the average AUPRC
        weights = sum(y_true.values) / np.sum(y_true.values)
        AUPRC   = np.sum( auprc / num_classes_occuring )
        AUPRC_w = np.sum( auprc * weights )

        # ----------------------------
        # Calculating the pooled AUPRC
        minTP = int(min(pooledTPFP[pooledTPFP[:,0] != 0,0])) # don't count '0' for the minimum
        maxTP = int(max(pooledTPFP[:,0]))
        TP = range(minTP, maxTP+1)
        FP = np.interp(TP, pooledTPFP[:,0], pooledTPFP[:,1]) # Linear interpolation
        recall = list(TP / sum(num_positive))
        precis = list(TP / (TP + FP))
        # Extend to zero recall
        precis.insert(0, precis[0])
        recall.insert(0, 0)
        pooled = auc(recall, precis)
        return AUROC, AUPRC, AUPRC_w, pooled

    def quantify_hierarchical_constraint_violations(self, y_pred, hierarchy_structure, return_details=False):
        """
        Quantifies hierarchical constraint violations in the predictions.

        @param y_pred: Hierarchical predictions (DataFrame or numpy array) with one column per level
        @param hierarchy_structure: Dictionary with hierarchical structure {level: {parent: [children]}}
        @param return_details: If True, returns details of each violation
        @return: Dictionary with violation metrics, or tuple (metrics, details) if return_details=True
        """
        try:
            # Convert to numpy array if needed
            if hasattr(y_pred, 'values'):
                y_pred_vals = y_pred.values
            else:
                y_pred_vals = np.array(y_pred)

            if y_pred_vals.ndim == 1:
                y_pred_vals = y_pred_vals.reshape(-1, 1)

            n_samples, n_levels = y_pred_vals.shape

            # Initialize counters and structures
            violation_metrics = {
                'total_violations': 0,
                'violations_by_level': {},
                'violations_by_transition': {},
                'samples_with_violations': 0,
                'perfect_samples': 0,
                'max_violations_per_sample': 0,
                'avg_violations_per_sample': 0.0,
                'violation_depth': {}  # At what depth violations occur
            }

            # Violation details (if requested)
            violation_details = []

            # Initialize per-level counters
            for level in range(1, n_levels):
                violation_metrics['violations_by_level'][level] = 0
                violation_metrics['violation_depth'][level] = 0

            for sample_idx in range(n_samples):
                sample_violations = 0
                sample_details = {
                    'sample_idx': sample_idx,
                    'predictions': y_pred_vals[sample_idx].tolist(),
                    'violations': []
                }

                # Check each parent-child transition
                for level in range(1, n_levels):
                    if level in hierarchy_structure:
                        parent = y_pred_vals[sample_idx, level-1]
                        child = y_pred_vals[sample_idx, level]

                        # Check if the transition is valid
                        valid_children = hierarchy_structure[level].get(parent, [])

                        if len(valid_children) > 0 and child not in valid_children:
                            # Violation detected
                            violation_metrics['total_violations'] += 1
                            violation_metrics['violations_by_level'][level] += 1
                            violation_metrics['violation_depth'][level] += 1
                            sample_violations += 1

                            # Record violation details
                            transition_key = f"level_{level-1}_to_{level}"
                            if transition_key not in violation_metrics['violations_by_transition']:
                                violation_metrics['violations_by_transition'][transition_key] = 0
                            violation_metrics['violations_by_transition'][transition_key] += 1

                            violation_detail = {
                                'level': level,
                                'parent': parent,
                                'predicted_child': child,
                                'valid_children': valid_children
                            }
                            sample_details['violations'].append(violation_detail)

                # Record sample statistics
                if sample_violations > 0:
                    violation_metrics['samples_with_violations'] += 1
                    violation_metrics['max_violations_per_sample'] = max(
                        violation_metrics['max_violations_per_sample'],
                        sample_violations
                    )
                else:
                    violation_metrics['perfect_samples'] += 1

                # Add details if requested
                if return_details and len(sample_details['violations']) > 0:
                    violation_details.append(sample_details)

            # Compute final metrics
            # violation_rate removed — can exceed 1 (misleading); avg_violations_per_sample is clearer
            violation_metrics['sample_violation_rate'] = violation_metrics['samples_with_violations'] / n_samples if n_samples > 0 else 0.0
            violation_metrics['avg_violations_per_sample'] = violation_metrics['total_violations'] / n_samples if n_samples > 0 else 0.0
            violation_metrics['perfect_sample_rate'] = violation_metrics['perfect_samples'] / n_samples if n_samples > 0 else 0.0

            # Compute violation distribution by level (percentage)
            violation_metrics['violation_distribution'] = {}
            if violation_metrics['total_violations'] > 0:
                for level in violation_metrics['violations_by_level']:
                    count = violation_metrics['violations_by_level'][level]
                    violation_metrics['violation_distribution'][level] = count / violation_metrics['total_violations']
            
            if return_details:
                return violation_metrics, violation_details
            else:
                return violation_metrics
                
        except Exception as e:
            print(f"Error in quantify_hierarchical_constraint_violations: {e}")
            if return_details:
                return {}, []
            else:
                return {}

    def print_violation_report(self, violation_metrics, hierarchy_levels=None):
        """
        Prints a detailed hierarchical constraint violation report.

        @param violation_metrics: Result from quantify_hierarchical_constraint_violations
        @param hierarchy_levels: Number of hierarchy levels (optional, for formatting)
        """
        try:
            if not violation_metrics:
                print("No violation metrics available.")
                return

            print(f"\n{'='*70}")
            print(f"HIERARCHICAL CONSTRAINT VIOLATION REPORT")
            print(f"{'='*70}")

            print(f"\n=== GENERAL STATISTICS ===")
            print(f"Total violations:             {violation_metrics.get('total_violations', 0)}")
            print(f"Samples with violations:      {violation_metrics.get('samples_with_violations', 0)}")
            print(f"Sample violation rate:        {violation_metrics.get('sample_violation_rate', 0.0):.4f}")
            print(f"Perfect samples:              {violation_metrics.get('perfect_samples', 0)}")
            print(f"Perfect sample rate:          {violation_metrics.get('perfect_sample_rate', 0.0):.4f}")
            print(f"Avg violations per sample:    {violation_metrics.get('avg_violations_per_sample', 0.0):.4f}")
            print(f"Max violations per sample:    {violation_metrics.get('max_violations_per_sample', 0)}")

            violations_by_level = violation_metrics.get('violations_by_level', {})
            if violations_by_level:
                print(f"\n=== VIOLATIONS BY LEVEL ===")
                print(f"{'Level':<8} {'Violations':<12} {'Percentage':<12}")
                print("-" * 32)

                violation_distribution = violation_metrics.get('violation_distribution', {})
                for level in sorted(violations_by_level.keys()):
                    count = violations_by_level[level]
                    percentage = violation_distribution.get(level, 0.0) * 100
                    print(f"{level:<8} {count:<12} {percentage:<12.2f}%")

            violations_by_transition = violation_metrics.get('violations_by_transition', {})
            if violations_by_transition:
                print(f"\n=== VIOLATIONS BY TRANSITION ===")
                print(f"{'Transition':<20} {'Violations':<12}")
                print("-" * 32)

                for transition in sorted(violations_by_transition.keys()):
                    count = violations_by_transition[transition]
                    print(f"{transition:<20} {count:<12}")

            total_violations = violation_metrics.get('total_violations', 0)
            sample_violation_rate = violation_metrics.get('sample_violation_rate', 0.0)

            print(f"\n=== HIERARCHICAL QUALITY ANALYSIS ===")
            if total_violations == 0:
                quality = "EXCELLENT"
                print(f"Hierarchy quality: {quality}")
                print("No violations detected — perfect hierarchy!")
            elif sample_violation_rate < 0.05:
                quality = "VERY GOOD"
                print(f"Hierarchy quality: {quality}")
                print("Few violations — hierarchy well respected.")
            elif sample_violation_rate < 0.20:
                quality = "GOOD"
                print(f"Hierarchy quality: {quality}")
                print("Some violations — hierarchy partially respected.")
            elif sample_violation_rate < 0.50:
                quality = "FAIR"
                print(f"Hierarchy quality: {quality}")
                print("Many violations — issues in hierarchical structure.")
            else:
                quality = "POOR"
                print(f"Hierarchy quality: {quality}")
                print("Excessive violations — hierarchy not being respected.")

            print(f"{'='*70}")

        except Exception as e:
            print(f"Error printing violation report: {e}")

    def compare_violation_metrics(self, metrics_dict, model_names=None):
        """
        Compares violation metrics across models.

        @param metrics_dict: Dictionary with {model_name: violation_metrics}
        @param model_names: List of model names (optional)
        """
        try:
            if not metrics_dict:
                print("No metrics to compare.")
                return

            print(f"\n{'='*80}")
            print(f"VIOLATION COMPARISON ACROSS MODELS")
            print(f"{'='*80}")

            models = list(metrics_dict.keys())
            if model_names:
                models = model_names

            print(f"\n=== COMPARATIVE SUMMARY ===")
            print(f"{'Model':<15} {'Tot.Viol':<10} {'Viol Rate':<12} {'Sample Viol':<15} {'Quality':<12}")
            print("-" * 78)

            for model in models:
                if model in metrics_dict:
                    metrics = metrics_dict[model]
                    total_viol = metrics.get('total_violations', 0)
                    viol_rate = metrics.get('violation_rate', 0.0)
                    sample_viol_rate = metrics.get('sample_violation_rate', 0.0)

                    if sample_viol_rate == 0:
                        quality = "EXCELLENT"
                    elif sample_viol_rate < 0.05:
                        quality = "VERY GOOD"
                    elif sample_viol_rate < 0.20:
                        quality = "GOOD"
                    elif sample_viol_rate < 0.50:
                        quality = "FAIR"
                    else:
                        quality = "POOR"

                    print(f"{model:<15} {total_viol:<10} {viol_rate:<12.4f} {sample_viol_rate:<15.4f} {quality:<12}")

            # Find best and worst model
            best_model  = min(models, key=lambda m: metrics_dict[m].get('violation_rate', float('inf'))) if models else None
            worst_model = max(models, key=lambda m: metrics_dict[m].get('violation_rate', 0)) if models else None

            if best_model and worst_model and len(models) > 1:
                print(f"\n=== MODEL RANKING ===")
                print(f"Best model  (fewest violations): {best_model}")
                print(f"Worst model (most violations):   {worst_model}")

            print(f"{'='*80}")

        except Exception as e:
            print(f"Error comparing violation metrics: {e}")

    def evaluate_fold(self, y_true, y_pred, fold_idx=None, hierarchy_structure=None):
        """Evaluate a single fold with all metrics including hierarchical constraint violations."""
        try:
            # Convert to numpy if needed
            if hasattr(y_true, 'values'):
                y_true_vals = y_true.values
                y_true_df = y_true
            else:
                y_true_vals = np.array(y_true)
                y_true_df = pd.DataFrame(y_true_vals)

            if hasattr(y_pred, 'values'):
                y_pred_vals = y_pred.values
                y_pred_df = y_pred
            else:
                y_pred_vals = np.array(y_pred)
                y_pred_df = pd.DataFrame(y_pred_vals)

            # Calculate all metrics
            performance = self.micro_auc(y_pred_vals, y_true_vals)
            global_metrics = self.calculate_all_hierarchical_metrics(y_true_vals, y_pred_vals)
            per_class_metrics = self.calculate_per_class_hierarchical_metrics(y_true_vals, y_pred_vals)
            traditional_class_metrics = self.calculate_traditional_class_metrics(y_true_vals, y_pred_vals)

            # Use the standard multiclass_classification_measures function
            try:
                AUROC, AUPRC, AUPRC_w, pooled_AUPRC = self.multiclass_classification_measures(
                    y_pred_vals, y_true_df
                )
            except Exception as e:
                print(f"Error calculating multiclass measures: {e}")
                AUROC = AUPRC = AUPRC_w = pooled_AUPRC = 0.0

            # Calculate hierarchical constraint violations if hierarchy structure is provided
            violation_metrics = {}
            if hierarchy_structure:
                try:
                    violation_metrics = self.quantify_hierarchical_constraint_violations(
                        y_pred_df, hierarchy_structure, return_details=False
                    )
                except Exception as e:
                    print(f"Error calculating violation metrics: {e}")
                    violation_metrics = {}

            return {
                'fold': fold_idx,
                'performance': performance,
                'global_metrics': global_metrics,
                'per_class_metrics': per_class_metrics,
                'traditional_class_metrics': traditional_class_metrics,
                'AUROC': AUROC,
                'AUPRC': AUPRC,
                'AUPRC_w': AUPRC_w,
                'pooled_AUPRC': pooled_AUPRC,
                'violation_metrics': violation_metrics
            }

        except Exception as e:
            print(f"Error in evaluate_fold: {e}")
            return None

    def evaluate_fold_hierarchical(self, y_true, y_pred_hard, y_pred_proba_per_level,
                                   level_class_mappings, fold_idx=None, hierarchy_structure=None):
        """
        Evaluate a hierarchical classifier fold using correct input types per metric group.

        - hP, hR, hF: computed from y_pred_hard (class codes), correct by design.
        - AUROC, AUPRC, AUPRC_w, pooled_AUPRC: computed per level from y_pred_proba_per_level
          (normalized probability matrices), then averaged across levels.

        Args:
            y_true: DataFrame or array of shape (n_samples, n_levels) with true class codes.
            y_pred_hard: DataFrame or array of shape (n_samples, n_levels) with predicted class codes.
            y_pred_proba_per_level: dict {level (1-based): np.array (n_samples, n_classes_at_level)}
                Probability matrices as returned by DTEHierarchical_LCL.predict_proba().
            level_class_mappings: dict {level: {col_idx: class_code}}
                Maps matrix column indices to class codes, as returned by predict_proba().
            fold_idx: fold number for display.
            hierarchy_structure: hierarchy dict for violation analysis.

        Returns:
            dict with all metrics, including per-level AUROC/AUPRC.
        """
        try:
            y_true_vals = y_true.values if hasattr(y_true, 'values') else np.array(y_true)
            y_pred_vals = y_pred_hard.values if hasattr(y_pred_hard, 'values') else np.array(y_pred_hard)
            y_pred_df = y_pred_hard if hasattr(y_pred_hard, 'values') else pd.DataFrame(y_pred_vals)

            # hP / hR / hF — use hard class code predictions (correct)
            global_metrics = self.calculate_all_hierarchical_metrics(y_true_vals, y_pred_vals)
            per_class_metrics = self.calculate_per_class_hierarchical_metrics(y_true_vals, y_pred_vals)
            traditional_class_metrics = self.calculate_traditional_class_metrics(y_true_vals, y_pred_vals)

            # AUROC / AUPRC — compute per level using proper probabilities, then average
            level_auroc, level_auprc, level_auprc_w, level_pooled = [], [], [], []

            for level in sorted(y_pred_proba_per_level.keys()):
                level_idx = level - 1  # 0-based column in y_true_vals
                level_true_codes = y_true_vals[:, level_idx]
                proba_matrix = y_pred_proba_per_level[level]          # (n_samples, n_classes)
                class_mapping = level_class_mappings[level]           # {col_idx: class_code}
                n_classes = proba_matrix.shape[1]

                # Binarize true labels for this level using the same column order as proba_matrix
                y_true_binary = np.zeros((len(level_true_codes), n_classes))
                for sample_idx, true_code in enumerate(level_true_codes):
                    for col_idx, class_code in class_mapping.items():
                        if class_code == true_code:
                            y_true_binary[sample_idx, col_idx] = 1
                            break

                y_true_level_df = pd.DataFrame(y_true_binary)

                try:
                    AUROC, AUPRC, AUPRC_w, pooled = self.multiclass_classification_measures(
                        proba_matrix, y_true_level_df
                    )
                    level_auroc.append(AUROC)
                    level_auprc.append(AUPRC)
                    level_auprc_w.append(AUPRC_w)
                    level_pooled.append(pooled)
                except Exception as e:
                    print(f"Warning: Could not compute AUROC/AUPRC for level {level}: {e}")

            AUROC = float(np.mean(level_auroc)) if level_auroc else 0.0
            AUPRC = float(np.mean(level_auprc)) if level_auprc else 0.0
            AUPRC_w = float(np.mean(level_auprc_w)) if level_auprc_w else 0.0
            pooled_AUPRC = float(np.mean(level_pooled)) if level_pooled else 0.0

            # Violation metrics
            violation_metrics = {}
            if hierarchy_structure:
                try:
                    violation_metrics = self.quantify_hierarchical_constraint_violations(
                        y_pred_df, hierarchy_structure, return_details=False
                    )
                except Exception as e:
                    print(f"Error calculating violation metrics: {e}")

            return {
                'fold': fold_idx,
                'global_metrics': global_metrics,
                'per_class_metrics': per_class_metrics,
                'traditional_class_metrics': traditional_class_metrics,
                'AUROC': AUROC,
                'AUPRC': AUPRC,
                'AUPRC_w': AUPRC_w,
                'pooled_AUPRC': pooled_AUPRC,
                'level_AUROC': level_auroc,
                'level_AUPRC': level_auprc,
                'level_AUPRC_w': level_auprc_w,
                'violation_metrics': violation_metrics,
            }

        except Exception as e:
            print(f"Error in evaluate_fold_hierarchical: {e}")
            return None

    def print_fold_results(self, results, hierarchy_levels):
        """Print detailed results for a fold including hierarchical constraint violations."""
        if not results:
            return

        fold_idx = results.get('fold', 'N/A')
        performance = results.get('performance', results.get('AUROC', 0.0))
        global_metrics = results['global_metrics']
        per_class_metrics = results['per_class_metrics']
        traditional_class_metrics = results['traditional_class_metrics']
        AUROC = results['AUROC']
        AUPRC = results['AUPRC']
        AUPRC_w = results['AUPRC_w']
        pooled_AUPRC = results['pooled_AUPRC']
        violation_metrics = results.get('violation_metrics', {})
        
        print(f"\n{'='*80}")
        print(f"FOLD {fold_idx} RESULTS")
        print(f"{'='*80}")
        print(f"Performance (Micro AUC): {performance:.4f}")
        
        print(f"\n=== GLOBAL HIERARCHICAL METRICS ===")
        print(f"hP (Hierarchical Precision):  {global_metrics['hP']:.4f}")
        print(f"hC (Hierarchical Coverage):   {global_metrics['hC']:.4f}")
        print(f"hF (Hierarchical F-measure):  {global_metrics['hF']:.4f}")
        
        print(f"\n=== MULTICLASS CLASSIFICATION MEASURES ===")
        print(f"AUROC (Area Under ROC):              {AUROC:.4f}")
        print(f"AUPRC (Avg Area Under PR):           {AUPRC:.4f}")
        print(f"AUPRC_weighted:                      {AUPRC_w:.4f}")
        print(f"Pooled AUPRC (Micro-avg):            {pooled_AUPRC:.4f}")
        
        # Print hierarchical constraint violations if available
        if violation_metrics:
            print(f"\n=== HIERARCHICAL CONSTRAINT VIOLATIONS ===")
            total_violations = violation_metrics.get('total_violations', 0)
            sample_violation_rate = violation_metrics.get('sample_violation_rate', 0.0)
            perfect_sample_rate = violation_metrics.get('perfect_sample_rate', 0.0)
            avg_violations_per_sample = violation_metrics.get('avg_violations_per_sample', 0.0)
            
            print(f"Total violations:                    {total_violations}")
            print(f"Sample violation rate:               {sample_violation_rate:.4f}")
            print(f"Perfect sample rate:                 {perfect_sample_rate:.4f}")
            print(f"Avg violations per sample:           {avg_violations_per_sample:.4f}")
            
        print(f"\n=== PER-CLASS METRICS (TRADITIONAL) ===")
        for level_idx in range(hierarchy_levels):
            print(f"\n--- Level {level_idx+1} Classes ---")
            level_classes = {}
            for class_key, metrics in traditional_class_metrics.items():
                if f"level_{level_idx+1}_" in class_key:
                    class_val = class_key.split("_class_")[1]
                    level_classes[class_val] = metrics
            
            if level_classes:
                print(f"{'Class':<8} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}")
                print("-" * 54)
                for class_val in sorted(level_classes.keys(), key=lambda x: float(x)):
                    metrics = level_classes[class_val]
                    print(f"{class_val:<8} {metrics['precision']:<10.4f} {metrics['recall']:<10.4f} {metrics['f1_score']:<10.4f} {metrics['support']:<8}")
        
        print(f"\n=== PER-CLASS METRICS (HIERARCHICAL) ===")
        if per_class_metrics:
            print(f"{'Class':<20} {'hP':<8} {'hR':<8} {'hF':<8} {'Samples':<8}")
            print("-" * 52)
            for class_key in sorted(per_class_metrics.keys()):
                metrics = per_class_metrics[class_key]
                print(f"{class_key:<20} {metrics['hP']:<8.4f} {metrics['hR']:<8.4f} {metrics['hF']:<8.4f} {metrics['samples']:<8}")
        
        print(f"{'='*80}")

    def print_overall_results(self, all_results):
        """Print overall results across all folds including hierarchical violations."""
        if not all_results:
            return
        
        print(f"\n{'='*80}")
        print(f"OVERALL RESULTS ACROSS ALL FOLDS")
        print(f"{'='*80}")
        
        # Extract basic metrics
        performances = [result.get('performance', result.get('AUROC', 0.0)) for result in all_results if result]
        hP_values = [result['global_metrics']['hP'] for result in all_results if result]
        hC_values = [result['global_metrics']['hC'] for result in all_results if result]
        hF_values = [result['global_metrics']['hF'] for result in all_results if result]
        auroc_values = [result['AUROC'] for result in all_results if result]
        auprc_values = [result['AUPRC'] for result in all_results if result]
        auprc_w_values = [result.get('AUPRC_w', 0) for result in all_results if result]
        pooled_auprc_values = [result.get('pooled_AUPRC', 0) for result in all_results if result]
        
        print(f"Performance (Micro AUC):     {np.mean(performances):.4f} ± {np.std(performances):.4f}")
        print(f"hP (Hierarchical Precision): {np.mean(hP_values):.4f} ± {np.std(hP_values):.4f}")
        print(f"hC (Hierarchical Coverage):  {np.mean(hC_values):.4f} ± {np.std(hC_values):.4f}")
        print(f"hF (Hierarchical F-measure): {np.mean(hF_values):.4f} ± {np.std(hF_values):.4f}")
        print(f"AUROC:                       {np.mean(auroc_values):.4f} ± {np.std(auroc_values):.4f}")
        print(f"AUPRC:                       {np.mean(auprc_values):.4f} ± {np.std(auprc_values):.4f}")
        
        if auprc_w_values and any(v > 0 for v in auprc_w_values):
            print(f"AUPRC_weighted:              {np.mean(auprc_w_values):.4f} ± {np.std(auprc_w_values):.4f}")
        if pooled_auprc_values and any(v > 0 for v in pooled_auprc_values):
            print(f"Pooled AUPRC:                {np.mean(pooled_auprc_values):.4f} ± {np.std(pooled_auprc_values):.4f}")
        
        # Extract violation metrics if available
        sample_violation_rates = []
        perfect_sample_rates = []
        avg_violations_per_sample = []
        
        for result in all_results:
            if result and 'violation_metrics' in result:
                violation_metrics = result['violation_metrics']
                sample_violation_rates.append(violation_metrics.get('sample_violation_rate', 0.0))
                perfect_sample_rates.append(violation_metrics.get('perfect_sample_rate', 0.0))
                avg_violations_per_sample.append(violation_metrics.get('avg_violations_per_sample', 0.0))
        
        # Print violation metrics if available
        if sample_violation_rates and any(rate > 0 for rate in sample_violation_rates + perfect_sample_rates + avg_violations_per_sample):
            print(f"\n=== HIERARCHICAL CONSTRAINT VIOLATIONS ===")
            print(f"Sample violation rate:       {np.mean(sample_violation_rates):.4f} ± {np.std(sample_violation_rates):.4f}")
            print(f"Perfect sample rate:         {np.mean(perfect_sample_rates):.4f} ± {np.std(perfect_sample_rates):.4f}")
            print(f"Avg violations per sample:   {np.mean(avg_violations_per_sample):.4f} ± {np.std(avg_violations_per_sample):.4f}")
        
        print(f"{'='*80}")