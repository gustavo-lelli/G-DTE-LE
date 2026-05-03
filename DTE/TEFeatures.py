import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import ExtraTreesRegressor
#from sklearn.decomposition import PCA
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OneHotEncoder
import warnings
warnings.filterwarnings("ignore")
class TEFeatures:

    def __init__(self,
                 evaluate, # microAUROC for MLC or aRRMSE for multi-target regression,
                 best_performance, 
                 n_folds = 3,
                 n_trees_rf = 100,
                 n_trees_et = 100,
                 percentage_removal = 0.95,
                 pca_components = [1, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95],
                 sample_size = 0.5,
                 skip_components_optimization = True,
                 leaves_only = False,
                 ):
        self.evaluate = evaluate
        self.best_performance = best_performance
        self.n_folds = n_folds
        self.n_trees_rf = n_trees_rf 
        self.n_trees_et = n_trees_et

        self.skip_components_optimization = skip_components_optimization
        self.percentage_removal = percentage_removal

        self.pca_components = pca_components

        self.sample_size = sample_size # sample size use to generate tree-embedding features

        self.optimal_nb_components = []
        self.pcas_rf = [] 
        self.pcas_et = [] 

        self.model_pca_rf = []
        self.model_pca_et = []

        self.leaves_only = leaves_only
        self.leaf_encoders_rf = []
        self.leaf_encoders_et = []
        self.e = 0.001
    def get_features_train(self,
                            x_rf, 
                            x_et, 
                            y, 
                            ):
        rf = RandomForestRegressor(n_estimators=self.n_trees_rf, criterion = "squared_error", max_depth=None, min_samples_leaf=5, random_state=0, max_features = "sqrt", n_jobs=-1)
        et = ExtraTreesRegressor(n_estimators=self.n_trees_et, criterion = "squared_error", max_depth=None, min_samples_leaf=5, random_state=0, max_features = "sqrt", n_jobs=-1)	
        self.model_pca_rf.append(rf)
        self.model_pca_et.append(et)
        rf_decision_path = self.decision_paths(x_rf, y, rf)
        et_decision_path = self.decision_paths(x_et, y, et)
            
        rf_transformed_features = rf_decision_path[-2]
        et_transformed_features = et_decision_path[-2]

        self.pcas_rf.append(rf_decision_path[:3]) 
        self.pcas_et.append(et_decision_path[:3])
        self.optimal_nb_components.append((rf_decision_path[-1], rf_decision_path[2].n_components, et_decision_path[-1], et_decision_path[2].n_components))
        rf = pd.DataFrame(rf_transformed_features)
        et = pd.DataFrame(et_transformed_features)
        return rf,et
    def get_features_test(self,
                            x_rf, 
                            x_et,
                            iteration):
            
        # rf_decision_path = self.model_pca_rf[iteration].decision_path(x_rf)[0].todense()
        rf_selected_indexes = self.pcas_rf[iteration][1]
        rf_weights = self.pcas_rf[iteration][0]
        rf_pca = self.pcas_rf[iteration][2]
        rf_pca_input = self._filter_decision_paths_test(self.model_pca_rf[iteration],
                                                            x_rf,
                                                            rf_selected_indexes,
                                                            rf_weights)

        # et_decision_path = self.model_pca_et[iteration].decision_path(x_et)[0].todense()
        et_selected_indexes = self.pcas_et[iteration][1]
        et_weights = self.pcas_et[iteration][0]
        et_pca = self.pcas_et[iteration][2]
#        et_selected_nodes = et_decision_path[:, et_selected_indexes]
        
        et_pca_input = self._filter_decision_paths_test(self.model_pca_et[iteration],
                                                            x_et,
                                                            et_selected_indexes,
                                                            et_weights)
        #et_pca_input = self._multiply_weights_nodes(et_selected_nodes, et_weights)
        et_transformed_features = et_pca.transform(et_pca_input)


#        rf_selected_nodes = rf_decision_path[:, rf_selected_indexes]
#        rf_pca_input = np.array(np.multiply(rf_selected_nodes, rf_weights))

 
        #rf_pca_input = self._multiply_weights_nodes(rf_selected_nodes, rf_weights)

        rf_transformed_features = rf_pca.transform(rf_pca_input)

                
        rf = pd.DataFrame(rf_transformed_features)
        et = pd.DataFrame(et_transformed_features)

        return rf,et
    
    def decision_paths(self, train_x, train_y, model):
        
        n_components = self.pca_components
        best_performance = np.zeros(len(n_components)) 
		
		# valid_y = train_y.sample(frac = self.sample_size, random_state = 0)
        valid_y = train_y.sample(frac = self.sample_size, random_state = 0)

        valid_x = train_x.loc[valid_y.index]
		# print (valid_y.shape)
        if self.skip_components_optimization:
            best_component = 0.01 
        else:
            kfold = KFold(n_splits=self.n_folds, shuffle=True, random_state = 0)
            
            for train_index, test_index in kfold.split(valid_x):	
                model_fold = clone(model)
                train_fold_x, train_fold_y = valid_x.iloc[train_index], valid_y.iloc[train_index] 
                test_fold_x, test_fold_y = valid_x.iloc[test_index], valid_y.iloc[test_index] 
                model_fold.fit(train_fold_x, train_fold_y)
                performance = np.zeros(len(n_components))					

                selected_indexes, weights, pca_input = self._filter_decision_paths_train(model_fold, train_fold_x)

                if pca_input.shape[1] > 0: 
                    for i,c in enumerate(n_components):
                        components = self._get_nb_components(c, pca_input)
                        if components > 0:
                            pca = TruncatedSVD(n_components=components, random_state=0)                        
                            pca.fit(pca_input)
                            train_pca = pca.transform(pca_input)

                            model_c = clone(model)
                            model_c.fit(train_pca, train_fold_y)

                            # paths_test = model_fold.decision_path(test_fold_x)[0].todense()
                            # selected_nodes_test = paths_test[:,selected_indexes[1]]
                            # pca_input_test = self._multiply_weights_nodes(selected_nodes_test, weights)

                            pca_input_test = self._filter_decision_paths_test(model_fold,
                                                                            test_fold_x,
                                                                            selected_indexes,
                                                                            weights)
                            test_pca = pca.transform(pca_input_test)
                            test_pred = model_c.predict(test_pca)
                            
                            performance[i] = self.evaluate(test_pred, test_fold_y)
                    best_performance += performance

            best_component = n_components[np.nonzero(best_performance)][self.best_performance(best_performance[np.nonzero(best_performance)])]		
        #print("fit")
        model.fit(valid_x, valid_y)
        selected_indexes, weights, pca_input = self._filter_decision_paths_train(model, train_x)
        #print(best_component)
        components = self._get_nb_components(best_component, pca_input)
        pca = TruncatedSVD(n_components=components, random_state=0)
        #print(components)
        #print(pca_input.shape)
        pca.fit(pca_input)
        #print("pca done")
        return (weights, selected_indexes, pca, pca.transform(pca_input), best_component)


    def _get_nb_components(self, 
                            percentage,
                            pca_input):
            if percentage != 1.0:
                nb_components = int(percentage * min(pca_input.shape))
            else:
                nb_components = 1
            return nb_components
    def _filter_decision_paths_train(self,
                               model,
                               x,
                               ):  ### returns weights and selected indexes of the decision paths for TRAIN!
            if self.leaves_only:
                encoder = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
                pca_input = encoder.fit_transform(model.apply(x.astype(float)))
                # encoder is stored in place of selected_indexes so get_features_test can reuse it
                return encoder, None, pca_input

            paths = model.decision_path(x)[0]  # CSR matrix

            summed_paths = np.asarray(paths.sum(axis=0)).ravel()
            selected_indexes = np.where(
                summed_paths / x.shape[0] < self.percentage_removal
            )[0]
            selected_nodes = paths[:, selected_indexes]
            selected_summed_nodes = summed_paths[selected_indexes]

            weights = self._get_weights(selected_summed_nodes)

            pca_input = self._multiply_weights_nodes(selected_nodes, weights)
            return selected_indexes, weights, pca_input

    def _filter_decision_paths_test(self,
                               model,
                               x,
                               selected_indexes,
                               weights,
                               ):  ### returns weights and selected indexes of the decision paths for TEST!
            if self.leaves_only:
                # selected_indexes holds the encoder in leaves_only mode
                encoder = selected_indexes
                return encoder.transform(model.apply(x.astype(float)))

            paths = model.decision_path(x)[0]
            selected_nodes = paths[:,selected_indexes]
            pca_input = self._multiply_weights_nodes(selected_nodes, weights)
            return pca_input
    def _get_weights(self,
                    selected_summed_nodes):
            return 1/(np.log(selected_summed_nodes + self.e ))
    
    def _multiply_weights_nodes(self,
                            selected_nodes,
                            weights):
        return selected_nodes.multiply(weights)
            