from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score	
from OSFeatures import OSFeatures
from TEFeatures import TEFeatures
class DTE:
		
	def __init__(self,
		task,
		features = True,
		output_space_features = False,
		tree_embedding_features = True,
		leaves_only = False,
		):
		assert(output_space_features or tree_embedding_features), "Either predictions or predictions should be true"

		self.task = task
#		print(self.task)
#		print(leaves_only)

		assert (task == "mtr" or task == "mlc"), 'The parameter (task) should be equal "mtr" for multi-target regression or "mlc" for multi-label classification'
		if task == "mtr":
			self.evaluate = self.evaluateMTR
			self.columns = ["TrainPerLayer_aRRMSE"]	
			self.best_value = np.argmin
			# print (self.best_value)
		elif task == "mlc":
			self.evaluate = self.evaluateMLC	
			self.columns = ["TrainPerLayer_microAUC"]
			self.best_value = np.argmax

		self.models = []		
		self.n_folds = 3 # number of folds used for inner cross-validation procedures

		self.n_trees_rf = 150 
		self.n_trees_et = 150

		self.n_trees_rf = 15
		self.n_trees_et = 15

		self.output_space_features = output_space_features
		
		if output_space_features:
			self.os_generator = OSFeatures(n_folds=self.n_folds,
								  		n_trees_rf=self.n_trees_rf,
										n_trees_et=self.n_trees_et)
		self.models_max_depth = 10
		self.models_max_depth = 2

		self.features = features


		self.train_predictions_probabilities = []
		self.test_predictions_probabilities = []

		self.percentage_removal = 0.95
#		self.pca_components = np.array([1, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95 ])
		self.pca_components = np.array([1, 0.01])

		self.sample_size = 0.5 # sample size use to generate tree-embedding features

		self.optimal_nb_components = []
		self.pcas_rf = [] 
		self.pcas_et = [] 
	
		self.model_pca_rf = []
		self.model_pca_et = []

		self.tree_embedding_features = tree_embedding_features

		if self.tree_embedding_features:
			self.te_generator = TEFeatures(
										evaluate = self.evaluate,
										best_performance = self.best_value,
										n_folds=self.n_folds,
								  		n_trees_rf=self.n_trees_rf,
										n_trees_et=self.n_trees_et,
										percentage_removal = self.percentage_removal,
										pca_components = self.pca_components,
										sample_size = self.sample_size,
										leaves_only = leaves_only)

	def fit(self, train_x, train_y):
		
		train_performance = []		
		self.mean_y = np.mean(train_y,axis=0).values
		#print("adding layer")
		self.models.append(self.add_layer(train_x, train_x, train_y))
		train_predictions = self.predict_proba_layer(train_x, train_x, 0)

		train_performance.append(self.evaluate(train_predictions, train_y))		
		extra_features_train_rf, extra_features_train_et  = self.get_extra_features_train(train_x, train_x, train_y, 0, train=True) 	
	
		if self.features:
			new_train_x_rf = pd.concat((train_x, extra_features_train_rf), ignore_index=True, axis=1)			
			new_train_x_et = pd.concat((train_x, extra_features_train_et), ignore_index=True, axis=1)			
		else:	
			new_train_x_rf = extra_features_train_rf
			new_train_x_et = extra_features_train_et
		for i in range(1, self.models_max_depth):
			#print("Layer " + str(i))
			self.models.append(self.add_layer(new_train_x_rf, new_train_x_et,  train_y))
			train_predictions = self.predict_proba_layer(new_train_x_rf, new_train_x_et, i)
			train_performance.append(self.evaluate(train_predictions, train_y))
	
			self.train_predictions_probabilities.append(pd.DataFrame(train_predictions))
	
			extra_features_train_rf, extra_features_train_et = self.get_extra_features_train(new_train_x_rf, new_train_x_et, train_y, i, train=True) 	
			
			if self.features:
				new_train_x_rf = pd.concat((train_x, extra_features_train_rf), ignore_index=True, axis=1)
				new_train_x_et = pd.concat((train_x, extra_features_train_et), ignore_index=True, axis=1)
			else:	
				new_train_x_rf = extra_features_train_rf
				new_train_x_et = extra_features_train_et
		performance = np.array(train_performance)		
	
		self.performance = pd.DataFrame(performance)
		self.performance.columns = self.columns

		self.output_nb_components = pd.DataFrame(self.optimal_nb_components, columns = ["RF_percentage","RF_components", "ET_percentage","ET_components"])
		
		self.optimal_layer = self.best_value(train_performance[1:]) + 1 
	
	def predict_proba_optimal_layer(self):
		return self.test_predictions_probabilities[self.optimal_layer - 1]
	def add_layer(self, train_rf_x, train_et_x, train_y):
		rf = RandomForestRegressor(n_estimators=self.n_trees_rf, criterion = "squared_error", max_depth=None, min_samples_leaf=5, random_state=0, max_features = "sqrt", n_jobs=-1)
		et = ExtraTreesRegressor(n_estimators=self.n_trees_et, criterion = "squared_error", max_depth=None, min_samples_leaf=5, random_state=0, max_features = "sqrt", n_jobs=-1)	
		
		rf.fit(train_et_x, train_y)
		et.fit(train_rf_x, train_y)

		return (rf,et)
	def get_extra_features_train(self, x_rf, x_et, y, iteration, train):
		extra_features_et = pd.DataFrame()
		extra_features_rf = pd.DataFrame()
		if self.output_space_features:
			#extra_features_predictions = self.predictions_features(x_rf, x_et, y, iteration, train)
			extra_features_predictions = self.os_generator.get_features_train(x_rf, x_et, y)	
			extra_features_predictions.columns = ["pred_layer_" + str(iteration + 1) + "_target_" + str(i + 1) for i in range(extra_features_predictions.shape[1])]
			extra_features_rf = pd.concat((extra_features_rf, extra_features_predictions), ignore_index=True, axis=1)
			extra_features_et = pd.concat((extra_features_et, extra_features_predictions), ignore_index=True, axis=1)
		
		if self.tree_embedding_features:
			#extra_features_paths_rf, extra_features_paths_et = self.paths_features(x_rf, x_et, y, iteration, train)
			#print("generate tree embeddings")
			extra_features_paths_rf, extra_features_paths_et = self.te_generator.get_features_train(x_rf, x_et, y)
			
			extra_features_paths_rf.columns = ["path_layer_rf_" + str(iteration + 1) + "_path_" + str(i + 1) for i in range(extra_features_paths_rf.shape[1])]
			extra_features_rf = pd.concat((extra_features_rf, extra_features_paths_rf), ignore_index=True, axis=1) 

			extra_features_paths_et.columns = ["path_layer_et_" + str(iteration + 1) + "_path_" + str(i + 1) for i in range(extra_features_paths_et.shape[1])]
			extra_features_et = pd.concat((extra_features_et, extra_features_paths_et), ignore_index=True, axis=1) 		

		return extra_features_rf, extra_features_et
	
	def get_extra_features_test(self, x_rf, x_et, iteration):
		extra_features_et = pd.DataFrame()
		extra_features_rf = pd.DataFrame()
		if self.output_space_features:
			extra_features_predictions = self.predict_proba_layer(x_rf, x_et, iteration)
			#extra_features_predictions = self.os_generator.get_features_test(x_rf, x_et, y)	
			
			extra_features_rf = pd.concat((extra_features_rf, extra_features_predictions), ignore_index=True, axis=1)
			extra_features_et = pd.concat((extra_features_et, extra_features_predictions), ignore_index=True, axis=1)
		
		if self.tree_embedding_features:
			#extra_features_paths_rf, extra_features_paths_et = self.paths_features(x_rf, x_et, y, iteration, train)
			extra_features_paths_rf, extra_features_paths_et = self.te_generator.get_features_test(x_rf, x_et, iteration)
			
			extra_features_paths_rf.columns = ["path_layer_rf_" + str(iteration + 1) + "_path_" + str(i + 1) for i in range(extra_features_paths_rf.shape[1])]
			extra_features_rf = pd.concat((extra_features_rf, extra_features_paths_rf), ignore_index=True, axis=1) 

			extra_features_paths_et.columns = ["path_layer_et_" + str(iteration + 1) + "_path_" + str(i + 1) for i in range(extra_features_paths_et.shape[1])]
			extra_features_et = pd.concat((extra_features_et, extra_features_paths_et), ignore_index=True, axis=1) 		

		return extra_features_rf, extra_features_et
	
	def micro_auc(self, y_pred, y_true):
		return roc_auc_score(y_true, y_pred, average = "micro")

	def evaluateMLC(self, y_pred, y_true):	
		return self.micro_auc(y_pred, y_true)

	def evaluateMTR(self, y_pred, y_true):
		return self.aRRMSE(y_pred, y_true)
	
	def aRRMSE(self, y_pred, y_true):
		numerator = np.sum((y_true.values - y_pred) ** 2 , axis=0)
		denominator = np.sum((y_true.values - self.mean_y) ** 2 , axis=0)
		return np.mean(np.sqrt(numerator/denominator))
	def predict_proba_layer(self, x_rf, x_et, iteration):
		predictions_rf = np.array([tree.predict(x_et.astype(float)) for tree in self.models[iteration][0].estimators_])
		predictions_et = np.array([tree.predict(x_rf.astype(float)) for tree in self.models[iteration][1].estimators_])
		final_predictions = pd.DataFrame(np.mean(np.append(predictions_rf, predictions_et,axis=0),axis=0))
		return final_predictions

	def predict(self, test_x):
		
		test_performance = []
		test_predictions = self.predict_proba_layer(test_x, test_x, 0)
		extra_features_test_rf, extra_features_test_et = self.get_extra_features_test(test_x, test_x, 0)
	
		if self.features:
			new_test_x_rf = pd.concat((test_x, extra_features_test_rf), ignore_index=True, axis=1)			
			new_test_x_et = pd.concat((test_x, extra_features_test_et), ignore_index=True, axis=1)	

		else:	
			new_test_x_rf = extra_features_test_rf
			new_test_x_et = extra_features_test_et
		for i in range(1, self.optimal_layer + 1):
			test_predictions = self.predict_proba_layer(new_test_x_rf, new_test_x_et, i)
			extra_features_test_rf, extra_features_test_et  = self.get_extra_features_test(new_test_x_rf, new_test_x_et, i)
			if self.features:
				new_test_x_rf = pd.concat((test_x, extra_features_test_rf), ignore_index=True, axis=1)			
				new_test_x_et = pd.concat((test_x, extra_features_test_et), ignore_index=True, axis=1)			
			else:	
				new_test_x_rf = extra_features_test_rf
				new_test_x_et = extra_features_test_et			
		return test_predictions
