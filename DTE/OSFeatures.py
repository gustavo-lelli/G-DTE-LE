import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import ExtraTreesRegressor

class OSFeatures:

    def __init__(self,
                 n_folds = 3,
                 n_trees_rf = 100,
                 n_trees_et = 100):
        self.n_folds = n_folds
        self.n_trees_rf = n_trees_rf 
        self.n_trees_et = n_trees_et

    def get_features_train(self,
                           x_rf, 
                           x_et, 
                           y, 
                           ):
            kfold = KFold(n_splits = self.n_folds,  shuffle=True, random_state = 0)
            et_predictions = np.zeros(y.shape)
            rf_predictions = np.zeros(y.shape)
            for train_index, test_index in kfold.split(x_rf):
                rf = RandomForestRegressor(n_estimators=self.n_trees_rf, criterion = "squared_error", max_depth=None, min_samples_leaf=5, random_state=0, max_features = "sqrt", n_jobs=-1)
                et = ExtraTreesRegressor(n_estimators=self.n_trees_et, criterion = "squared_error", max_depth=None, min_samples_leaf=5, random_state=0, max_features = "sqrt", n_jobs=-1)	
                x_rf_train, y_train = x_rf.iloc[train_index], y.iloc[train_index]
                x_et_train = x_et.iloc[train_index]

                x_et_train = x_et.iloc[train_index]
                y_train = y.iloc[train_index]

                x_rf_test = x_rf.iloc[test_index]
                x_et_test = x_et.iloc[test_index]

                rf.fit(x_rf_train, y_train)
                et.fit(x_et_train, y_train)

                rf_predictions[test_index] = rf.predict(x_rf_test)
                et_predictions[test_index] = et.predict(x_et_test)
            predictions = (rf_predictions + et_predictions)/2
            return pd.DataFrame(predictions)
    def get_features_test(self):
        pass