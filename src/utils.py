import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PowerTransformer
from sklearn.compose import make_column_selector, ColumnTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn import set_config
import os
from typing import Dict, List, Tuple, AnyStr
import pandas as pd
import numpy as np

def set_device_agnostic_code():
    """Returns relavant device name depending on hardware"""
    if torch.backends.mps.is_available():
        if torch.cuda.is_available():
            return "cuda"
        return "mps"
    else:
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    

def read_extracted_columns(root_dir_path: AnyStr, filenames: List[AnyStr]) -> Dict:
    columns_dict = {}
    for file in filenames:
        filepath = os.path.join(root_dir_path, file)

        with open(filepath, "r") as f:
            columns = [col.strip() for col in f.readlines() if col.strip()]      

        key_name = file.replace(".txt", "")

        columns_dict[key_name] = columns

    return columns_dict  

    

class FeatureEngineering(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        """Returns the instance of the class"""
        return self
        
    def transform(self, X:pd.DataFrame) -> pd.DataFrame:
        """Returns a copy of a given DataFrame with new features added"""
        X_copy = X.copy()
        X_copy["HomeTeamDominance"] = X_copy["HomeShots"] / np.where(X_copy["AwayShots"] == 0, 1, X_copy["AwayShots"])

        return X_copy



def build_nn_pipeline(interesting_columns: List, continues_columns:List, skewed_columns:List) -> Pipeline :
    """Builds the Pipeline for Neural Netork model"""

    set_config(transform_output="pandas")

    # Pipeline for categorical columns
    cat_pipe = Pipeline([
        ("encoding", OneHotEncoder(sparse_output=False))
    ])

    # Pipeline for continues columns
    cont_pipe = Pipeline([
        ("imputing", SimpleImputer(strategy="mean")),
        ("scaling", StandardScaler())
    ])

    # Pipeline for skewed columns
    skewed_pipe = Pipeline([
        ("imputing", SimpleImputer(strategy="mean")),
        ("skewness-reduction", PowerTransformer(method="yeo-johnson", standardize=False)),
    ])
    
    #Column Transformers
    ct_1 = ColumnTransformer([
        ("skewed_cols", skewed_pipe , skewed_columns),
    ], remainder="passthrough", verbose_feature_names_out=False)

    ct_2 = ColumnTransformer([
        ("categorical", cat_pipe,["HTResult"]),
        ("continues", cont_pipe, continues_columns)
    ], remainder="passthrough", verbose_feature_names_out=False)

    ct_3 = ColumnTransformer([
        ("empty", "passthrough", interesting_columns)
    ], remainder="drop", verbose_feature_names_out=False)

    #Main Pipeline (includes all previously defined Pipelines / Column Transformers)
    nn_main_pipe = Pipeline([
        ("preprocessing_1", ct_1),
        ("feature_engineering", FeatureEngineering()),
        ("preprocessing_2", ct_2),
        ("removing_rest_of_the_columns", ct_3)
    ])

    return nn_main_pipe

def build_rf_pipeline():
    """Builds the Pipeline for RandomForestClassifier model"""

    set_config(transform_output="pandas")
    tree_based_pipe = ColumnTransformer([
        ("categorical", OneHotEncoder(sparse_output=False), ["HTResult"]),
        ("numeric_imputer", IterativeImputer(BayesianRidge()), make_column_selector(dtype_include="number")),
        ("strings_removal", "drop", make_column_selector(dtype_include=["str", "datetime64"]))
    ], remainder="passthrough", verbose_feature_names_out=False)

    return tree_based_pipe


def map_targets(targets: pd.Series):
    pattern_map = {
        "D": 0,
        "H": 1,
        "A": 2
    }
    targets = targets.map(pattern_map)

    return targets