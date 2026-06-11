from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd


class DropEmptyColumns(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        empty_columns = X.isnull().sum() > int(0.4 * X.shape[0])
        self.cols_to_del = list(empty_columns.loc[empty_columns == True].index)

        return self

    def transform(self, X):
        X_copy = X.copy()
        X_copy = X_copy.drop(columns=self.cols_to_del, errors="ignore")
        return X_copy
    


def drop_empty_rows(data, fraction_of_empty_data: float=0.3):
    data_copy = data.copy()
    del_threshold = int(fraction_of_empty_data * data_copy.shape[1])
    rows_to_del = data_copy.loc[data_copy.isnull().sum(axis=1) > del_threshold].index
    data_copy = data_copy.drop(rows_to_del)
    return data_copy


def change_column_datatype(data, column_name, new_dtype:str):

    data_copy = data.copy()
    if not new_dtype.startswith("datetime"):
        try:
            data_copy[column_name] = data_copy[column_name].astype(new_dtype)
        except:
            raise ValueError("Given data type is not valid")
    else:
        data_copy[column_name] = pd.to_datetime(data_copy[column_name])
    
    return data_copy


def get_subset_year_based(data, year:int):
    data_copy = data.copy()
    data_copy = data_copy.loc[data_copy["MatchDate"].dt.year >= year]
    if data_copy.shape[0] == 0:
        raise ValueError("Given year is not valid. Try with the smaller value")
    else:
        return data_copy