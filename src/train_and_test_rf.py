import pandas as pd
import numpy as np
import pathlib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import accuracy_score
from data_cleaning import get_subset_year_based, change_column_datatype, drop_empty_rows, DropEmptyColumns
from utils import FeatureEngineering, build_rf_pipeline, map_targets

PATH_TO_DATASET = pathlib.Path("../Matches.csv")

#Reading the Dataset
df = pd.read_csv(PATH_TO_DATASET)

#Cleaning and preprocessing
df = change_column_datatype(data=df, column_name="MatchDate", new_dtype="datetime")
df = get_subset_year_based(data=df, year=2023)
df = drop_empty_rows(data=df, fraction_of_empty_data=0.3)

df_cols = list(df.columns)
df_cols.remove("FTResult")
df_cols.remove("FTHome")
df_cols.remove("FTAway")

data, targets = df.loc[:, df_cols], df["FTResult"]

#Removing columns that are "empty enough"
dropper = DropEmptyColumns()
data = dropper.fit_transform(data)

#Splitting the data
X_train, X_test, y_train, y_test = train_test_split(data, targets, test_size=0.2, stratify=targets, random_state=42)

y_train = map_targets(y_train)
y_test = map_targets(y_test)

#Defining Pipeline variable
rf_pipe = build_rf_pipeline()

X_train_transformed = rf_pipe.fit_transform(X_train)
X_test_transformed = rf_pipe.transform(X_test)

#Converting datasets from DataFrame to NumPy
X_train_transformed = X_train_transformed.to_numpy()
X_test_transformed = X_test_transformed.to_numpy()

#Setting up the seed for reproducibility
np.random.seed(42)
model = RandomForestClassifier(max_depth=5, random_state=42)
params = {
    "max_depth": np.arange(1,11),
    "min_samples_split": [10, 20, 50],
    "min_samples_leaf": [5, 10, 20]
}
#Defining grid search for finding best max_depth hyperparameter value 
grid = GridSearchCV(model, param_grid=params, cv=StratifiedKFold(n_splits=5), n_jobs=-1)

#Best model would be retrained automatically
print("Training models...")
print("Looking for optimal hyperparameter values")
print("This may take a while...")
grid.fit(X_train_transformed, y_train)

y_hat_train = grid.predict(X_train_transformed)
y_hat_test = grid.predict(X_test_transformed)
train_accuracy = accuracy_score(y_train, y_hat_train) * 100
test_accuracy = accuracy_score(y_test, y_hat_test) * 100

print(f"Best performing model is {grid.best_estimator_}")
print(f"Train Accuracy: {train_accuracy:.2f}")
print(f"CV Accuracy: {(grid.best_score_ * 100):.2f}")
print(f"Test Accuracy: {test_accuracy:.2f}")



