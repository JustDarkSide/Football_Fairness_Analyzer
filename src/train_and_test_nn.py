import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import pathlib
from nn_model import Model_V1, train_model, eval_model
from data_cleaning import get_subset_year_based, change_column_datatype, drop_empty_rows, DropEmptyColumns
from utils import build_nn_pipeline, set_device_agnostic_code, read_extracted_columns, map_targets

MODEl_SAVE_PATH = "."
MODEL_NAME = "model_v1"
PATH_TO_DATASET = pathlib.Path("../Matches.csv")
#Reading the Dataset
df = pd.read_csv(PATH_TO_DATASET)

#Cleaning and preprocessing
df = change_column_datatype(data=df, column_name="MatchDate", new_dtype="datetime")
df = get_subset_year_based(data=df, year=2023)
df = drop_empty_rows(data=df, fraction_of_empty_data=0.3)
columns_dict = read_extracted_columns("../notebooks/saved_cols_names", ["interesting_columns.txt", "continues_columns.txt", "skewed_columns.txt"])
interesting_cols = columns_dict["interesting_columns"]
continues_cols = columns_dict["continues_columns"]
skewed_cols = columns_dict["skewed_columns"]
df_cols = list(df.columns)
df_cols.remove("FTResult")
data, targets = df.loc[:, df_cols], df["FTResult"]
dropper = DropEmptyColumns()
unique_targets_num = len(list(targets.unique()))
#Removing columns that are "empty enough"
data = dropper.fit_transform(data)
interesting_cols = [col for col in interesting_cols if col in data.columns or col in ["HTResult_H", "HTResult_A", "HomeTeamDominance"]]
skewed_cols = [col for col in skewed_cols if col in data.columns or col in ["HTResult_H", "HTResult_A", "HomeTeamDominance"]]
continues_cols = [col for col in continues_cols if col in data.columns or col in ["HTResult_H", "HTResult_A", "HomeTeamDominance"]]

#Splitting the data
X_train, X_test, y_train, y_test = train_test_split(data, targets, test_size=0.2, stratify=targets, random_state=42)

#Defining Pipeline variable
nn_pipe = build_nn_pipeline(interesting_columns=interesting_cols, continues_columns=continues_cols, skewed_columns=skewed_cols)

X_train_transformed = nn_pipe.fit_transform(X_train)
X_test_transformed = nn_pipe.transform(X_test)
y_train = map_targets(y_train)
y_test = map_targets(y_test)

#Converting datasets to NumPy
X_train_transformed = X_train_transformed.to_numpy()
X_test_transformed = X_test_transformed.to_numpy()


# Converting NumPy datasets to Tensors
X_train_tensor = torch.tensor(data=X_train_transformed, dtype=torch.float32)
X_test_tensor = torch.tensor(data=X_test_transformed, dtype=torch.float32)

#Converting NumPy targets to Tensors
y_train_tensor = torch.tensor(data=y_train.values, dtype=torch.long)
y_test_tensor = torch.tensor(data=y_test.values, dtype=torch.long)

#Creating TensorDatasets
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

#Creating Dataloaders
train_dataloader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)
test_dataloader = DataLoader(dataset=test_dataset, batch_size=32, shuffle=True)



 #Setting up the device agnostic code
device = set_device_agnostic_code()

#Setting up the seed for reproducibility 
if device == "cuda":
    torch.cuda.manual_seed(42)
elif device == "mps":
    torch.mps.manual_seed(42)
else:
    torch.manual_seed(42)

nn_architecture = [128,64,32]
in_features = X_train_tensor.shape[1]
out_features = unique_targets_num

# Defining a model
model = Model_V1(in_features=in_features, out_features=out_features, neurons_list=nn_architecture).to(device)


#Defining a loss function
loss_fn = nn.BCEWithLogitsLoss() if out_features == 2 else nn.CrossEntropyLoss()

#Defining an optimizer
optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)


#Training an evaluating
epochs = 80

for epoch in range(epochs):
    training_loss, train_acc = train_model(model=model, train_dataloader=train_dataloader, loss_fn=loss_fn, optimizer=optimizer, device=device)
    test_loss, test_acc = eval_model(model=model, test_dataloader=test_dataloader, loss_fn=loss_fn, device=device)

    if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
        print(f"Epoch: {epoch}")
        print(f"Training Loss: {training_loss} | Train Accuracy: {train_acc}")
        print(f"Test Loss: {test_loss} | Test Accuracy {test_acc}")


#Saving model's parameters to the file
torch.save(obj=model.state_dict(), f=pathlib.Path(f"{MODEl_SAVE_PATH}/{MODEL_NAME}.pt"))



