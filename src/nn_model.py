import torch
from torch import nn
from torchmetrics import Accuracy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import make_column_selector, ColumnTransformer


class Model_V1(nn.Module):
    def __init__(self, in_features, out_features, neurons_list):
        super().__init__()
        self._in_features = in_features
        self._out_features = out_features
        self._neurons_list = neurons_list

        self.net = nn.Sequential(
            nn.Linear(in_features=self._in_features, out_features=self._neurons_list[0]),
            nn.ReLU()
        )
        if len(self._neurons_list) > 1:
            for i in range(1, len(self._neurons_list)):
                self._add_layer(i)
        self.net.append(nn.Dropout(p=0.3))
        self.net.append(nn.Linear(in_features=self._neurons_list[-1], out_features=self._out_features))

    def _add_layer(self, index):
        self.net.append(nn.Linear(in_features=self._neurons_list[index - 1], out_features=self._neurons_list[index]))
        self.net.append(nn.ReLU())

    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)



def train_model(model, train_dataloader, loss_fn, optimizer, device):
    total_loss = 0
    total_samples = 0
    acc = Accuracy(task="multiclass", num_classes=model._out_features).to(device)
    model.train()
    for batch in train_dataloader:
        X, y = batch[0], batch[1]
        X, y= X.to(device), y.to(device)

        y_hat_logits = model(X)
        y_hat_preds = torch.argmax(torch.softmax(y_hat_logits, dim=1), dim=1)
        loss = loss_fn(y_hat_logits, y)
     
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_samples += X.shape[0]
        total_loss += loss.item() * X.shape[0]
        acc.update(y_hat_preds, y)

    total_loss = total_loss / total_samples
    accuracy = acc.compute() * 100
    acc.reset()
    return total_loss, accuracy


def eval_model(model, test_dataloader, loss_fn, device):
    model.eval()
    total_loss = 0
    total_samples = 0
    # `out_feautures is a variable from beyond this function scope`
    acc = Accuracy(task="multiclass", num_classes=model._out_features).to(device)
    for batch in test_dataloader:
        X, y = batch[0], batch[1]
        X, y = X.to(device), y.to(device)
        with torch.inference_mode():
            y_hat_logits = model(X)
            y_hat_preds = torch.argmax(torch.softmax(y_hat_logits, dim=1), dim=1)
            loss = loss_fn(y_hat_logits, y)
            total_loss += loss.item() * X.shape[0]
            total_samples += X.shape[0]
            acc.update(y_hat_preds, y)

     
    total_loss = total_loss / total_samples
    accuracy = acc.compute() * 100
    acc.reset()
    return total_loss, accuracy