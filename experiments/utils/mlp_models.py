from itertools import cycle

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score,accuracy_score
from torch.utils.data import DataLoader, TensorDataset

import torch
from torch.utils.data import Dataset, DataLoader

class PseudoDatset(Dataset):
    def __init__(self, x, y, y_tilde):
        """
        x: Tensor of input features
        y: Tensor of ground truth labels
        y_tilde: Tensor of pseudo labels
        """
        self.x = x
        self.y = y
        self.y_tilde = y_tilde

    def __len__(self):
        return len(self.x)  # Assumes all tensors have the same length

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.y_tilde[idx]


class MLP(nn.Module):
    def __init__(self, input_dim,num_classes=1):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.model(x)
        x = torch.sigmoid(x) * 5
        return x
class LinearModel(nn.Module):
    def __init__(self, input_dim,num_classes=1):
        super(LinearModel, self).__init__()
        self.model1 = nn.Sequential(
            nn.Linear(input_dim, num_classes),
        )
    def forward(self, x):
        x = self.model1(x)
        return x

    def get_representation(self, x):
        return self.model1(x)

class MLP2(nn.Module):
    def __init__(self, input_dim,num_classes=1):
        super(MLP2, self).__init__()
        self.model1 = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 64),
            nn.ReLU(),
        )
        self.model2 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.model1(x)
        x = self.model2(x)
        x = torch.softmax(x, dim=1) 
        # x = torch.sigmoid(x) * 5
        return x

    def get_representation(self, x):
        return self.model1(x)
class MLPC(nn.Module):
    def __init__(self, input_dim,num_classes=1):
        super(MLPC, self).__init__()
        self.model1 = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, num_classes),
            # nn.ReLU(),
        )
        # self.model2 = nn.Sequential(
        #     nn.Linear(64, 32),
        #     nn.ReLU(),
        #     nn.Linear(32, num_classes),
        # )

    def forward(self, x):
        x = self.model1(x)
        # x = self.model2(x)
        x = torch.softmax(x, dim=1) 
        # x = torch.sigmoid(x) * 5
        return x

    def get_representation(self, x):
        return self.model1(x)


class Trainer():
    def __init__(self, model_name, optimizer, criterion, input_dim, lr=0.01, batch_size=32,num_classes=1):
        self.model = globals()[model_name](input_dim,num_classes=num_classes)
        if optimizer == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)
        elif optimizer == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        else:
            raise ValueError("Invalid optimizer")
        self.criterion = criterion
        self.test_criterion = criterion
        self.batch_size = batch_size

    def create_dataset(self, X, y):
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
        if isinstance(y, np.ndarray):
            y = torch.tensor(y, dtype=torch.float32)
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        return dataloader

    def train(self, X, y, epochs=1000, X_test=None, y_test=None,X_val=None,y_val=None):
        best_val_loss = float('inf')
        patience = 10  # how many epochs to wait before stopping
        counter = 0
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
        if isinstance(y, np.ndarray):
            y = torch.tensor(y, dtype=torch.float32)
        # Create DataLoader for training data
        dataloader = self.create_dataset(X, y)
        for epoch in range(epochs):
            loss = self.train_epoch(dataloader)
            if epoch % 100 == 0 and X_test is not None and y_test is not None:
                test_loss = self.test(X_test, y_test)
                if X_val is not None and y_val is not None:
                    val_loss = self.test(X_val, y_val)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        counter = 0
                    else:
                        counter += 1
                        if counter >= patience:
                            print("Early stopping triggered.")
                            break
                print(f"Epoch {epoch}, Loss: {loss:.4f}, Test Loss: {test_loss.item():.4f}")
        return self.eval(X_test, y_test) if X_test is not None and y_test is not None else None

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        for X_batch, y_batch in dataloader:
            self.optimizer.zero_grad()
            outputs = self.model(X_batch).squeeze()
            loss = self.criterion(outputs, y_batch)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)

    def test(self, X, y):
        outputs = self.model(X).squeeze()
        loss = self.test_criterion(outputs, y)
        return loss

    def eval(self, X, y):
        with torch.no_grad():
            outputs = self.model(X)
        if isinstance(self.criterion,nn.MSELoss):
            mse = mean_squared_error(outputs, y)
            r2 = r2_score(outputs, y)
        elif isinstance(self.criterion,nn.BCEWithLogitsLoss):
            mse = mean_squared_error(outputs, y)
            r2 = r2_score(outputs, y)
        elif isinstance(self.criterion,nn.CrossEntropyLoss):
            accuracy = accuracy_score(torch.argmax(outputs, dim=1), y)
            mse = None
        # mean_test = torch.mean(outputs)
        # var_test = torch.var(outputs)
        # print(f"Mean: {mean_test}, Variance: {var_test}")
        # model_weight_norm = torch.norm(torch.cat([p.view(-1) for p in self.model.parameters() if p.requires_grad]))
        # print(f"Model weight norm: {model_weight_norm}")
        return (mse, r2) if mse is not None else accuracy

    def predict(self, X):
        return self.model(X)


class L_UNL_Trainer(Trainer):
    def __init__(self, model_name, optimizer, criterion, input_dim, lr,batch_size=32,num_classes=1):
        super().__init__(model_name, optimizer, criterion, input_dim, lr,batch_size,num_classes=num_classes)

    def create_dataset(self, X, y):
        dataloaders = []
        for x_d, y_d in zip(X, y):
            if isinstance(x_d, np.ndarray):
                x_d = torch.tensor(x_d, dtype=torch.float32)
            if isinstance(y_d, np.ndarray):
                y_d = torch.tensor(y_d, dtype=torch.float32)
            dataset = TensorDataset(x_d, y_d)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
            dataloaders.append(dataloader)
        return dataloaders

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        if len(dataloader[0]) > len(dataloader[1]):
            loader_size = len(dataloader[0])
            unl_loader = cycle(dataloader[1])
            l_loader = dataloader[0]
        else:
            loader_size = len(dataloader[1])
            unl_loader = dataloader[1]
            l_loader = cycle(dataloader[0])
        for (X_l, y_l), (X_unl, y_pseudo_unl) in zip(l_loader, unl_loader):
            self.optimizer.zero_grad()
            outputs_l = self.model(X_l).squeeze()
            outputs_unl = self.model(X_unl).squeeze()
            loss_l = self.criterion(outputs_l, y_l)
            loss_unl = self.criterion(outputs_unl, y_pseudo_unl)
            loss = loss_l + loss_unl
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss/loader_size


class PPI_Trainer(Trainer):
    def __init__(self, model_name, optimizer, criterion, input_dim, lr,batch_size=32,lambda_=1.0,num_classes=1):
        super().__init__(model_name, optimizer, criterion, input_dim, lr,batch_size,num_classes=num_classes)
        self.lambda_ = lambda_

    def create_dataset(self, X, y):
        dataloaders = []
        dataset_l = PseudoDatset(X[0], y[0], y[2])
        dataloaders.append(DataLoader(dataset_l, batch_size=self.batch_size, shuffle=True))
        dataset_unl = TensorDataset(X[1], y[1])
        dataloaders.append(DataLoader(dataset_unl, batch_size=self.batch_size, shuffle=True))
        return dataloaders

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        if len(dataloader[0]) > len(dataloader[1]):
            loader_size = len(dataloader[0])
            unl_loader = cycle(dataloader[1])
            l_loader = dataloader[0]
        else:
            loader_size = len(dataloader[1])
            unl_loader = dataloader[1]
            l_loader = cycle(dataloader[0])
        for (X_l, y_l,y_pseudo_l), (X_unl, y_pseudo_unl) in zip(l_loader, unl_loader):
            self.optimizer.zero_grad()
            outputs_l = self.model(X_l).squeeze()
            outputs_unl = self.model(X_unl).squeeze()
            loss_l = self.criterion(outputs_l, y_l)
            loss_unl = self.criterion(outputs_unl, y_pseudo_unl)
            loss_l_pseudo = self.criterion(outputs_l, y_pseudo_l)
            loss = loss_l + (loss_unl - loss_l_pseudo) * self.lambda_
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss/loader_size


class PPIAdaptiveTrainer(PPI_Trainer):
    def __init__(self, model_name, optimizer, criterion, input_dim, lr,batch_size=32, lambda_lr=0.0001, lambda_init=1.0,num_classes=1):
        super().__init__(model_name, optimizer, criterion, input_dim, lr,batch_size,num_classes=num_classes)
        self.lambda_lr = lambda_lr
        self.pp_weight = nn.Parameter(torch.tensor(lambda_init))
        self.pp_weight_optimizer = torch.optim.SGD([self.pp_weight], lr=self.lambda_lr)#torch.optim.Adam([self.pp_weight], lr=self.lambda_lr)
        self.A = 1e-9
        self.pp_weight_list = []

    def compute_grad(self, x, y):
        self.model.zero_grad()
        output = self.model(x).squeeze()
        loss = self.criterion(output, y)
        loss.backward()
        return torch.cat([p.grad.view(-1) for p in self.model.parameters() if p.requires_grad]), loss.item()

    def set_grad(self, grad):
        offset = 0
        for param in self.model.parameters():
            if param.requires_grad:
                layer_dim = param.numel()
                param.grad = grad[offset:offset + layer_dim].detach().clone().view(param.size())
                offset += layer_dim

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        if len(dataloader[0]) > len(dataloader[1]):
            loader_size = len(dataloader[0])
            unl_loader = cycle(dataloader[1])
            l_loader = dataloader[0]
        else:
            loader_size = len(dataloader[1])
            unl_loader = dataloader[1]
            l_loader = cycle(dataloader[0])
        for (X_l, y_l, y_pseudo_l), (X_unl, y_pseudo_unl) in zip(l_loader, unl_loader):
            self.optimizer.zero_grad()

            g_labeled, loss_labeled = self.compute_grad(X_l, y_l)
            g_unlabeled, loss_unlabeled = self.compute_grad(X_unl, y_pseudo_unl)
            g_pseudo_labeled, loss_pseudo_labeled = self.compute_grad(X_l, y_pseudo_l)
            epoch_loss = loss_labeled + self.pp_weight.detach().clone() * (loss_unlabeled - loss_pseudo_labeled)

            g_correction = g_unlabeled - g_pseudo_labeled
            # Construct prediction-powered gradient estimate
            g_pp = g_labeled + self.pp_weight * g_correction

            # Set gradient of model
            self.set_grad(g_pp)
            # Update model using pp gradient
            self.optimizer.step()
            total_loss += epoch_loss

            pp_weight_loss = torch.sum(g_pp ** 2)
            pp_weight_loss.backward()
            self.pp_weight_optimizer.step()
            self.pp_weight_optimizer.zero_grad()
            self.pp_weight_list.append(self.pp_weight.item())
            with torch.no_grad():
                self.pp_weight.clamp_(0, 1)  # Clamp the parameter in-place to [0, 1]
        return total_loss/loader_size

class PPIAdaptiveLossTrainer(PPI_Trainer):
    def __init__(self, model_name, optimizer, criterion, input_dim, lr,batch_size=32, lambda_lr=0.0001, lambda_init=1.0,num_classes=1):
        super().__init__(model_name, optimizer, criterion, input_dim, lr,batch_size,num_classes=num_classes)
        self.lambda_lr = lambda_lr
        self.pp_weight = nn.Parameter(torch.tensor(lambda_init))
        self.A = 1e-9
        self.pp_weight_list = []

    def compute_grad(self, x, y):
        self.model.zero_grad()
        output = self.model(x).squeeze()
        loss = self.criterion(output, y)
        loss.backward()
        return torch.cat([p.grad.view(-1) for p in self.model.parameters() if p.requires_grad]), loss.item()

    def set_grad(self, grad):
        offset = 0
        for param in self.model.parameters():
            if param.requires_grad:
                layer_dim = param.numel()
                param.grad = grad[offset:offset + layer_dim].detach().clone().view(param.size())
                offset += layer_dim

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        if len(dataloader[0]) > len(dataloader[1]):
            loader_size = len(dataloader[0])
            unl_loader = cycle(dataloader[1])
            l_loader = dataloader[0]
        else:
            loader_size = len(dataloader[1])
            unl_loader = dataloader[1]
            l_loader = cycle(dataloader[0])
        for (X_l, y_l, y_pseudo_l), (X_unl, y_pseudo_unl) in zip(l_loader, unl_loader):
            self.optimizer.zero_grad()

            g_labeled, loss_labeled = self.compute_grad(X_l, y_l)
            g_unlabeled, loss_unlabeled = self.compute_grad(X_unl, y_pseudo_unl)
            g_pseudo_labeled, loss_pseudo_labeled = self.compute_grad(X_l, y_pseudo_l)
            loss_diff = loss_unlabeled - loss_pseudo_labeled
            epoch_loss = loss_labeled + self.pp_weight.detach().clone() * (loss_unlabeled - loss_pseudo_labeled)

            g_correction = g_unlabeled - g_pseudo_labeled
            # Construct prediction-powered gradient estimate
            g_pp = g_labeled + self.pp_weight * g_correction

            # Set gradient of model
            self.set_grad(g_pp)
            # Update model using pp gradient
            self.optimizer.step()
            total_loss += epoch_loss
            with torch.no_grad():
                self.pp_weight =  torch.tensor(-loss_labeled*loss_diff/(loss_diff**2+self.A) , dtype=torch.float32)
                self.pp_weight.clamp_(0, 1)  # Clamp the parameter in-place to [0, 1]
                self.pp_weight_list.append(self.pp_weight.item())
        return total_loss/loader_size
    