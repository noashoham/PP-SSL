import numpy as np
import torch
import torch.nn as nn
from tqdm import trange,tqdm


class CustomLinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000, tolerance=1e-4, patience=10):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.tolerance = tolerance
        self.patience = patience
        self.weights = None
        # self.bias = None
        self.losses = []

    def fit(self, X1, y1):
        """
        Fit the linear regression model using gradient descent.
        Loss is computed as L(X1, y1).
        """
        assert len(X1) > 0, "Empty dataset detected!"
        assert len(y1) > 0, "Empty labels detected!"
        X1 = np.nan_to_num(X1, nan=0.0)
        y1 = np.nan_to_num(y1, nan=0.0)
        n_features = X1.shape[1]
        self.weights = np.zeros(n_features)
        # self.bias = 0
        best_loss = float('inf')
        epochs_no_improve = 0

        # Training loop
        progress_bar = tqdm(range(self.epochs), desc="Training Progress", dynamic_ncols=True)
        for epoch in progress_bar:
            # Predictions for both datasets
            y1_pred = np.dot(X1, self.weights) #+ self.bias
            # Compute gradients for dataset 1
            error1 = y1_pred - y1
            grad_w = (2 / len(y1)) * np.dot(X1.T, error1)
            # grad_b = (2 / len(y1)) * np.sum(error1)

            # Update weights and bias
            self.weights -= self.learning_rate * grad_w
            # self.bias -= self.learning_rate * grad_b

            # Compute loss for monitoring
            total_loss = np.mean(error1 ** 2)

            if epoch % 100 == 0:
                progress_bar.set_postfix({
                    "Total Loss": f"{total_loss:.4f}"
                })
            # Early stopping check
            # if total_loss < best_loss - self.tolerance:
            #     best_loss = total_loss
            #     epochs_no_improve = 0
            # else:
            #     epochs_no_improve += 1

            # if epochs_no_improve >= self.patience:
            #     # print(f"Early stopping at epoch {epoch}")
            #     break

    def predict(self, X):
        return np.dot(X, self.weights) #+ self.bias


class LUnlLinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000, tolerance=1e-4, patience=10):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.tolerance = tolerance
        self.patience = patience
        self.weights = None
        self.bias = None

    def fit(self, X1, y1, X2, y2):
        """
        Fit the linear regression model using gradient descent.
        Loss is computed as L(X1, y1) + L(X2, y2).
        """
        assert len(X1) > 0 and (X2 is None or len(X2) > 0), "Empty dataset detected!"
        assert len(y1) > 0 and (y2 is None or len(y2) > 0), "Empty labels detected!"
        X1 = np.nan_to_num(X1, nan=0.0)
        y1 = np.nan_to_num(y1, nan=0.0)
        n_features = X1.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0
        best_loss = float('inf')
        epochs_no_improve = 0

        # Training loop
        progress_bar = tqdm(range(self.epochs), desc="Training Progress", dynamic_ncols=True)
        for epoch in progress_bar:
            # Predictions for both datasets
            y1_pred = np.dot(X1, self.weights) + self.bias
            # Compute gradients for dataset 1
            error1 = y1_pred - y1
            grad_w1 = (2 / len(y1)) * np.dot(X1.T, error1)
            grad_b1 = (2 / len(y1)) * np.sum(error1)
            if X2 is not None:
                X2 = np.nan_to_num(X2, nan=0.0)
                y2 = np.nan_to_num(y2, nan=0.0)
                y2 = y2.reshape(-1, 1)  # Now shape is (N,1)
                y2_pred = np.dot(X2, self.weights) + self.bias
                y2_pred = y2_pred.reshape(-1, 1)  # Now shape is (N,1)
                # Compute gradients for dataset 2
                error2 = y2_pred - y2
                grad_w2 = (2 / len(y2)) * np.dot(X2.T, error2)
                grad_w2 = grad_w2.flatten()  # Now shape is (d,)
                # grad_w2 = (2 / len(y2)) * np.dot(X2.T, error2.reshape(-1, 1)).flatten()
                grad_b2 = (2 / len(y2)) * np.sum(error2)
            else:
                grad_w2 = 0
                grad_b2 = 0
                error2 = 0

            # Combine gradients (sum of both datasets)
            grad_w = grad_w1 + grad_w2
            grad_b = grad_b1 + grad_b2
            # Update weights and bias
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b

            # Compute loss for monitoring
            loss1 = np.mean(error1 ** 2)
            loss2 = np.mean(error2 ** 2)
            total_loss = loss1 + loss2

            if epoch % 100 == 0:
                progress_bar.set_postfix({
                    "Loss1": f"{loss1:.4f}",
                    "Loss2": f"{loss2:.4f}",
                    "Total Loss": f"{total_loss:.4f}"
                })
            # Early stopping check
            if total_loss < best_loss - self.tolerance:
                best_loss = total_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.patience:
                # print(f"Early stopping at epoch {epoch}")
                break

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


class PPILinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000, tolerance=1e-4, patience=10,pp_weight=1):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.tolerance = tolerance
        self.patience = patience
        self.pp_weight = pp_weight
        self.weights = None
        self.bias = None

    def fit(self, X1, y1, X2, y2, y12):
        """
        Fit the linear regression model using gradient descent.
        Loss is computed as L(X1, y1) + L(X2, y2) - L(X1,y12).
        """
        assert len(X1) > 0 and (X2 is None or len(X2) > 0), "Empty dataset detected!"
        assert len(y1) > 0 and (y2 is None or len(y2) > 0) and (y12 is None or len(y12) > 0), "Empty labels detected!"
        X1 = np.nan_to_num(X1, nan=0.0)
        y1 = np.nan_to_num(y1, nan=0.0)
        n_features = X1.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0
        best_loss = float('inf')
        epochs_no_improve = 0

        # Training loop
        progress_bar = tqdm(range(self.epochs), desc="Training Progress", dynamic_ncols=True)
        for epoch in progress_bar:
            # Predictions for both datasets
            y1_pred = np.dot(X1, self.weights) + self.bias
            # Compute gradients for dataset 1
            error1 = y1_pred - y1
            grad_w1 = (2 / len(y1)) * np.dot(X1.T, error1)
            grad_b1 = (2 / len(y1)) * np.sum(error1)
            if type(y12) == torch.Tensor:
                y12 = y12.numpy()
            y12 = y12.reshape(-1, 1)  # Now shape is (N,1)
            y1_pred = y1_pred.reshape(-1, 1)  # Now shape is (N,1)
            error_ppi = y1_pred - y12
            grad_w_ppi = (2 / len(y12)) * np.dot(X1.T, error_ppi)
            grad_w_ppi = grad_w_ppi.flatten()  # Now shape is (d,)
            grad_b_ppi = (2 / len(y12)) * np.sum(error_ppi)
            if X2 is not None:
                X2 = np.nan_to_num(X2, nan=0.0)
                y2 = np.nan_to_num(y2, nan=0.0)
                y2 = y2.reshape(-1, 1)  # Now shape is (N,1)
                y2_pred = np.dot(X2, self.weights) + self.bias
                y2_pred = y2_pred.reshape(-1, 1)  # Now shape is (N,1)
                # Compute gradients for dataset 2
                error2 = y2_pred - y2
                grad_w2 = (2 / len(y2)) * np.dot(X2.T, error2)
                grad_b2 = (2 / len(y2)) * np.sum(error2)
                grad_w2 = grad_w2.flatten()  # Now shape is (d,)
            else:
                grad_w2 = 0
                grad_b2 = 0
                error2 = 0

            # Combine gradients (sum of both datasets)
            grad_w = grad_w1 + self.pp_weight*(grad_w2 - grad_w_ppi)
            grad_b = grad_b1 + self.pp_weight*(grad_b2 - grad_b_ppi)

            # Update weights and bias
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b

            # Compute loss for monitoring
            loss1 = np.mean(error1 ** 2)
            loss2 = np.mean(error2 ** 2)
            loss_ppi = np.mean(error_ppi ** 2)
            total_loss = loss1 + self.pp_weight*(loss2 - loss_ppi)

            if epoch % 100 == 0:
                progress_bar.set_postfix({
                    "Loss1": f"{loss1:.4f}",
                    "Loss2": f"{loss2:.4f}",
                    "LossPPI": f"{loss_ppi:.4f}",
                    "Total Loss": f"{total_loss:.4f}"
                })
            # Early stopping check
            if total_loss < best_loss - self.tolerance:
                best_loss = total_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.patience:
                # print(f"Early stopping at epoch {epoch}")
                break

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


class PPIAdaptiveLinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000, tolerance=1e-8, patience=10,pp_weight=1.0):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.tolerance = tolerance
        self.patience = patience
        self.weights = None
        self.bias = None
        self.lambda_lr = 0.01
        self.pp_weight = pp_weight
        self.A = 1e-7
        self.lambda_val = []

    def fit(self, X1, y1, X2, y2, y12):
        """
        Fit the linear regression model using gradient descent.
        Loss is computed as L(X1, y1) + L(X2, y2) - L(X1,y12).
        """
        assert len(X1) > 0 and (X2 is None or len(X2) > 0), "Empty dataset detected!"
        assert len(y1) > 0 and (y2 is None or len(y2) > 0) and (y12 is None or len(y12) > 0), "Empty labels detected!"
        X1 = np.nan_to_num(X1, nan=0.0)
        y1 = np.nan_to_num(y1, nan=0.0)
        n_features = X1.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0
        best_loss = float('inf')
        epochs_no_improve = 0

        # Training loop
        progress_bar = tqdm(range(self.epochs), desc="Training Progress", dynamic_ncols=True)
        for epoch in progress_bar:
            self.lambda_val.append(self.pp_weight)
            # Predictions for both datasets
            y1_pred = np.dot(X1, self.weights) + self.bias
            # Compute gradients for dataset 1
            error1 = y1_pred - y1
            grad_w1 = (2 / len(y1)) * np.dot(X1.T, error1)
            grad_b1 = (2 / len(y1)) * np.sum(error1)
            if type(y12) == torch.Tensor:
                y12 = y12.numpy()
            y12 = y12.reshape(-1, 1)  # Now shape is (N,1)
            y1_pred = y1_pred.reshape(-1, 1)  # Now shape is (N,1
            error_ppi = y1_pred - y12
            grad_w_ppi = (2 / len(y12)) * np.dot(X1.T, error_ppi)
            grad_w_ppi = grad_w_ppi.flatten()  # Now shape is (d,)
            grad_b_ppi = (2 / len(y12)) * np.sum(error_ppi)
            if X2 is not None:
                X2 = np.nan_to_num(X2, nan=0.0)
                y2 = np.nan_to_num(y2, nan=0.0)
                y2 = y2.reshape(-1, 1)  # Now shape is (N,1)
                y2_pred = np.dot(X2, self.weights) + self.bias
                y2_pred = y2_pred.reshape(-1, 1)  # Now shape is (N,1)
                # Compute gradients for dataset 2
                error2 = y2_pred - y2
                grad_w2 = (2 / len(y2)) * np.dot(X2.T, error2)
                grad_w2 = grad_w2.flatten()  # Now shape is (d,)
                grad_b2 = (2 / len(y2)) * np.sum(error2)
            else:
                grad_w2 = 0
                grad_b2 = 0
                error2 = 0

            # Combine gradients
            grad_w_corr = grad_w2 - grad_w_ppi
            grad_w = grad_w1 + self.pp_weight * grad_w_corr
            grad_b_corr = grad_b2 - grad_b_ppi
            grad_b = grad_b1 + self.pp_weight * grad_b_corr

            # Update weights and bias
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b
            # Notrice calculate inner product only  on weigts grads
            z = np.inner(grad_w, grad_w_corr)
            self.A += (z ** 2)
            self.pp_weight = np.clip(self.pp_weight - self.lambda_lr * z / self.A, 0, 1)

            # Compute loss for monitoring
            loss1 = np.mean(error1 ** 2)
            loss2 = np.mean(error2 ** 2)
            loss_ppi = np.mean(error_ppi ** 2)
            total_loss = loss1 + self.pp_weight * (loss2 - loss_ppi)

            if epoch % 100 == 0:
                progress_bar.set_postfix({
                    "Loss1": f"{loss1:.4f}",
                    "Loss2": f"{loss2:.4f}",
                    "LossPPI": f"{loss_ppi:.4f}",
                    "Lambda": f"{self.pp_weight:.4f}",
                    "Total Loss": f"{total_loss:.4f}"
                })
            # Early stopping check
            if total_loss < best_loss - self.tolerance:
                best_loss = total_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.patience:
                # print(f"Early stopping at epoch {epoch}")
                break

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


class TLinearRegression(nn.Module):
    def __init__(self, input_dim):
        super(TLinearRegression, self).__init__()
        self.linear = nn.Linear(input_dim, 1)  # Simple linear model y = Wx + b

    def forward(self, x):
        return self.linear(x)
