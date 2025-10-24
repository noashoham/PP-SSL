import torch
from sklearn.metrics import mean_squared_error, r2_score


# Train separate Linear Regression models for pretrain and train sets
def train_and_evaluate_model(model, X_train1, y_train1, X_test, y_test, X_train2=None, y_train2=None, y_pseudo1=None):
    if y_pseudo1 is not None:
        model.fit(X_train1, y_train1, X_train2, y_train2, y_pseudo1)
    elif X_train2 is not None:
        model.fit(X_train1, y_train1, X_train2, y_train2)
    else:
        model.fit(X_train1, y_train1)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mse, r2

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    if isinstance(y_pred,torch.Tensor):
        y_pred = y_pred.detach().numpy()
    y_pred = y_pred.reshape(-1, 1)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mse, r2
