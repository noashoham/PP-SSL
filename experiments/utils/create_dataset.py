import numpy as np
from sklearn.model_selection import train_test_split


def split_pretrain_train(X, y, pretrain_size, random_state=42):
    X_train, X_pretrain, y_train, y_pretrain = train_test_split(X, y, test_size=pretrain_size,
                                                                random_state=random_state, shuffle=True)
    return X_pretrain, X_train, y_pretrain, y_train


def split_data(X_group1, y_group1, X_group2, y_group2, Na, Nb, median_value, test_size=0.2, labeled_size=0.1, seed=42,
               verbose=True):
    # Split each group into pretrain and train sets
    X_pretrain1, X_train1, y_pretrain1, y_train1 = split_pretrain_train(X_group1, y_group1, Na)
    X_pretrain2, X_train2, y_pretrain2, y_train2 = split_pretrain_train(X_group2, y_group2, Na)
    X_pretrain2 = X_pretrain2[:Nb]
    y_pretrain2 = y_pretrain2[:Nb]

    X_pretrain = np.concatenate((X_pretrain1, X_pretrain2))
    X_train = np.concatenate((X_train1, X_train2))
    y_pretrain = np.concatenate((y_pretrain1, y_pretrain2))
    y_train = np.concatenate((y_train1, y_train2))

    X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=test_size, random_state=seed,
                                                        shuffle=True)
    X_labeled_unl, X_labeled, y_labeled_unl, y_lableld = train_test_split(X_train, y_train, test_size=labeled_size,
                                                                          random_state=seed, shuffle=True)
    X_test1, y_test1 = X_test[y_test <= median_value], y_test[y_test <= median_value]
    X_test2, y_test2 = X_test[y_test > median_value], y_test[y_test > median_value]
    if verbose:
        print(
            f"pretrain size {len(X_pretrain)} test size {len(X_test)} labeled size {len(X_labeled)} lableld unl size {len(X_labeled_unl)}")
        print(f"test group 1 {len(X_test1)} test group 2 {len(X_test2)}")
    return X_pretrain, X_labeled_unl, X_labeled, X_test, X_test1, X_test2, y_pretrain, y_labeled_unl, y_lableld, y_test, y_test1, y_test2
