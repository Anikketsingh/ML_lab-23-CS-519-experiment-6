import numpy as np
import matplotlib.pyplot as plt

def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))

def train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    indices = np.random.permutation(len(X))
    test_samples = int(len(X) * test_size)
    
    X_train = X[indices[test_samples:]]
    X_test = X[indices[:test_samples]]
    y_train = y[indices[test_samples:]]
    y_test = y[indices[:test_samples]]
    
    return X_train, X_test, y_train, y_test