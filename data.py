import numpy as np
from sklearn.datasets import load_iris, load_wine

def load_iris_data():
    iris = load_iris()
    X = iris.data
    y = iris.target
    return X, y, iris.feature_names

def load_wine_data():
    wine = load_wine()
    X = wine.data
    y = wine.target
    return X, y