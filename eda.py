import matplotlib.pyplot as plt
import numpy as np

def plot_feature_pairs(X, y, feature_names):
    plt.figure(figsize=(12, 8))
    for i in range(4):
        for j in range(i+1, 4):
            plt.scatter(X[:, i], X[:, j], c=y)
            plt.xlabel(feature_names[i])
            plt.ylabel(feature_names[j])
            plt.show()

def plot_accuracy_vs_k(k_values, accuracies):
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, accuracies, marker='o')
    plt.xlabel('k value')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs k-value')
    plt.grid(True)
    plt.show()