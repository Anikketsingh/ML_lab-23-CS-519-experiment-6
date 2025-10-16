from data import load_iris_data, load_wine_data
from utils import train_test_split
from knn_classifier import KNNClassifier
from eda import plot_feature_pairs, plot_accuracy_vs_k
import numpy as np

# Load Iris dataset
X, y, feature_names = load_iris_data()

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Test different k values
k_values = [1, 3, 5, 7, 9, 11]
accuracies = []

for k in k_values:
    knn = KNNClassifier(k=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    accuracies.append(accuracy)
    print(f'k={k}, Accuracy: {accuracy:.3f}')

# Plot accuracy vs k-value
plot_accuracy_vs_k(k_values, accuracies)

# Visualize feature pairs
plot_feature_pairs(X, y, feature_names)

# Test on Wine dataset
X_wine, y_wine = load_wine_data()
X_train_wine, X_test_wine, y_train_wine, y_test_wine = train_test_split(X_wine, y_wine)

# Use best k value
best_k = k_values[np.argmax(accuracies)]
knn = KNNClassifier(k=best_k)
knn.fit(X_train_wine, y_train_wine)
y_pred_wine = knn.predict(X_test_wine)
wine_accuracy = np.mean(y_pred_wine == y_test_wine)
print(f'\nWine Dataset Accuracy with k={best_k}: {wine_accuracy:.3f}')