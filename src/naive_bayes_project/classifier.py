import numpy as np
from typing import Tuple

class MyNaiveBayes:
    def __init__(self):
        self.classes = None
        self.mean = None
        self.var = None
        self.priors = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MyNaiveBayes':
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]

        self.mean = np.zeros((n_classes, n_features))
        self.var = np.zeros((n_classes, n_features))
        self.priors = np.zeros(n_classes)

        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.mean[idx, :] = X_c.mean(axis=0)
            self.var[idx, :] = X_c.var(axis=0)
            self.priors[idx] = len(X_c) / len(X)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        predictions = np.array([self._predict_sample(x) for x in X])
        return predictions

    def _predict_sample(self, x: np.ndarray) -> int:
        posteriors = []

        for idx, c in enumerate(self.classes):
            prior = np.log(self.priors[idx])
            numerator = np.exp(-(x - self.mean[idx]) ** 2 / (2 * self.var[idx] + 1e-10))
            denominator = np.sqrt(2 * np.pi * self.var[idx] + 1e-10)
            likelihood = np.sum(np.log(numerator / denominator + 1e-10))
            posterior = prior + likelihood
            posteriors.append(posterior)

        return self.classes[np.argmax(posteriors)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        predictions = self.predict(X)
        return np.mean(predictions == y)
