import numpy as np
from typing import Tuple

class MyNaiveBayes:
    def __init__(self):
        self.classes = None
        self.mean = None
        self.var = None
        self.priors = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MyNaiveBayes':
        """
        Fit the Gaussian Naive Bayes model according to the given training data.

        Parameters
        ----------
        X : np.ndarray
            Training data of shape (n_samples, n_features).
        y : np.ndarray
            Target values of shape (n_samples,).

        Returns
        -------
        self : MyNaiveBayes
            Returns the instance itself.
        """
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
        """
        Perform classification on an array of test vectors X using vectorized operations.

        Parameters
        ----------
        X : np.ndarray
        Test data of shape (n_samples, n_features).

        Returns
        -------
        predictions : np.ndarray
            Predicted class labels for each data sample.
        """
        # Number of samples and classes
        n_samples, n_features = X.shape
        n_classes = len(self.classes)

        # Compute log prior probabilities: shape (n_classes,)
        log_priors = np.log(self.priors + 1e-10)  # add epsilon for safety

        # Compute the log likelihood for each class and sample
        # shape of mean and var: (n_classes, n_features)
        # We broadcast to shape (n_samples, n_classes, n_features)
        # Compute log Gaussian likelihood component-wise

        # Expand dims for broadcasting
        X_expanded = X[:, np.newaxis, :]  # (n_samples, 1, n_features)
        mean_expanded = self.mean[np.newaxis, :, :]  # (1, n_classes, n_features)
        var_expanded = self.var[np.newaxis, :, :]    # (1, n_classes, n_features)

        # Calculate log probability density for each feature per class
        # Use formula: -0.5 * log(2 * pi * var) - ((x - mean)^2) / (2 * var)
        log_prob_density = (
            -0.5 * np.log(2 * np.pi * var_expanded + 1e-10)
            - ((X_expanded - mean_expanded) ** 2) / (2 * var_expanded + 1e-10)
        )

        # Sum over features to get total log likelihood for each class
        log_likelihood = np.sum(log_prob_density, axis=2)  # (n_samples, n_classes)

        # Add log prior to get log posterior
        log_posterior = log_likelihood + log_priors  # (n_samples, n_classes)

        # Choose class with highest posterior
        class_indices = np.argmax(log_posterior, axis=1)

        return self.classes[class_indices]


    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        predictions = self.predict(X)
        return np.mean(predictions == y)
