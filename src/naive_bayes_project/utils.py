import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def load_dataset(dataset_name: str = 'iris', test_size: float = 0.2, random_state: int = 42) -> Tuple:
    """ Load and split a dataset for training and testing.

    Args:
        dataset_name: Name of the dataset ('iris' or 'breast_cancer')
        test_size: Proportion of dataset to use for testing
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    if dataset_name == 'iris':
        data = load_iris()
    elif dataset_name == 'breast_cancer':
        data = load_breast_cancer()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Evaluate the classification model performance.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred : np.ndarray
        Predicted labels.

    Returns
    -------
    dict
        Dictionary with accuracy, number of correct predictions, and total samples.
    """
    # Calculate evaluation metrics
    accuracy = np.mean(y_true == y_pred)
    return {
        'accuracy': accuracy,
        'correct': np.sum(y_true == y_pred),
        'total': len(y_true)
    }