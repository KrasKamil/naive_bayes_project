import pytest
import numpy as np
from naive_bayes_project.classifier import MyNaiveBayes

@pytest.fixture
def simple_data():
    """
    Fixture (helper) deliver simple dataset for testing.
    """
    # X: 4 próbki, 2 cechy
    X = np.array([
        [1.0, 1.0], [1.1, 1.1],  # Klasa 0 (małe liczby)
        [10.0, 10.0], [10.1, 10.1] # Klasa 1 (duże liczby)
    ])
    y = np.array([0, 0, 1, 1])
    return X, y

def test_project_import():
    """Check if the project module can be imported."""
    import naive_bayes_project
    assert naive_bayes_project is not None

def test_initialization():
    """Check initial attributes of the model."""
    model = MyNaiveBayes()
    assert model.mean is None
    assert model.classes is None

def test_fit_attributes_shapes(simple_data):
    """
    Check if fit method correctly sets model attributes with expected shapes.
    """
    X, y = simple_data
    model = MyNaiveBayes()
    model.fit(X, y)

    assert len(model.classes) == 2
    
    # Mamy 2 klasy i 2 cechy, więc średnie muszą mieć wymiar (2, 2)
    assert model.mean.shape == (2, 2)
    assert model.var.shape == (2, 2)
    
    # Priors should have length equal to number of classes
    assert len(model.priors) == 2
    # probabilities should sum to 1
    assert np.isclose(model.priors.sum(), 1.0)

def test_predict_simple_logic(simple_data):
    """
    check if properly predicts classes for simple test samples.
    """
    X_train, y_train = simple_data
    model = MyNaiveBayes()
    model.fit(X_train, y_train)

    # Testujemy nowe dane:
    # [1.05, 1.05] jest blisko klasy 0
    # [10.05, 10.05] jest blisko klasy 1
    X_test = np.array([[1.05, 1.05], [10.05, 10.05]])
    
    preds = model.predict(X_test)
    
    # Oczekujemy [0, 1]
    expected = np.array([0, 1])
    assert np.array_equal(preds, expected)

def test_score_accuracy(simple_data):
    """Sprawdza, czy metoda score zwraca poprawną dokładność (1.0 dla danych treningowych)."""
    X, y = simple_data
    model = MyNaiveBayes()
    model.fit(X, y)
    
    acc = model.score(X, y)
    assert acc == 1.0