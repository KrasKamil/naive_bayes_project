import pytest 
import numpy as np
from naive_bayes_project.utils import load_dataset, evaluate_model

def test_load_dataset():
    """Test if function load_dataset correctly loads data and splits it into Iris dataset """
    
    # We test split 20 % for a test
    X_train, X_test, y_train, y_test = load_dataset('iris', test_size=0.2, random_state=42)
    
    # Iris has 150 samples. so 20% from 150 is 30 samples for test
    assert X_test.shape[0] == 30
    assert X_train.shape[0] == 120
 
    # Check if we have 4 features in Iris dataset

    assert X_train.shape[1] == 4
    
    # Check if labels fit to dataset
    assert len(y_train) == 120
    assert len(y_test) == 30
    
def test_load_dataset_invalid_name():
    """Check if function load_dataset raises ValueError for invalid dataset name."""
    with pytest.raises(ValueError):
        load_dataset('the dataset does not exist')
        
def test_evaluate_model_accuracy():
    """check if evaluate_model correctly computes accuracy."""
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1])
    
    # Mamy 4 próbki:
    # 1 vs 1 (OK)
    # 0 vs 0 (OK)
    # 1 vs 0 (Błąd)
    # 1 vs 1 (OK)
    # Wynik: 3/4 poprawne = 0.75
    
    metrics = evaluate_model(y_true, y_pred)
    
    assert metrics['total'] == 4
    assert metrics['correct'] == 3
    assert metrics['accuracy'] == 0.75