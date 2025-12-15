import time
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from src.naive_bayes_project.classifier import MyNaiveBayes
from src.naive_bayes_project.utils import load_dataset, evaluate_model

def run_comparison(dataset_name):
    print(f"\n--- Dataset Analysis: {dataset_name} ---")
    X_train, X_test, y_train, y_test = load_dataset(dataset_name)
    
    n_loops = 100  # Averaging over 100 runs

    # 1. My Implementation
    start = time.perf_counter()
    for _ in range(n_loops):
        my_model = MyNaiveBayes()
        my_model.fit(X_train, y_train)
        my_preds = my_model.predict(X_test)
    my_time = (time.perf_counter() - start) / n_loops
    my_acc = evaluate_model(y_test, my_preds)['accuracy']

    # 2. Scikit-Learn
    start = time.perf_counter()
    for _ in range(n_loops):
        sk_model = GaussianNB()
        sk_model.fit(X_train, y_train)
        sk_preds = sk_model.predict(X_test)
    sk_time = (time.perf_counter() - start) / n_loops
    sk_acc = np.mean(sk_preds == y_test)

    # Check for exact match
    are_identical = np.array_equal(my_preds, sk_preds)

    results = {
        "Model": ["MyNaiveBayes", "Sklearn GaussianNB"],
        "Accuracy": [my_acc, sk_acc],
        "Avg Time (s)": [f"{my_time:.6f}", f"{sk_time:.6f}"],
        "Identical": [are_identical, "-"]
    }
    print(pd.DataFrame(results))

if __name__ == "__main__":
    run_comparison("iris")
    run_comparison("breast_cancer")