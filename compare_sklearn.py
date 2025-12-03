import time
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from src.naive_bayes_project.classifier import MyNaiveBayes
from src.naive_bayes_project.utils import load_dataset, evaluate_model

def run_comparison(dataset_name):
    print(f"\n--- Analiza zbioru: {dataset_name} ---")
    X_train, X_test, y_train, y_test = load_dataset(dataset_name)

    # 1. Nasza implementacja
    start = time.time()
    my_model = MyNaiveBayes()
    my_model.fit(X_train, y_train)
    my_preds = my_model.predict(X_test)
    my_time = time.time() - start
    my_acc = evaluate_model(y_test, my_preds)['accuracy']

    # 2. Scikit-Learn
    start = time.time()
    sk_model = GaussianNB()
    sk_model.fit(X_train, y_train)
    sk_preds = sk_model.predict(X_test)
    sk_time = time.time() - start
    sk_acc = np.mean(sk_preds == y_test)

    # Wyniki
    results = {
        "Model": ["MyNaiveBayes", "Sklearn GaussianNB"],
        "Accuracy": [my_acc, sk_acc],
        "Time (s)": [my_time, sk_time],
        "Difference": ["-", f"{my_acc - sk_acc:.4f}"]
    }
    print(pd.DataFrame(results))

if __name__ == "__main__":
    run_comparison("iris")
    run_comparison("breast_cancer")