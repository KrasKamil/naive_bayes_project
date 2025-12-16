Project Structure & Responsibilities

This document maps the repository layout and explains where to place code so the project stays PyScaffold-compatible.

## File Tree Layout

```
naive_bayes_project/
├── src/
│   └── naive_bayes_project/
│       ├── __init__.py
│       ├── classifier.py  
│       └── utils.py 
├── demo/
│   └── compare_sklearn.py
│   └── run_example.py
├── tests/
│   ├── conftest.py
│   └── test_classifier.py
│   └── test_utils.py  
├── docs/             
├── setup.cfg      
├── requirements.txt 
└── README.md
```

## Where to write code

- **Developer (Igor)**: work primarily under `src/` and `demo/`.

- **`src/naive_bayes_project/classifier.py`**
	- This is the core of the project.
	- Define the class `MyNaiveBayes` here.
	- Implement `fit()` and `predict()` methods.

- **`experiments/compare_sklearn.py`**
	- Create this file if it doesn't exist.
	- Import your class and scikit-learn to compare results.
	- Example import: `from naive_bayes_project.classifier import MyNaiveBayes`

- **Tester (QA)**: work primarily in `tests/` and `docs/`.

- **`tests/test_classifier.py`**
	- Place unit tests here.
	- Run tests with: `pytest`

## Documentation

- Put Sphinx or other documentation files in `docs/`.
