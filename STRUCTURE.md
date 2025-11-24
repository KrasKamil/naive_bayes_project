Project Structure & Responsibilities

This document maps the repository layout and explains where to place code so the project stays PyScaffold-compatible.

## File Tree Layout

```
naive_bayes_project/
├── src/
│   └── naive_bayes_project/
│       ├── __init__.py
│       ├── classifier.py      <-- [DEV] IGOR: Main class `MyNaiveBayes` goes here
│       └── utils.py           <-- [DEV] IGOR: Helpers (e.g., data loading)
├── experiments/
│   └── compare_sklearn.py     <-- [DEV] IGOR: Comparison script (your vs scikit-learn)
├── tests/
│   ├── conftest.py
│   └── test_classifier.py     <-- [QA] TESTER: Unit tests (pytest)
├── docs/                      <-- [QA] TESTER: Sphinx / documentation files
├── setup.cfg                  <-- Configuration (dependencies, tooling)
├── requirements.txt           <-- Pip requirements
└── README.md
```

## Where to write code

- **Developer (Igor)**: work primarily under `src/` and `experiments/`.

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

## Common Mistakes to Avoid

- ❌ Do not create a `main.py` in the repository root (`naive_bayes_project/`).
- ❌ Do not modify `__init__.py` unless you know what you are doing.
- ✅ Always use relative imports or full package imports inside `src/`.

---

If you want, I can also:
- add a short `README.md` example showing how to run `MyNaiveBayes`, or
- create a minimal `experiments/compare_sklearn.py` skeleton for quick comparisons.