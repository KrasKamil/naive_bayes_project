# Developer Guide & Workflow

This document outlines the setup, workflow, and implementation details for the Naive Bayes project.

## 1. Quick Start (Environment Setup)

To ensure consistency and avoid dependency issues, follow these steps exactly:

### Step 1: Clone and Enter

```bash
git clone https://github.com/KrasKamil/naive_bayes_project.git
cd naive_bayes_project
```

### Step 2: Virtual Environment

We use venv to isolate dependencies.

```bash
# Create venv
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/macOS)
source .venv/bin/activate
```

### Step 3: Install in Editable Mode

This is crucial for PyScaffold structure. It allows you to edit code in src/ and immediately see changes without reinstalling.

```bash
pip install -e .
pip install -r requirements.txt
```

## 2. Git Workflow (Strict Rules)

To score full points for "Repository Hygiene", we follow a strict branching model.

**NEVER push directly to main.**

- **Pick an Issue:** Check the [podejrzany link usunięto].
- **Create a Branch:** Name it according to the feature.

```bash
git checkout -b feat/implementation-fit  # Example
```

- **Commit Often:** Use descriptive messages.
- **Pull Request:** When ready, push the branch and open a Pull Request (PR) to main.
  - Assign the Tester as a reviewer.
  - Wait for approval before merging.

## 3. Implementation Tips: Naive Bayes

### Mathematical Stability (Crucial!)

When calculating probabilities, multiplying many small numbers (e.g., $0.001 \times 0.002 \dots$) leads to arithmetic underflow (result becomes 0).

**Solution: Use Log-Probabilities.**

Instead of $P(A) \times P(B)$, compute $\log(P(A)) + \log(P(B))$.

*Note: Scikit-learn uses predict_log_proba for this reason.*

### Vectorization

Avoid Python for loops over data rows. They are too slow for large datasets.

Use NumPy broadcasting.

Example: Calculating mean for all columns at once:

```python
self.means = np.mean(X, axis=0)
```

### Scikit-Learn Compatibility

Your class should roughly follow this structure to make the comparison script easier:

```python
class MyNaiveBayes:
    def fit(self, X, y):
        """
        X: array-like, shape (n_samples, n_features)
        y: array-like, shape (n_samples,)
        """
        # 1. Calculate priors P(C)
        # 2. Calculate likelihoods P(X|C) (Mean/Var for Gauss, or Counts for Multinomial)
        return self

    def predict(self, X):
        # 1. Calculate posterior probability for each class
        # 2. Return class with max probability
        pass
```

## 4. Definition of Done

A task is considered "Done" when:

- The code is pushed to the branch.
- It runs without syntax errors.
- Docstrings are added (NumPy or Google style).
- A Pull Request is opened.


