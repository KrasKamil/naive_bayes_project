====================================
Naive Bayes Classifier Project
====================================

.. image:: https://img.shields.io/badge/python-3.8+-blue.svg
   :target: https://www.python.org/downloads/
   :alt: Python Version

.. image:: https://img.shields.io/badge/status-active-green.svg
   :alt: Project Status

**A highly optimized, pure NumPy implementation of the Gaussian Naive Bayes classifier.**

This project implements the Gaussian Naive Bayes algorithm from scratch, strictly following the mathematical principles of probability density functions. It provides a Scikit-Learn compatible API but is optimized for speed on smaller datasets by removing the heavy overhead associated with larger frameworks.

Features
========

* **Pure NumPy:** No heavy dependencies, lightweight and understandable code base.
* **Scikit-Learn Compatibility:** Implements standard ``.fit()`` and ``.predict()`` methods.
* **High Performance:** Significantly faster than ``sklearn.naive_bayes.GaussianNB`` on small datasets due to lower overhead.
* **Fully Documented:** Comprehensive API documentation generated with Sphinx.

Installation
============

You can install the required dependencies using pip:

.. code-block:: bash

    pip install -r requirements.txt

To install the package in editable mode (for developers):

.. code-block:: bash

    pip install -e .

Quick Start
===========

Here is a simple example of how to use the classifier with the Iris dataset:

.. code-block:: python

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from naive_bayes_project.classifier import MyNaiveBayes

    # 1. Load data
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Initialize and Train
    model = MyNaiveBayes()
    model.fit(X_train, y_train)

    # 3. Predict
    predictions = model.predict(X_test)
    print(f"Predictions: {predictions}")

Performance
===========

We benchmarked our implementation against Scikit-Learn's ``GaussianNB``. The results show that our implementation is **identical in accuracy** but significantly faster for small datasets due to reduced validation overhead.

**Benchmark Results (Avg over 100 runs):**

+-----------------+------------+-------------------+-----------------------+
| Dataset         | Accuracy   | MyNaiveBayes Time | Speedup vs Sklearn    |
+=================+============+===================+=======================+
| Iris            | 100%       | 0.000356s         | **~7.6x Faster**      |
+-----------------+------------+-------------------+-----------------------+
| Breast Cancer   | 96.5%      | 0.000715s         | **~2.2x Faster**      |
+-----------------+------------+-------------------+-----------------------+

*Note: Benchmarks run on a local development machine using `compare_sklearn.py`. See documentation for details.*

Documentation
=============

To build the project documentation locally:

.. code-block:: bash

    tox -e docs

The HTML documentation will be available in ``docs/_build/html/index.html``.

Authors
=======

This project is developed and maintained by:

* **KrasKamil** - *Project Lead & Implementation*
* **Igor** - *Core Developer*

See ``AUTHORS.rst`` for the full list of contributors.

License
=======

This project is licensed under the MIT License - see the ``LICENSE.txt`` file for details.