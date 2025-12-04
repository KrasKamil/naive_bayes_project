==============================
Gaussian Naive Bayes Algorithm
==============================

This project implements the Gaussian Naive Bayes classifier. It is a variant of the
naive Bayes classifier for continuous data that assumes feature values for each class
follow a normal (Gaussian) distribution.

Theoretical Background
----------------------

The classifier is based on Bayes' theorem:

.. math::

   P(y \mid X) = \frac{P(X \mid y) \cdot P(y)}{P(X)}

Where:
 * :math:`P(y \mid X)` is the posterior probability (the probability of class :math:`y` for sample :math:`X`).
 * :math:`P(y)` is the prior probability of the class (its frequency in the training set).
 * :math:`P(X \mid y)` is the likelihood.

Under the "naive" assumption (feature independence), the likelihood for a feature vector
:math:`X = [x_1, x_2, ..., x_n]` is the product of the likelihoods of the individual features:

.. math::

   P(X \mid y) = \prod_{i=1}^{n} P(x_i \mid y)

For continuous features we assume a Gaussian distribution:

.. math::

   P(x_i \mid y) = \frac{1}{\sqrt{2\pi\sigma^2_y}} \exp\left(-\frac{(x_i - \mu_y)^2}{2\sigma^2_y}\right)

Implementation Details
----------------------

Our implementation in the class :class:`naive_bayes_project.classifier.MyNaiveBayes`
introduces several practical optimizations compared to the raw mathematical formulas.

1. Log-Probabilities (Numerical Stability)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Multiplying many small probabilities (values in the range 0–1) can cause arithmetic
underflow (results rounded to zero). To avoid this, we work with logarithms of
probabilities, turning multiplications into additions:

.. math::

   \log(P(y \mid X)) \propto \log(P(y)) + \sum_{i=1}^{n} \log(P(x_i \mid y))

In the code we compute the log of the probability density (log PDF) directly from the formula:

.. math::

   \log(PDF) = -0.5 \cdot \log(2\pi\sigma^2) - \frac{(x - \mu)^2}{2\sigma^2}

2. Vectorization (NumPy Broadcasting)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Instead of slow Python `for` loops, we use NumPy broadcasting. This allows prediction
for the entire test set at once.

Array dimensions are expanded to enable operations on three-dimensional structures:

* **Input data X:** ``(n_samples, 1, n_features)``
* **Means and variances:** ``(1, n_classes, n_features)``

This enables computing the likelihood matrix in a single, highly optimized operation.

3. Preventing Division by Zero
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A small constant epsilon (:math:`\epsilon = 1e-10`) is added to variance computations
and to prior probabilities. This prevents division-by-zero errors or taking the logarithm
of zero when features have constant values.

Usage example
-------------

.. code-block:: python

    from naive_bayes_project.classifier import MyNaiveBayes
    import numpy as np

    # Training data
    X_train = np.array([[1, 2], [3, 4], [8, 9]])
    y_train = np.array([0, 0, 1])

    # Initialization and training
    clf = MyNaiveBayes()
    clf.fit(X_train, y_train)

    # Prediction
    X_test = np.array([[2, 3]])
    prediction = clf.predict(X_test)