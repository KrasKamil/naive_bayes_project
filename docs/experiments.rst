Comparison with Scikit-Learn
============================

To verify the correctness and performance of our ``MyNaiveBayes`` implementation, a comparison was conducted against the reference ``GaussianNB`` implementation from the Scikit-Learn library.

Methodology
-----------
The benchmarks were executed using the ``compare_sklearn.py`` script with the following parameters:

* **Iterations:** 100 loops (to average execution time).
* **Timing:** High-precision ``time.perf_counter()``.
* **Verification:** In addition to Accuracy, we verified if the prediction vectors are bit-perfect matches (Identical).

Results
-------

The benchmark yielded the following results:

.. code-block:: text

    --- Dataset Analysis: iris ---
                    Model  Accuracy Avg Time (s) Identical
    0        MyNaiveBayes       1.0     0.000356      True
    1  Sklearn GaussianNB       1.0     0.002736         -

    --- Dataset Analysis: breast_cancer ---
                    Model  Accuracy Avg Time (s) Identical
    0        MyNaiveBayes  0.964912     0.000715      True
    1  Sklearn GaussianNB  0.964912     0.001573         -

Analysis
--------

1.  **Correctness (Accuracy & Identical):**
    The ``Identical: True`` column confirms that our implementation is mathematically equivalent to Scikit-Learn. The returned predictions are exactly the same for every sample in the test set.

2.  **Performance (Time):**
    On small datasets (Iris, Breast Cancer), our implementation outperformed Scikit-Learn in terms of speed:
    
    * *Iris*: approx. **7.6x** faster.
    * *Breast Cancer*: approx. **2.2x** faster.

    **Conclusion:** Scikit-Learn incurs significant overhead due to extensive input validation and API dispatching. On small datasets, this overhead dominates the actual computation time. Our pure NumPy implementation, lacking these heavy safety checks, executes significantly faster in this specific scenario.