============
Contributing
============

Welcome to ``naive_bayes_project`` contributor's guide.

This document focuses on getting any potential contributor familiarized
with the development processes.

Please notice, all users and contributors are expected to be **open,
considerate, reasonable, and respectful**. When in doubt, `Python Software
Foundation's Code of Conduct`_ is a good reference in terms of behavior
guidelines.


Issue Reports
=============

If you experience bugs or general issues with ``naive_bayes_project``, please have a look
on the `issue tracker`_. If you don't see anything useful there, please feel
free to fire an issue report.

.. tip::
   Please don't forget to include the closed issues in your search.
   Sometimes a solution was already reported, and the problem is considered
   **solved**.

New issue reports should include information about your programming environment
(e.g., operating system, Python version) and steps to reproduce the problem.
Please try also to simplify the reproduction steps to a very minimal example
that still illustrates the problem you are facing.


Documentation Improvements
==========================

You can help improve ``naive_bayes_project`` docs by making them more readable and coherent, or
by adding missing information and correcting mistakes.

``naive_bayes_project`` documentation uses Sphinx_ as its main documentation compiler.
This means that the docs are kept in the same repository as the project code, and
that any documentation update is done in the same way was a code contribution.

When working on documentation changes in your local machine, you can
compile them using |tox|_::

    tox -e docs

and use Python's built-in web server for a preview in your web browser
(``http://localhost:8000``)::

    python3 -m http.server --directory 'docs/_build/html'


Code Contributions
==================

Submit an issue
---------------

Before you work on any non-trivial code contribution it's best to first create
a report in the `issue tracker`_ to start a discussion on the subject.
This often provides additional considerations and avoids unnecessary work.

Create an environment
---------------------

Before you start coding, we recommend creating an isolated `virtual
environment`_ to avoid any problems with your installed Python packages.
This can easily be done via either |virtualenv|_::

    virtualenv <PATH TO VENV>
    source <PATH TO VENV>/bin/activate

or Miniconda_::

    conda create -n naive_bayes_project python=3 pytest
    conda activate naive_bayes_project

Clone the repository
--------------------

#. Fork the project repository_: click on the *Fork* button near the top of the
   page. This creates a copy of the code under your account on GitHub.
#. Clone this copy to your local disk::

    git clone git@github.com:KrasKamil/naive_bayes_project.git
    cd naive_bayes_project

#. You should run::

    pip install -e .

   to be able to import the package under development in the Python REPL.

Implement your changes
----------------------

#. Create a branch to hold your changes::

    git checkout -b my-feature

   and start making changes. Never work on the main branch!

#. Start your work on this branch. Don't forget to add docstrings_ to new
   functions, modules and classes.

#. Add yourself to the list of contributors in ``AUTHORS.rst``.

#. When you’re done editing, do::

    git add <MODIFIED FILES>
    git commit

#. Please check that your changes don't break any unit tests with::

    tox

Submit your contribution
------------------------

#. If everything works fine, push your local branch to GitHub with::

    git push -u origin my-feature

#. Go to the web page of your fork and click "Create pull request"
   to send your changes for review.

Troubleshooting
---------------

The following tips can be used when facing problems to build or test the
package:

#. Make sure to have a reliable |tox|_ installation that uses the correct
   Python version. When in doubt you can run::

    tox --version

#. `Pytest can drop you`_ in an interactive session in the case an error occurs.
   In order to do that you need to pass a ``--pdb`` option (for example by
   running ``tox -- -k <NAME OF THE FALLING TEST> --pdb``).


.. <-- start -->

.. |virtualenv| replace:: ``virtualenv``
.. |tox| replace:: ``tox``

.. _repository: https://github.com/KrasKamil/naive_bayes_project
.. _issue tracker: https://github.com/KrasKamil/naive_bayes_project/issues
.. <-- end -->

.. _docstrings: https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html
.. _Miniconda: https://docs.conda.io/en/latest/miniconda.html
.. _Pytest can drop you: https://docs.pytest.org/en/stable/how-to/failures.html#using-python-library-pdb-with-pytest
.. _Python Software Foundation's Code of Conduct: https://www.python.org/psf/conduct/
.. _Sphinx: https://www.sphinx-doc.org/en/master/
.. _tox: https://tox.wiki/en/stable/
.. _virtual environment: https://realpython.com/python-virtual-environments-a-primer/
.. _virtualenv: https://virtualenv.pypa.io/en/stable/