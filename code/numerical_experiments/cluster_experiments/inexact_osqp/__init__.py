"""Inexact OSQP (``tex/General_inexactness.tex``, subsection ``sec:osqp``) on the LASSO.

``qp`` lifts the LASSO of the earlier studies to OSQP's quadratic program,
``solvers`` holds the inner solvers of the KKT system and their contraction
constants, ``drs`` the reordered relaxed Douglas-Rachford method with the
relative error test, ``heuristics`` the choices of ``(rho, tau)``, ``sigma``,
and the stride, ``checks`` the certificate and the theory checks, ``run`` the
studies, and ``summarize`` their tables.  See ``README.md``.
"""
