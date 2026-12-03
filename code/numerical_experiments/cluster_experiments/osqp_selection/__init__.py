"""Parameter selection for inexact OSQP on the LASSO (campaign ``studies_v4``).

How much does choosing ``(rho, tau)`` beforehand, by the work bound of
``tex/General_inexactness.tex`` (paragraph "Selecting rho and tau for total
GMRES work"), help against fixing it a priori, and how do the parameters
chosen separately, one rule at a time, compare with all of them chosen at
once from one cost bound?

``strategies`` holds the selection rules and the cost model, ``run`` the
studies, and ``summarize`` their tables.  The method, the inner solvers, and
the separate heuristics are those of ``inexact_osqp``, imported unchanged.
See ``README.md``.
"""
