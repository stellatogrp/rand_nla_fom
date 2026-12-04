"""Ablation of the parameter-selection phase of inexact OSQP on the LASSO.

``run`` times, on the instances of ``studies_v4``, the steps a user pays
before the run (the norm of the design, the pilot run, the calibration of the
two costs) with one of them changed at a time, and the run at the parameters
each variant chooses; ``summarize`` pairs every variant with the a priori run
and with the unchanged selection of the same instance.
"""
