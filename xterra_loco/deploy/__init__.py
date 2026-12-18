"""Shared deploy.yaml contract.

The descriptor (``<run>/params/deploy.yaml``) records a training run's full
action / observation / gain contract so sim2sim and hardware bridges execute
the policy exactly as trained. Written by
:mod:`xterra_loco.deploy.mjlab_writer`, called from ``XTerraOnPolicyRunner``.
Consumed by ``scripts/_runtime.py`` (sim2sim and the evaluator).
"""
