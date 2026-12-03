import torch

from theory_checks.run_all_theory_checks import crossing_and_fiber, drift_checks, inv_checks


def test_partition_ties_and_queries():
    with torch.inference_mode():inv_checks()


def test_closed_drift_and_associative_scan():
    drift_checks()


def test_continuity_and_additive_fiber():
    with torch.inference_mode():crossing_and_fiber()
