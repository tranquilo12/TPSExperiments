"""Lifetime boundary between candidate and stock reference subprocesses."""
from __future__ import annotations
from tps_suite.adapters.base import SubprocessWorker


def run_stock_after_candidate(candidate, callback, *, factory=None):
    """Stop the candidate fully before starting the reference worker."""
    candidate.close()
    factory = factory or (lambda: SubprocessWorker('qwen4_oracle'))
    oracle = factory()
    try:
        return callback(oracle)
    finally:
        oracle.close()
