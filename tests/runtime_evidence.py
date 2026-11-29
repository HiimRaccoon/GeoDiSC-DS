"""Actual local identities inside synthetic artifact receipts; no UIT claims."""
from geobench.config import verified_configuration
from geobench.deployment import capture_runtime


def runtime_receipt(**values):
    return {**capture_runtime(),'configuration':verified_configuration(),**values}
