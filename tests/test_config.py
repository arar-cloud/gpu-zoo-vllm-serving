"""Validation tests for serving configuration and wrapper outputs."""

import math
import unittest
from src.serve_wrapper import load_serving_config_flags, serve_batch


def test_serving_files_load():
    flags = load_serving_config_flags()
    assert isinstance(flags, dict)
    assert "yaml_prefix_caching" in flags
    assert "triton_dynamic_batching" in flags


def test_serve_batch_outputs():
    weight = sum(1.0 / (k * k + 1.0) for k in range(1, 501))
    actual = serve_batch([1.0, 2.0, 3.0])
    for idx, val in enumerate([1.0, 2.0, 3.0]):
        assert math.isclose(actual[idx], round(val * weight, 6), rel_tol=1e-4, abs_tol=1e-5)


class TestServingConfig(unittest.TestCase):
    def test_files_load(self):
        test_serving_files_load()

    def test_batch_outputs(self):
        test_serve_batch_outputs()


if __name__ == "__main__":
    unittest.main()
