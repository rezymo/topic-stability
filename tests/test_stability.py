import unittest
import numpy as np
from src.stability import agreement


class StabilityTests(unittest.TestCase):
    """Check invariance and unsupported documents."""

    def test_permutation(self):
        """Renumbering clusters should not affect agreement."""
        mask = np.ones(4, dtype=bool)
        y = np.array([0, 0, 1, 1])
        self.assertEqual(agreement([(y, mask), (1 - y, mask)]), 1)

    def test_missing(self):
        """An unsupported document must not change the result."""
        mask = np.array([True, True, True, False])
        y = np.array([0, 0, 1, 1])
        self.assertEqual(
            agreement([(y, mask), (np.array([0, 0, 1, 0]), ~np.zeros(4, dtype=bool))]),
            1,
        )
