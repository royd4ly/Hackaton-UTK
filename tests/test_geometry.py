import unittest

import numpy as np

from kikuchi.manual_geometry import band_centerline, intersect_bands


class ManualGeometryTests(unittest.TestCase):
    def test_weighted_intersection_with_both_edges(self):
        first = band_centerline({"edges": [[[130, 98], [170, 98]], [[165, 102], [125, 102]]]})
        second = band_centerline({"centerline": [[150, 80], [150, 120]]})
        np.testing.assert_allclose(first, [[130, 100], [165, 100]])
        result = intersect_bands(np.array([first, second]), np.array([1.0, 2.0]))
        np.testing.assert_allclose(result.point, [150, 100])
        self.assertAlmostEqual(result.residual_px, 0)
        self.assertTrue(result.supported)

    def test_parallel_and_extrapolated_traces(self):
        first = [[10, 10], [30, 10]]
        with self.assertRaisesRegex(ValueError, "near-parallel"):
            intersect_bands(np.array([first, [[10, 20], [30, 20.1]]]), np.ones(2))
        far = intersect_bands(np.array([first, [[80, 10], [80, 30]]]), np.ones(2))
        self.assertFalse(far.supported)
        self.assertEqual(far.outside_trace_count, 1)
