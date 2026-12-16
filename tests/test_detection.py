import unittest

import numpy as np

from kikuchi.band_detection import detect_bands


class BandDetectionTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.indices((512, 512))
        self.radius = np.hypot(self.x - 258, self.y - 255)
        self.disk = 100 + 30_000 * (self.radius < 30)

    def test_round_cutoff_alone_does_not_generate_band_candidates(self):
        pixels = (self.disk + 2200 * (self.radius < 51)).astype(np.uint16)
        result = detect_bands(pixels)
        self.assertEqual(result.status, "no_bands")
        self.assertEqual(result.reason, "no_supported_paired_edges")
        self.assertAlmostEqual(result.disk.cutoff_radius_px, 51, delta=1)
        self.assertEqual(result.bands, ())

    def test_line_proposals_use_original_pixels_and_exclude_the_footer(self):
        vertical = 2600 * np.exp(-.5 * ((self.x - 215) / 3)**2) * (abs(self.y - 255) < 45)
        horizontal = 2800 * np.exp(-.5 * ((self.y - 302) / 3)**2) * (abs(self.x - 255) < 48)
        square = (self.disk + vertical + horizontal).astype(np.uint16)
        tall = np.vstack((square, np.zeros((21, 512), dtype=np.uint16)))
        tall[519:529, 196:314] = 65_280
        result = detect_bands(tall)
        self.assertEqual(result, detect_bands(square))
        self.assertEqual(result.status, "unindexed_candidates")
        self.assertEqual(result.reason, "family_assignment_unverified")
        np.testing.assert_allclose(result.disk.center, (258, 255), atol=.5)
        first, second = sorted(result.bands[:2], key=lambda band: -abs(band.normal_angle_deg - 90))
        self.assertLess(min(first.normal_angle_deg, 180 - first.normal_angle_deg), 3)
        self.assertAlmostEqual(second.normal_angle_deg, 90, delta=3)
        self.assertAlmostEqual(np.mean(first.centerline, axis=0)[0], 215, delta=2)
        self.assertAlmostEqual(np.mean(second.centerline, axis=0)[1], 302, delta=2)

    def test_blank_frame_abstains(self):
        result = detect_bands(np.zeros((512, 512), dtype=np.uint16))
        self.assertEqual(result.reason, "insufficient_contrast")
        self.assertIsNone(result.disk)


if __name__ == "__main__":
    unittest.main()
