import unittest
from dataclasses import replace

import numpy as np

from kikuchi.band_detection import Detection, Disk, FluCamMask
from kikuchi.frame_selection import Crossing, FrameEvidence, annulus_evidence, rank_for_review, review_candidate
from kikuchi.images import Box


class FrameSelectionTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((512, 512)) - 256
        self.angular_coordinate = np.arctan2(y, x)
        self.crossing = Crossing((257, 256), 1, 0, (1, 2, 3))

    def evidence(self, mode, crossing=None, cutoff=None, rotation=0):
        disk = Disk((256, 256), 31, 35, cutoff, None)
        detection = Detection("unindexed_candidates", "synthetic", Box(128, 128, 384, 384), disk)
        image = .02 * np.cos(mode * (self.angular_coordinate - rotation))
        return FrameEvidence(detection, image, crossing, None)

    def test_signed_contrast_detects_odd_and_even_modes_after_rotation(self):
        odd = annulus_evidence(self.evidence(11, rotation=.3))
        even = annulus_evidence(self.evidence(12, rotation=.55))
        self.assertGreater(odd.odd_fraction((5, 24)), .999)
        self.assertLess(even.odd_fraction((5, 24)), .001)

    def test_review_ranking_requires_a_crossing_and_does_not_promote_extrapolation(self):
        coherent = review_candidate(self.evidence(11, self.crossing))
        bright_repeat = review_candidate(self.evidence(12, self.crossing))
        no_geometry = review_candidate(self.evidence(11))
        cutoff = review_candidate(self.evidence(11, self.crossing, cutoff=49))
        candidates = {"bright_repeat": bright_repeat, "coherent": coherent, "no_geometry": no_geometry, "cutoff": cutoff}
        self.assertEqual(rank_for_review(candidates), ["coherent", "bright_repeat"])
        self.assertEqual(cutoff.reason, "insufficient_off_core_coverage")
        self.assertEqual(no_geometry.reason, "no_near_center_triplet")
        self.assertEqual(coherent.reason, "extrapolated_crossing")
        self.assertFalse(coherent.supported_near_center)

    def test_fixed_pixel_window_counts_masked_radii_instead_of_resizing_the_window(self):
        frame = self.evidence(11, cutoff=49)
        common = annulus_evidence(frame, (38, 44), absolute_pixels=True)
        self.assertEqual(common.sampled_radii, 34)
        strict = replace(frame, mask=FluCamMask(cutoff_margin_px=7))
        cropped = annulus_evidence(strict, (38, 44), absolute_pixels=True)
        self.assertLess(cropped.sampled_radii, common.sampled_radii)
        self.assertLess(cropped.radial_coverage, 1)


if __name__ == "__main__":
    unittest.main()
