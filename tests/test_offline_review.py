import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import tifffile

from kikuchi.offline_review import run_review
from kikuchi.prepare import prepare


class OfflineReviewTests(unittest.TestCase):
    def test_recorded_degree_settings_do_not_change_frame_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            tiff = source / "FluCam CCD -308 +288.tif"
            tifffile.imwrite(tiff, np.zeros((512, 512), dtype=np.uint16))
            image_id = hashlib.sha256(tiff.read_bytes()).hexdigest()[:20]
            reference = root / "reference.json"
            reference.write_text(json.dumps({
                "status": "confirmed_from_acquisition", "units": "degrees",
                "alpha_deg": -3.08, "beta_deg": 2.88, "reference_image_ids": [image_id],
                "evidence": "Synthetic acquisition fixture",
            }), encoding="utf-8")
            inventory, out = root / "inventory", root / "with_metadata"
            prepare(source, inventory, reference)

            blind = run_review(tiff, None, None, root / "without_metadata")["frames"][0]
            report = run_review(source, inventory / "manifest.csv", reference, out)
            self.assertEqual((report["frames_processed"], report["ranked_frames"], report["abstained_frames"]), (1, 0, 1))
            frame = report["frames"][0]
            self.assertEqual(frame["review_reason"], "insufficient_contrast")
            self.assertTrue(frame["reference_image"])
            metadata = {"recorded_alpha_deg", "recorded_beta_deg", "reference_image"}
            self.assertEqual({key: value for key, value in frame.items() if key not in metadata},
                             {key: value for key, value in blind.items() if key not in metadata})
            with (out / "ranked_frames.csv").open(newline="", encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual((row["recorded_alpha_deg"], row["recorded_beta_deg"]), ("-3.08", "+2.88"))
            self.assertIn("-3.08°, +2.88°", (out / "review.html").read_text(encoding="utf-8"))
            with Image.open(out / frame["overlay"]) as overlay:
                self.assertEqual(overlay.format, "PNG")


if __name__ == "__main__":
    unittest.main()
