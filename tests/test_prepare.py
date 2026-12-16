import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

from kikuchi.images import Box, flucam_geometry
from kikuchi.prepare import parse_flucam_labels, prepare


class LabelTests(unittest.TestCase):
    def test_signed_pairs_and_suffixes(self):
        for stem, expected in (
            ("FluCam CCD +304 -304", (3.04, -3.04, "unspecified")),
            ("FluCam CCD +075 +214", (0.75, 2.14, "unspecified")),
            ("FluCam CCD -162+202", (-1.62, 2.02, "unspecified")),
            ("FluCam CCD-526 +288", (-5.26, 2.88, "unspecified")),
            ("FluCam CCD -308 +288 no HAADF", (-3.08, 2.88, "no haadf")),
            ("FluCam CCD -791 +329 ", (-7.91, 3.29, "unspecified")),
            ("FluCam CCD UNKNOWN +115 +506", (None, None, "unknown")),
            ("FluCam CCD UNKNOW +115 +506 no haadf", (None, None, "unknown")),
        ):
            with self.subTest(stem=stem):
                self.assertEqual(parse_flucam_labels(stem), expected)

    def test_rejects_incomplete_or_ambiguous_labels(self):
        for stem in ("FluCam CCD 77 +288", "FluCam CCD -77", "FluCam CCD -77 +288 +1"):
            with self.subTest(stem=stem), self.assertRaises(ValueError):
                parse_flucam_labels(stem)


class GeometryTests(unittest.TestCase):
    def test_crop_mapping_and_footer_exclusion(self):
        for height in (512, 533):
            with self.subTest(height=height):
                pixels = np.zeros((height, 512), dtype=np.uint16)
                pixels[211, 165] = 40_000
                if height == 533:
                    pixels[519:529, 196:314] = 65_280
                geometry = flucam_geometry(pixels)
                self.assertEqual(geometry.canvas.crop(pixels).shape, (512, 512))
                self.assertEqual(geometry.canvas.crop(pixels).max(), 40_000)
                review = geometry.center_crop.crop(pixels)
                self.assertEqual(review.shape, (256, 256))
                self.assertEqual(review[83, 37], 40_000)
                self.assertEqual(geometry.center_crop.to_original(37, 83), (165, 211))
                expected_bar = Box(196, 519, 314, 529) if height == 533 else None
                self.assertEqual(geometry.scale_bar, expected_bar)


class PrepareTests(unittest.TestCase):
    def test_archive_and_directory_have_the_same_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "known"
            source.mkdir()
            files = (
                "FluCam CCD -077 +288 no HAADF.tif",
                "FluCam CCD -077+288.tif",
                "FluCam CCD +134 +202.tif",
                "FluCam CCD UNKNOWN +115 +506.tif",
                "FluCam CCD -077.tif",
            )
            archive_path = root / "input.zip"
            with ZipFile(archive_path, "w") as archive:
                for index, name in enumerate(files):
                    path = source / name
                    pixels = np.full((512, 512), fill_value=index, dtype=np.uint16)
                    tifffile.imwrite(path, pixels)
                    archive.write(path, name)

            archive_out, directory_out = root / "archive-run", source / "directory-run"
            report = prepare(archive_path, archive_out)
            prepare(source, directory_out)
            prepare(source, directory_out)
            for name in ("manifest.csv", "data_report.json"):
                self.assertEqual((archive_out / name).read_bytes(), (directory_out / name).read_bytes())
            self.assertEqual(report["repeated_groups"], {"a-0.77_b+2.88": 2})
            self.assertEqual(report["unlabeled_flucam_tiffs"], 1)
            self.assertEqual(report["recorded_setting_units"], "degrees")
            self.assertEqual(len(report["issues"]), 1)

            with (archive_out / "manifest.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            unlabeled = next(row for row in rows if row["role"] == "unlabeled_flucam")
            self.assertEqual((unlabeled["alpha_deg"], unlabeled["beta_deg"], unlabeled["setting_group_id"]), ("", "", ""))
            self.assertRegex(unlabeled["image_id"], r"^[0-9a-f]{20}$")
            known = next(row for row in rows if row["relative_path"] == files[0])
            self.assertEqual((known["alpha_deg"], known["beta_deg"]), ("-0.77", "+2.88"))


if __name__ == "__main__":
    unittest.main()
