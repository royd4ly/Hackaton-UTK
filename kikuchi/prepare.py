"""Inventory FluCam data and normalize recorded acquisition settings."""

import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import astuple
from functools import partial
from io import BytesIO
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile

from .images import FluCamGeometry, flucam_display, flucam_geometry, read_flucam
from .reference import format_setting_degrees, load_reference


TIFF = {".tif", ".tiff"}
JPEG = {".jpg", ".jpeg"}
FLUCAM = re.compile(r"FluCam\s+CCD", re.IGNORECASE)
HAADF = re.compile(r"Acquire\s+HAADF", re.IGNORECASE)
UNKNOWN = re.compile(r"UNKNOW(?:N)?\b", re.IGNORECASE)
ANGLE_PAIR = re.compile(r"([+-]\d+)\s*([+-]\d+)(?:\s+(.*))?", re.ASCII)
EXPECTED_INVENTORY = {
    "known_flucam_tiffs": 18,
    "angle_groups": 14,
    "flucam_reference_jpegs": 1,
    "haadf_tiffs": 3,
}
FIELDS = (
    "relative_path", "image_id", "modality", "format", "width", "height", "dtype",
    "alpha_deg", "beta_deg", "acquisition_variant", "setting_group_id", "role",
    "canvas_xyxy", "review_crop_xyxy", "excluded_footer_xyxy", "scale_bar_xyxy", "issue",
)


def parse_flucam_labels(stem: str) -> tuple[float | None, float | None, str]:
    prefix = FLUCAM.match(stem)
    if prefix is None:
        raise ValueError("missing FluCam CCD prefix")
    label = stem[prefix.end():].strip()
    if UNKNOWN.match(label):
        return None, None, "unknown"
    match = ANGLE_PAIR.fullmatch(label)
    if match is None or re.match(r"[+-]?\d", match[3] or ""):
        raise ValueError("expected two signed acquisition labels after FluCam CCD")
    variant = " ".join((match[3] or "").split()).casefold() or "unspecified"
    return int(match[1]) / 100, int(match[2]) / 100, variant


def _box_columns(geometry: FluCamGeometry) -> dict:
    return {
        field: " ".join(map(str, astuple(box))) if box else ""
        for field, box in (
            ("canvas_xyxy", geometry.canvas),
            ("review_crop_xyxy", geometry.center_crop),
            ("excluded_footer_xyxy", geometry.excluded_footer),
            ("scale_bar_xyxy", geometry.scale_bar),
        )
    }


def _inspect(relative: str, read_bytes) -> tuple[dict, tuple[Image.Image, Image.Image] | None]:
    row = {"relative_path": relative, "role": "excluded"}
    path = PurePosixPath(relative)
    extension = path.suffix.casefold()
    if extension not in TIFF | JPEG:
        row["issue"] = "unsupported file extension"
        return row, None

    row["format"] = "TIFF" if extension in TIFF else "JPEG"
    try:
        if FLUCAM.match(path.stem):
            row["modality"] = "FluCam"
            alpha, beta, variant = parse_flucam_labels(path.stem)
            row.update(alpha_deg=alpha, beta_deg=beta, acquisition_variant=variant)
        elif HAADF.match(path.stem) and extension in TIFF:
            row["modality"] = "HAADF"
        else:
            raise ValueError("unrecognized acquisition filename")

        data = read_bytes()
        row["image_id"] = hashlib.sha256(data).hexdigest()[:20]
        with BytesIO(data) as stream:
            if extension in JPEG:
                with Image.open(stream, formats=["JPEG"]) as photo:
                    row.update(width=photo.width, height=photo.height, dtype=str(np.asarray(photo).dtype))
                row["role"] = "visual_reference"
                return row, None
            if row["modality"] == "HAADF":
                with tifffile.TiffFile(stream) as tiff:
                    page = tiff.pages[0]
                    row.update(width=page.imagewidth, height=page.imagelength, dtype=str(page.dtype))
                row["role"] = "alignment_context"
                return row, None
            pixels = read_flucam(stream)

        height, width = pixels.shape
        row.update(width=width, height=height, dtype=str(pixels.dtype))
        geometry = flucam_geometry(pixels)
        row.update(_box_columns(geometry))
        if alpha is None:
            row["role"] = "unlabeled_flucam"
            return row, None

        frames = _review_frames(pixels, geometry)
        row.update(role="known_flucam", setting_group_id=f"a{alpha:+.2f}_b{beta:+.2f}")
        return row, frames
    except (OSError, ValueError, RuntimeError, IndexError, zipfile.BadZipFile) as error:
        row["issue"] = str(error)
        return row, None


def _review_frames(pixels: np.ndarray, geometry: FluCamGeometry) -> tuple[Image.Image, Image.Image]:
    display = flucam_display(pixels, geometry.canvas)
    full = display.convert("RGB")
    if geometry.excluded_footer:
        boundary = geometry.canvas.y1 - 1
        ImageDraw.Draw(full).line((0, boundary, full.width - 1, boundary), fill="#edb55b", width=2)
    crop = geometry.center_crop
    center = display.crop((crop.x0, crop.y0, crop.x1, crop.y1))
    return full, center.convert("RGB")


def _save_montage(path: Path, reviews: list, frame_index: int, title: str) -> None:
    columns, cell_width, cell_height = 4, 276, 300
    rows = max(1, (len(reviews) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell_width, 52 + rows * cell_height), "#f2f4f5")
    draw = ImageDraw.Draw(sheet)
    normal, heading = ImageFont.load_default(size=13), ImageFont.load_default(size=21)
    draw.text((14, 13), title, font=heading, fill="#182b39")
    if not reviews:
        draw.text((14, 55), "No known-angle FluCam TIFFs available", font=normal, fill="#182b39")
    for index, (row, frames) in enumerate(reviews):
        x, y = index % columns * cell_width + 12, index // columns * cell_height + 52
        frame = frames[frame_index]
        frame.thumbnail((252, 252), Image.Resampling.LANCZOS)
        sheet.paste(frame, (x + (252 - frame.width) // 2, y))
        angles = format_setting_degrees(row["alpha_deg"], row["beta_deg"])
        draw.text((x, y + 256), f"{angles}  |  {row['acquisition_variant']}", font=normal, fill="#182b39")
        dimensions = f"{row['width']} x {row['height']}"
        draw.text((x, y + 275), f"{row['image_id'][:12]}  |  source {dimensions}", font=normal, fill="#536371")
    sheet.save(path)


def _collect(entries) -> tuple[list[dict], list]:
    rows, reviews = [], []
    ordered_entries = sorted(entries, key=lambda entry: (entry[0].casefold(), entry[0]))
    path_counts = Counter(relative.casefold() for relative, _ in ordered_entries)
    groups_by_image = defaultdict(set)
    for relative, read_bytes in ordered_entries:
        if path_counts[relative.casefold()] > 1:
            row = {"relative_path": relative, "role": "excluded", "issue": "duplicate relative path"}
            rows.append(row)
            continue
        row, frames = _inspect(relative, read_bytes)
        rows.append(row)
        if frames is not None:
            reviews.append((row, frames))
            groups_by_image[row["image_id"]].add(row["setting_group_id"])
    for row, _ in reviews:
        if len(groups_by_image[row["image_id"]]) > 1:
            row.update(role="excluded", setting_group_id="", issue="identical image has conflicting acquisition settings")
    reviews = [item for item in reviews if item[0]["role"] == "known_flucam"]
    reviews.sort(key=lambda item: (item[0]["alpha_deg"], item[0]["beta_deg"], item[0]["relative_path"]))
    return rows, reviews


def prepare(source: Path, out: Path, reference_path: Path | None = None) -> dict:
    source, out = source.resolve(), out.resolve()
    if source == out:
        raise ValueError("choose an output directory different from the input path")
    if source.is_dir():
        exclude_output = out.is_relative_to(source)
        entries = (
            (path.relative_to(source).as_posix(), path.read_bytes)
            for path in source.rglob("*")
            if path.is_file() and not (exclude_output and path.is_relative_to(out))
        )
        rows, reviews = _collect(entries)
    elif source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            entries = (
                (member.filename, partial(archive.read, member))
                for member in archive.infolist() if not member.is_dir()
            )
            rows, reviews = _collect(entries)
    else:
        raise ValueError(f"input is not a readable ZIP or directory: {source}")

    known = [row for row in rows if row["role"] == "known_flucam"]
    reference = load_reference(reference_path, known) if reference_path else None
    groups = Counter(row["setting_group_id"] for row in known)
    roles = Counter(row["role"] for row in rows)
    issues = [{"path": row["relative_path"], "reason": row["issue"]} for row in rows if "issue" in row]
    report = {
        "known_flucam_tiffs": len(known),
        "angle_groups": len(groups),
        "flucam_reference_jpegs": roles["visual_reference"],
        "haadf_tiffs": roles["alignment_context"],
        "unlabeled_flucam_tiffs": roles["unlabeled_flucam"],
        "known_flucam_dimensions": dict(Counter(f"{row['width']}x{row['height']}" for row in known)),
        "known_flucam_dtypes": dict(Counter(row["dtype"] for row in known)),
        "known_flucam_with_scale_bar": sum(bool(row["scale_bar_xyxy"]) for row in known),
        "repeated_groups": {group: count for group, count in groups.items() if count > 1},
        "expected_inventory": EXPECTED_INVENTORY,
        "issues": issues,
        "recorded_setting_units": "degrees",
        "reference": reference,
    }
    report["matches_expected_inventory"] = all(report[key] == count for key, count in EXPECTED_INVENTORY.items())

    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            labels = {field: f"{row[field]:+.2f}" for field in ("alpha_deg", "beta_deg") if row.get(field) is not None}
            writer.writerow({**row, **labels})
    (out / "data_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _save_montage(out / "full_frames.png", reviews, 0, "Full FluCam frames · gold line marks the canvas boundary")
    _save_montage(out / "center_crops.png", reviews, 1, "FluCam center crops · 256 x 256 source pixels")
    return report
