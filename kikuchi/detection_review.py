"""Run exploratory detection and make review overlays for FluCam TIFFs."""

import csv
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile, is_zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .band_detection import Detection, detect_bands
from .images import flucam_display, flucam_geometry, read_flucam
from .manual_geometry import band_centerline
from .reference import format_setting_degrees


TIFF = {".tif", ".tiff"}
INK = "#eaf2f6"
MINT = "#5af5b8"
GOLD = "#ffc16e"
BLUE = "#79c5ff"
PURPLE = "#dda4ff"
BACKGROUND = "#101c27"


def read_flucam_manifest(manifest: Path) -> list[dict]:
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["role"] in {"known_flucam", "unlabeled_flucam"}]


def select_tiff_sources(source: Path, rows: list[dict] | None, archive: ZipFile | None):
    if rows is not None:
        if source.is_file() and archive is None:
            raise ValueError("use a manifest with a ZIP or extracted directory")
        entries = [(row["relative_path"], row["image_id"]) for row in rows]
    elif archive is not None:
        entries = [(member.filename, None) for member in archive.infolist()
                   if not member.is_dir() and PurePosixPath(member.filename).suffix.casefold() in TIFF]
    elif source.is_dir():
        entries = [(path.relative_to(source).as_posix(), None) for path in source.rglob("*")
                   if path.is_file() and path.suffix.casefold() in TIFF]
    elif source.is_file() and source.suffix.casefold() in TIFF:
        yield source.name, None, source.read_bytes
        return
    else:
        raise ValueError(f"expected a TIFF, ZIP, or extracted image directory: {source}")

    for relative, expected_id in sorted(entries):
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or "\\" in relative:
            raise ValueError(f"invalid input path: {relative}")
        if archive is not None:
            read = partial(archive.read, relative)
        else:
            local = (source / path).resolve()
            if not local.is_relative_to(source):
                raise ValueError(f"input path escapes the source directory: {relative}")
            read = local.read_bytes
        yield relative, expected_id, read


def _font(size: int):
    return ImageFont.load_default(size=size)


def _ring(draw, xy, radius, color, width=1):
    x, y = xy
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=width)


def detection_preview(pixels: np.ndarray, result: Detection) -> Image.Image:
    canvas = flucam_geometry(pixels).canvas
    crop = result.review_crop
    return flucam_display(pixels, canvas, strength=7, upper=99.97).crop((crop.x0, crop.y0, crop.x1, crop.y1))


def draw_detection(preview: Image.Image, result: Detection) -> Image.Image:
    overlay = preview.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    crop = result.review_crop
    offset = np.array([crop.x0, crop.y0])
    if result.disk is not None:
        center = np.array(result.disk.center) - offset
        _ring(draw, center, result.disk.core_exclusion_px, BLUE)
        _ring(draw, center, 2, BLUE)
        if result.disk.cutoff_radius_px is not None:
            _ring(draw, center, result.disk.cutoff_radius_px, PURPLE)
    for index, band in reversed(list(enumerate(result.bands, start=1))):
        points = np.array(band.centerline) - offset
        angle = np.deg2rad(band.normal_angle_deg)
        normal = np.array([np.cos(angle), np.sin(angle)])
        for side in (-1, 1):
            edge = points + side * normal * band.width_px / 2
            draw.line(tuple(map(tuple, edge)), fill="#388d76", width=1)
        draw.line(tuple(map(tuple, points)), fill=MINT, width=2)
        x, y = points[0]
        draw.text((x + 3, y + 2), str(index), font=_font(10), fill=MINT, stroke_width=1, stroke_fill="#101c27")
    return overlay


def _draw_manual(preview: Image.Image, result: Detection, annotation: dict) -> Image.Image:
    overlay = preview.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    offset = [result.review_crop.x0, result.review_crop.y0]
    for band in annotation.get("bands", []):
        line = band_centerline(band) - offset
        draw.line(tuple(map(tuple, line)), fill=GOLD, width=2)
    if annotation.get("disk_center") is not None:
        _ring(draw, np.array(annotation["disk_center"]) - offset, 3, "#ffffff")
    return overlay


def _caption(result: Detection) -> str:
    count = len(result.bands)
    return f"{count} unindexed {'candidate' if count == 1 else 'candidates'}" if count else result.reason.replace("_", " ")


def _side_by_side(preview: Image.Image, detected: Image.Image, result: Detection,
                  image_id: str, annotation: dict) -> Image.Image:
    manual = _draw_manual(preview, result, annotation)
    sheet = Image.new("RGB", (800, 482), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), f"FluCam {image_id[:12]}  /  {_caption(result)}", fill=INK, font=_font(19))
    left = "Manual traces" if annotation.get("bands") else "FluCam image"
    if annotation.get("bands"):
        left += f" ({annotation.get('status', 'unreviewed')})"
    draw.text((14, 43), left, fill=INK, font=_font(14))
    draw.text((410, 43), "Automatic proposals", fill=INK, font=_font(14))
    sheet.paste(manual.resize((376, 376), Image.Resampling.BILINEAR), (14, 66))
    sheet.paste(detected.resize((376, 376), Image.Resampling.BILINEAR), (410, 66))
    draw.text((14, 451), "Gold: manual trace  /  White: manual disk center", fill=GOLD, font=_font(13))
    draw.text((410, 451), "Green: candidate  /  Blue: core mask  /  Violet: cutoff", fill=MINT, font=_font(13))
    return sheet


def _montage(path: Path, title: str, frames: list, columns: int = 4) -> None:
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 274, 48 + max(1, rows) * 301), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 11), title, fill=INK, font=_font(21))
    for index, (label, detector, preview) in enumerate(frames):
        x, y = index % columns * 274 + 9, index // columns * 301 + 48
        sheet.paste(preview, (x, y))
        draw.text((x, y + 260), label, fill=INK, font=_font(13))
        draw.text((x, y + 278), _caption(detector), fill=MINT if detector.bands else GOLD, font=_font(12))
    sheet.save(path)


def _examples(frames: list) -> list:
    def strength(frame):
        return frame[1].bands[0].score

    def example(label, frame):
        return (f"{label}  /  {frame[0][:8]}", *frame[1:])

    clear = [frame for frame in frames if frame[1].bands and frame[1].disk.cutoff_radius_px is None]
    cutoff = [frame for frame in frames if frame[1].bands and frame[1].disk.cutoff_radius_px is not None]
    failed = [frame for frame in frames if not frame[1].bands]
    examples = []
    if clear:
        examples.append(example("Strong proposals", max(clear, key=strength)))
        if len(clear) > 1:
            examples.append(example("Weak proposals", min(clear, key=strength)))
    if cutoff:
        examples.append(example("Cutoff with proposals", max(cutoff, key=strength)))
    if failed:
        label = "Cutoff and abstention" if failed[0][1].disk and failed[0][1].disk.cutoff_radius_px is not None else "Detector abstains"
        examples.append(example(label, failed[0]))
    return examples


def run_detection(source: Path, manifest: Path | None, annotations: Path | None, out: Path) -> dict:
    source = source.resolve()
    if not source.exists():
        raise ValueError(f"input path does not exist: {source}")
    manual = json.loads(annotations.read_text(encoding="utf-8-sig"))["images"] if annotations else {}
    out.mkdir(parents=True, exist_ok=True)
    overlay_dir = out / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    frames, results, issues = [], [], []
    repeated = defaultdict(list)
    rows = read_flucam_manifest(manifest) if manifest else None
    by_path = {row["relative_path"]: row for row in rows or []}
    with ExitStack() as resources:
        archive = resources.enter_context(ZipFile(source)) if source.is_file() and is_zipfile(source) else None
        for relative, expected_id, read in select_tiff_sources(source, rows, archive):
            try:
                data = read()
                image_id = hashlib.sha256(data).hexdigest()[:20]
                if expected_id is not None and image_id != expected_id:
                    raise ValueError("TIFF does not match the manifest fingerprint")
                pixels = read_flucam(BytesIO(data))
                detection = detect_bands(pixels)
            except (OSError, ValueError, RuntimeError, KeyError, BadZipFile) as error:
                issues.append({"relative_path": relative, "reason": str(error)})
                continue

            preview = detection_preview(pixels, detection)
            overlay = draw_detection(preview, detection)
            annotation = manual.get(image_id, {})
            try:
                panel = _side_by_side(preview, overlay, detection, image_id, annotation)
            except (TypeError, ValueError) as error:
                issues.append({"relative_path": relative, "reason": f"manual overlay: {error}"})
                annotation = {}
                panel = _side_by_side(preview, overlay, detection, image_id, annotation)
            panel.save(overlay_dir / f"{image_id}.png")
            frame = (image_id[:12], detection, overlay)
            frames.append(frame)
            row = by_path.get(relative, {})
            if group := row.get("setting_group_id"):
                label = format_setting_degrees(float(row["alpha_deg"]), float(row["beta_deg"]))
                repeated[group].append((f"{label}  /  {image_id[:8]}", detection, overlay))
            results.append({"image_id": image_id, "relative_path": relative, **asdict(detection),
                            "pole_status": "family_assignment_unverified", "manual_status": annotation.get("status"),
                            "overlay": f"overlays/{image_id}.png"})

    if frames:
        _montage(out / "overview.png", "FluCam band proposals  /  exploratory", frames)
        examples = _examples(frames)
        _montage(out / "examples.png", "Candidate strength and cutoff examples", examples, columns=max(2, len(examples)))
    review_pairs = [frame for group in repeated.values() if len(group) > 1 for frame in group]
    if review_pairs:
        _montage(out / "repeated_views.png", "Matched repeat views  /  recorded settings", review_pairs, columns=2)
    report = {
        "analysis_status": "exploratory", "frames_processed": len(results),
        "frames_with_candidates": sum(bool(row["bands"]) for row in results),
        "frames_without_candidates": sum(not row["bands"] for row in results),
        "frames_with_cutoff": sum(bool(row["disk"] and row["disk"]["cutoff_radius_px"] is not None) for row in results),
        "verified_manual_frames": sum(row["manual_status"] == "verified" for row in results),
        "geometry_metrics_status": "pending indexed band correspondence", "issues": issues,
        "frames": results,
    }
    (out / "detections.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
