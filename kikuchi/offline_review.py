"""Rank FluCam frames for on-axis review and export evidence overlays."""

import csv
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict
from html import escape
from io import BytesIO
from pathlib import Path
from string import Template
from textwrap import fill
from zipfile import BadZipFile, ZipFile, is_zipfile

from PIL import Image, ImageDraw, ImageFont

from .band_detection import FluCamMask
from .detection_review import detection_preview, draw_detection, read_flucam_manifest, select_tiff_sources
from .frame_selection import (
    DEFAULT_MODES, DEFAULT_RADII, MIN_FINE_CONTRAST, MIN_RADIAL_COVERAGE, NEAR_CENTER_RADII,
    characterize_frame, rank_for_review, review_candidate,
)
from .images import read_flucam
from .reference import format_setting_degrees, load_reference


REASONS = {
    "disk_unavailable": "Bright disk could not be located.",
    "insufficient_contrast": "Too little contrast to locate the bright disk.",
    "insufficient_off_core_coverage": "Too little usable area between the core mask and cutoff.",
    "weak_fine_contrast": "Fine angular contrast is too weak for ranking.",
    "no_near_center_triplet": "No three separated bands form a crossing close to the disk center.",
    "extrapolated_crossing": "The near-center crossing depends on extending the visible band segments.",
    "review_only": "The crossing passes the trace-support check. Band indexing is still unverified.",
}


def _frame_summary(result, candidate) -> dict:
    reason = candidate.reason
    if reason == "disk_unavailable" and result.detection.reason == "insufficient_contrast":
        reason = "insufficient_contrast"
    detection = result.detection
    nearest = result.nearest_crossing
    supported = result.nearest_supported
    return {
        "review_reason": reason, "review_description": REASONS[reason],
        "odd_fraction": candidate.odd_fraction, "fine_contrast_rms": candidate.contrast,
        "crossing_offset_px": candidate.crossing_offset_px,
        "near_center_trace_support": candidate.supported_near_center,
        "nearest_crossing": asdict(nearest) if nearest else None,
        "nearest_supported_crossing": asdict(supported) if supported else None,
        "band_count": len(detection.bands), "disk": asdict(detection.disk) if detection.disk else None,
        "bands": [asdict(band) for band in detection.bands],
    }


def _save_overlay(path: Path, preview: Image.Image, row: dict) -> None:
    image = Image.new("RGB", (432, 484), "#101c27")
    draw = ImageDraw.Draw(image)
    title = f"Review rank {row['review_rank']}" if row["review_rank"] else "Abstained from ranking"
    green, gold, white = "#63e2b6", "#ffbe6e", "#edf2f5"
    draw.text((16, 10), title, fill=green if row["review_rank"] else gold, font=ImageFont.load_default(size=21))
    draw.text((16, 38), f"FluCam {row['image_id'][:12]}", fill=white, font=ImageFont.load_default(size=14))
    image.paste(preview.resize((352, 352), Image.Resampling.BILINEAR), (40, 63))
    draw.multiline_text((16, 428), fill(row["review_description"], 57), fill=white,
                        font=ImageFont.load_default(size=13), spacing=2)
    draw.text((16, 463), "Green bands  /  blue core  /  violet cutoff", fill="#a9bed0",
              font=ImageFont.load_default(size=12))
    image.save(path)


def _preview(pixels, result, candidate):
    detection = result.detection
    overlay = draw_detection(detection_preview(pixels, detection), detection)
    if candidate.reason in {"extrapolated_crossing", "review_only"}:
        crossing = result.nearest_supported if candidate.supported_near_center else result.nearest_crossing
        crop = detection.review_crop
        x, y = (crossing.point[0] - crop.x0, crossing.point[1] - crop.y0)
        if 0 <= x < overlay.width and 0 <= y < overlay.height:
            draw = ImageDraw.Draw(overlay)
            draw.line((x - 4, y, x + 4, y), fill="#ffbe6e", width=2)
            draw.line((x, y - 4, x, y + 4), fill="#ffbe6e", width=2)
    return overlay


def _review_table(frames: list[dict]) -> str:
    rows = []
    for row in frames:
        alpha, beta = row["recorded_alpha_deg"], row["recorded_beta_deg"]
        recorded = format_setting_degrees(alpha, beta) if alpha is not None and beta is not None else "—"
        score, offset = row["odd_fraction"], row["crossing_offset_px"]
        fine = f"{score:.1%}" if score is not None else "—"
        crossing = f"{offset:.1f} px" if offset is not None else "—"
        image_id = escape(row["image_id"][:12])
        overlay = escape(row["overlay"], quote=True)
        reference = '<small class="reference">Acquisition reference</small>' if row["reference_image"] else ""
        rank = row["review_rank"] or "—"
        rows.append(f'<tr><td class="rank">{rank}</td><td><a href="{overlay}">{image_id}</a>{reference}'
                    f'</td><td>{recorded}</td>'
                    f'<td>{fine}</td><td>{crossing}</td><td>{escape(row["review_description"])}</td></tr>')
    return "\n".join(rows) or '<tr><td colspan="6">No readable FluCam frames in this run.</td></tr>'


def _report_html(report: dict) -> str:
    frames = report["frames"]
    reference_section = ""
    if target := report["reference"]:
        setting = format_setting_degrees(target["alpha_deg"], target["beta_deg"])
        reference_section = ('<section class="panel"><h2>Acquisition reference</h2>'
                             f'<p>Recorded α, β · {setting}</p><p>{escape(target["evidence"])}</p></section>')
    ranked = [row for row in frames if row["review_rank"]]
    abstained = [row for row in frames if not row["review_rank"]]
    cutoff = next((row for row in abstained if row["reference_image"]), None)
    examples = ranked[:1] + ([cutoff] if cutoff else abstained[:1])
    example_items = []
    for row in examples:
        href = escape(row["overlay"], quote=True)
        label = f"Rank {row['review_rank']} for review" if row["review_rank"] else "Abstained from ranking"
        image_id = escape(row["image_id"][:12])
        example_items.append(f'<a href="{href}"><img src="{href}" alt="{label}, frame {image_id}" width="432" height="484"></a>')
    examples_html = '<section class="examples" aria-label="Overlay examples">' + "".join(example_items) + '</section>' if example_items else ""
    issues = "".join(f'<li>{escape(item["relative_path"])} · {escape(item["description"])}</li>' for item in report["issues"])
    issue_section = '<section><h2>Input issues</h2><ul>' + issues + '</ul></section>' if issues else ""
    template = Template(Path(__file__).with_name("offline_review.html").read_text(encoding="utf-8"))
    return template.substitute(
        count=len(frames), ranked_count=len(ranked), abstained_count=len(abstained),
        reference=reference_section,
        examples=examples_html, frame_rows=_review_table(frames), issues=issue_section,
    )


def run_review(source: Path, manifest: Path | None, reference_path: Path | None, out: Path) -> dict:
    source = source.resolve()
    if not source.exists():
        raise ValueError(f"input path does not exist: {source}")
    rows = read_flucam_manifest(manifest) if manifest else None

    records, visuals, candidates, issues = {}, {}, {}, []
    with ExitStack() as resources:
        archive = resources.enter_context(ZipFile(source)) if source.is_file() and is_zipfile(source) else None
        for relative, expected_id, read in select_tiff_sources(source, rows, archive):
            try:
                data = read()
                image_id = hashlib.sha256(data).hexdigest()[:20]
                if expected_id is not None and image_id != expected_id:
                    raise ValueError("TIFF does not match the manifest fingerprint")
                if image_id in records:
                    issues.append({"relative_path": relative, "reason": "duplicate_bytes",
                                   "description": "This TIFF matches another input by content ID."})
                    continue
                pixels = read_flucam(BytesIO(data))
                result = characterize_frame(pixels)
            except (OSError, ValueError, RuntimeError, KeyError, BadZipFile) as error:
                issues.append({"relative_path": relative, "reason": "input_rejected", "description": str(error)})
                continue
            candidate = review_candidate(result)
            candidates[image_id] = candidate
            visuals[image_id] = _preview(pixels, result, candidate)
            records[image_id] = {"image_id": image_id, "relative_path": relative, "overlay": f"overlays/{image_id}.png",
                                 **_frame_summary(result, candidate)}

    # Recorded settings and confirmation are attached after scoring the images.
    order = rank_for_review(candidates)
    reference = load_reference(reference_path, rows) if reference_path else None
    reference_ids = set(reference["reference_image_ids"]) if reference else set()
    recorded = {
        row["image_id"]: (float(row["alpha_deg"]), float(row["beta_deg"]))
        for row in rows or [] if row["alpha_deg"] and row["beta_deg"]
    }
    ranks = {key: rank for rank, key in enumerate(order, start=1)}
    frames = []
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    for key in order + [key for key in records if key not in ranks]:
        record = records[key]
        alpha, beta = recorded.get(key, (None, None))
        record.update(review_rank=ranks.get(key), review_status="ranked_for_review" if key in ranks else "abstained",
                      recorded_alpha_deg=alpha, recorded_beta_deg=beta, reference_image=key in reference_ids)
        _save_overlay(out / record["overlay"], visuals[key], record)
        frames.append(record)

    report = {
        "schema_version": 2, "mode": "on_axis_image_review", "recorded_setting_units": "degrees",
        "frames_processed": len(frames), "ranked_frames": len(order), "abstained_frames": len(frames) - len(order),
        "reference": reference,
        "selector": {"version": 1, "mask": asdict(FluCamMask()), "annulus_disk_radii": DEFAULT_RADII,
                     "harmonic_modes": DEFAULT_MODES, "minimum_radial_coverage": MIN_RADIAL_COVERAGE,
                     "minimum_fine_contrast": MIN_FINE_CONTRAST, "near_center_limit_disk_radii": NEAR_CENTER_RADII},
        "frames": frames, "issues": issues,
    }
    fields = ("review_rank", "image_id", "relative_path", "recorded_alpha_deg", "recorded_beta_deg", "reference_image",
              "review_status", "review_reason", "review_description", "odd_fraction", "fine_contrast_rms",
              "crossing_offset_px", "near_center_trace_support", "band_count", "overlay")
    with (out / "ranked_frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in frames:
            labels = {field: f"{row[field]:+.2f}" for field in ("recorded_alpha_deg", "recorded_beta_deg")
                      if row[field] is not None}
            writer.writerow({**row, **labels})
    (out / "review.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "review.html").write_text(_report_html(report), encoding="utf-8")
    return report
