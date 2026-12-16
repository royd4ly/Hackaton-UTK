"""Read the independently recorded on-axis setting for a known acquisition."""

import json
from math import isfinite
from pathlib import Path


def format_setting_degrees(alpha: float, beta: float) -> str:
    return f"{alpha:+.2f}°, {beta:+.2f}°"


def load_reference(path: Path, known_rows: list[dict] | None = None) -> dict:
    reference = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(reference, dict) or reference.get("status") != "confirmed_from_acquisition":
        raise ValueError("reference must be confirmed from acquisition")
    settings = reference.get("alpha_deg"), reference.get("beta_deg")
    ids = reference.get("reference_image_ids")
    evidence = reference.get("evidence")
    if (reference.get("units") != "degrees" or any(type(value) not in (int, float) or not isfinite(value) for value in settings)
            or not isinstance(evidence, str) or not evidence.strip()
            or not isinstance(ids, list) or not ids or any(not isinstance(key, str) or not key for key in ids)):
        raise ValueError("reference requires degree settings, acquisition provenance, and reference image IDs")
    if known_rows is not None:
        matching_ids = {
            row["image_id"] for row in known_rows
            if row["alpha_deg"] not in (None, "") and row["beta_deg"] not in (None, "")
            and (float(row["alpha_deg"]), float(row["beta_deg"])) == settings
        }
        if not set(ids).issubset(matching_ids):
            raise ValueError("reference TIFF IDs and recorded settings do not match the acquisition manifest")
    return reference
