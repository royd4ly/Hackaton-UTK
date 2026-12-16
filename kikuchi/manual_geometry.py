"""Geometry for hand-traced band segments in original image pixels."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoleFit:
    point: np.ndarray
    residual_px: float
    condition: float
    outside_trace_count: int
    supported: bool


def pixel_point(value) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)) or np.any((point < 0) | (point > 511)):
        raise ValueError("expected an (x, y) point in the 512 x 512 canvas")
    return point


def segment(value) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("each trace needs two endpoints")
    endpoints = np.array([pixel_point(point) for point in value])
    if np.linalg.norm(endpoints[1] - endpoints[0]) < 4:
        raise ValueError("trace shorter than 4 pixels")
    return endpoints


def band_centerline(band: dict) -> np.ndarray:
    """Use a centerline trace or average two edges over their common span."""
    if ("centerline" in band) == ("edges" in band):
        raise ValueError("provide one centerline or two edges for each band")
    if "centerline" in band:
        return segment(band["centerline"])

    if len(band["edges"]) != 2:
        raise ValueError("edge tracing requires both band edges")
    edges = np.array([segment(edge) for edge in band["edges"]])
    directions = edges[:, 1] - edges[:, 0]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    agreement = directions[0] @ directions[1]
    if abs(agreement) < np.cos(np.deg2rad(15)):
        raise ValueError("edges differ in direction by more than 15 degrees")
    tangent = directions[0] + np.sign(agreement) * directions[1]
    tangent /= np.linalg.norm(tangent)
    projections = edges @ tangent
    start = projections.min(axis=1).max()
    stop = projections.max(axis=1).min()
    if stop - start < 4:
        raise ValueError("paired edges overlap by less than 4 pixels")
    offsets = (np.array([start, stop]) - projections[:, :1]) / (directions @ tangent)[:, None]
    return (edges[:, :1, :] + offsets[:, :, None] * directions[:, None, :]).mean(axis=0)


def intersect_bands(lines: np.ndarray, weights: np.ndarray, max_condition: float = 12) -> PoleFit:
    """Minimize weighted squared perpendicular distance to the traced lines."""
    if len(lines) < 2:
        raise ValueError("at least two independent bands are required")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("band weights must be positive and finite")

    directions = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(directions, axis=1)
    tangents = directions / lengths[:, None]
    normals = tangents[:, ::-1] * [-1, 1]
    offsets = np.sum(normals * lines[:, 0], axis=1)
    scales = np.sqrt(weights / weights.max())
    design = normals * scales[:, None]
    singular = np.linalg.svd(design, compute_uv=False)
    if singular[-1] == 0 or singular[0] / singular[-1] > max_condition:
        raise ValueError("near-parallel or poorly conditioned bands")

    point = np.linalg.lstsq(design, offsets * scales, rcond=None)[0]
    distances = normals @ point - offsets
    trace_position = np.sum((point - lines[:, 0]) * tangents, axis=1) / lengths
    within_canvas = np.all((point >= 0) & (point <= 511))
    within_extension = np.all((trace_position >= -1) & (trace_position <= 2))
    return PoleFit(
        point, float(np.sqrt(np.average(distances**2, weights=scales**2))),
        float(singular[0] / singular[-1]), int(np.count_nonzero((trace_position < 0) | (trace_position > 1))),
        bool(within_canvas and within_extension),
    )
