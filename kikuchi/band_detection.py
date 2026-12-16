"""Exploratory FluCam line proposals from pixels alone."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .images import Box, flucam_geometry


ANGLES_DEG = np.arange(0, 180, 2)
HALF_WIDTHS = (2, 3, 4, 5, 7, 9)
MAX_BANDS = 8
MAX_OUTER_RADIUS_PX = 108


@dataclass(frozen=True)
class FluCamMask:
    core_margin_px: float = 4
    cutoff_margin_px: float = 4
    outer_radius_px: float = MAX_OUTER_RADIUS_PX

    def __post_init__(self) -> None:
        if not (0 <= self.core_margin_px and 0 <= self.cutoff_margin_px
                and 0 < self.outer_radius_px <= MAX_OUTER_RADIUS_PX):
            raise ValueError("invalid margins or radius for the FluCam detector search area")


@dataclass(frozen=True)
class Disk:
    center: tuple[float, float]
    radius_px: float
    core_exclusion_px: float
    cutoff_radius_px: float | None
    cutoff_contrast: float | None


@dataclass(frozen=True)
class Band:
    centerline: tuple[tuple[float, float], tuple[float, float]]
    width_px: float
    normal_angle_deg: float
    polarity: str
    length_px: float
    paired_support: float
    score: float


@dataclass(frozen=True)
class Detection:
    status: str
    reason: str
    review_crop: Box
    disk: Disk | None
    bands: tuple[Band, ...] = ()
    edge_threshold: float | None = None


def _cutoff(image: np.ndarray, cy: float, cx: float, radius: float) -> tuple[float | None, float | None]:
    radii = np.arange(np.ceil(max(radius * 1.43, radius + 12)), min(82, radius * 2.4))
    if len(radii) < 8:
        return None, None
    ray = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    sin, cos = np.sin(ray), np.cos(ray)

    def sample(distances):
        return ndi.map_coordinates(image, [cy + distances[:, None] * sin, cx + distances[:, None] * cos], order=1)

    drop = sample(radii - 3) - sample(radii + 3)
    # A sector with bright bands should not be sufficient evidence of a circular rim.
    scores = np.quantile(drop, 0.30, axis=1)
    peak = int(scores.argmax())
    strength = float(scores[peak])
    if strength >= 0.068 and strength - np.median(scores) >= 0.055:
        return float(radii[peak]), strength
    return None, None


def _find_disk(raw: np.ndarray, display: np.ndarray, low: float, high: float, crop: Box,
               core_margin_px: float) -> Disk | None:
    smoothed = ndi.gaussian_filter(raw, 2)
    threshold = low + 0.44 * (high - low)
    regions, _ = ndi.label(smoothed >= threshold)
    peak = np.unravel_index(smoothed.argmax(), smoothed.shape)
    if not regions[peak]:
        return None
    y, x = np.nonzero(regions == regions[peak])
    radius = float(np.sqrt(len(x) / np.pi))
    cy, cx = y.mean(), x.mean()
    if not (12 <= radius <= 65 and 64 <= cx <= 191 and 64 <= cy <= 191):
        return None
    if np.hypot(np.ptp(x), np.ptp(y)) > 4 * radius:
        return None
    rim, strength = _cutoff(display, cy, cx, radius)
    return Disk(crop.to_original(float(cx), float(cy)), radius, radius + core_margin_px, rim, strength)


def _hough_peaks(detail: np.ndarray, usable: np.ndarray, x: np.ndarray, y: np.ndarray) -> list:
    derivatives = [ndi.gaussian_filter(detail, 1.8, order=order)[usable] for order in ((0, 2), (1, 1), (2, 0))]
    xx, xy, yy = derivatives
    x, y = x[usable], y[usable]
    max_rho = 120
    votes = []
    for theta in np.deg2rad(ANGLES_DEG):
        cos, sin = np.cos(theta), np.sin(theta)
        across = xx * cos**2 + 2 * xy * cos * sin + yy * sin**2
        along = xx * sin**2 - 2 * xy * cos * sin + yy * cos**2
        weight = np.maximum(np.abs(across) - 0.8 * np.abs(along), 0)
        bins = np.rint(x * cos + y * sin).astype(int) + max_rho
        votes.append(np.bincount(bins, weights=weight, minlength=2 * max_rho + 1))
    accumulator = ndi.gaussian_filter(np.array(votes), (0.8, 1.25))
    peaks = (accumulator == ndi.maximum_filter(accumulator, size=(5, 7))) & (accumulator > accumulator.max() * .075)
    positions = np.argwhere(peaks)
    ordered = sorted(positions, key=lambda pos: -accumulator[tuple(pos)])[:96]
    return [(float(ANGLES_DEG[i]), float(j - max_rho)) for i, j in ordered]


def _intervals(mask: np.ndarray):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(boundaries[::2], boundaries[1::2], strict=True)


def _score_line(display: np.ndarray, usable: np.ndarray, origin: np.ndarray, theta: float,
                rho: float, threshold: float, crop: Box) -> Band | None:
    angle = np.deg2rad(theta)
    normal = np.array([np.cos(angle), np.sin(angle)])
    tangent = np.array([-normal[1], normal[0]])
    along = np.arange(-110, 111, dtype=float)
    profile_origin = 14
    across = np.arange(-profile_origin, profile_origin + 1, dtype=float)
    samples = origin[:, None, None] + normal[:, None, None] * (rho + across[:, None]) + tangent[:, None, None] * along
    coordinates = samples[::-1]
    # Require the paired contrast in the smoothed image itself, where background
    # subtraction cannot manufacture a dark line alongside a bright streak.
    profiles = ndi.map_coordinates(display, coordinates, order=1)
    valid = ndi.map_coordinates(usable, coordinates, order=0)
    best = None

    for shift in (-3, 0, 3):
        mid = profile_origin + shift
        for width in HALF_WIDTHS:
            left, right = profiles[mid - width - 2], profiles[mid + width + 2]
            left_edge = profiles[mid - width + 1] - left
            right_edge = profiles[mid + width - 1] - right
            middle = 0.8 * (profiles[mid] - (left + right) / 2)
            support_region = valid[mid - width - 2: mid + width + 3].all(axis=0)
            for polarity, sign in (("bright", 1), ("dark", -1)):
                paired = np.minimum(np.minimum(sign * left_edge, sign * right_edge), sign * middle)
                signal = np.where(support_region, np.maximum(paired, 0), 0)
                active = ndi.uniform_filter1d(signal, 5) > threshold
                active = ndi.binary_closing(active, structure=np.ones(5)) & support_region
                for start, end in _intervals(active):
                    length = end - start
                    if length < 16:
                        continue
                    support = np.mean(paired[start:end] > threshold)
                    if support < .60:
                        continue
                    score = float(signal[start:end].mean() * np.sqrt(length) * support)
                    if best is not None and score <= best.score:
                        continue
                    points = origin + (rho + shift) * normal + along[[start, end - 1], None] * tangent
                    best = Band(tuple(crop.to_original(float(x), float(y)) for x, y in points), float(2 * width),
                                theta % 180, polarity, float(length - 1), float(support), score)
    return best


def _duplicate(first: Band, second: Band) -> bool:
    angular_distance = abs(first.normal_angle_deg - second.normal_angle_deg)
    first_points, second_points = np.array(first.centerline), np.array(second.centerline)
    tangent = (first_points[1] - first_points[0]) / first.length_px
    normal = np.array([tangent[1], -tangent[0]])
    if min(angular_distance, 180 - angular_distance) > 8:
        if first.length_px < 1.4 * second.length_px:
            return False
        samples = np.linspace(second_points[0], second_points[1], 15) - first_points[0]
        along, across = samples @ tangent, samples @ normal
        footprint = max(3, .72 * max(first.width_px, second.width_px))
        overlap = (along >= 0) & (along <= first.length_px) & (np.abs(across) <= footprint)
        return bool(np.mean(overlap) >= .85)
    separation = abs((first_points.mean(axis=0) - second_points.mean(axis=0)) @ normal)
    if separation > max(4, min(first.width_px, second.width_px) * .65):
        return False
    a, b = np.sort(first_points @ tangent), np.sort(second_points @ tangent)
    return min(a[1], b[1]) - max(a[0], b[0]) >= .35 * min(np.ptp(a), np.ptp(b))


def detect_bands(pixels: np.ndarray, *, mask: FluCamMask = FluCamMask()) -> Detection:
    """Return unindexed candidates, with line endpoints in original TIFF coordinates."""
    if pixels.ndim != 2 or pixels.dtype.kind != "u" or pixels.dtype.itemsize != 2:
        raise ValueError("expected raw 2-D unsigned 16-bit FluCam pixels")
    geometry = flucam_geometry(pixels)
    crop = geometry.center_crop
    raw = crop.crop(pixels).astype(np.float32)
    low, high = np.percentile(geometry.canvas.crop(pixels), [1, 99.97])
    if high - low < 1:
        return Detection("no_bands", "insufficient_contrast", crop, None)
    stretch = np.arcsinh(7 * np.clip((raw - low) / (high - low), 0, 1)) / np.arcsinh(7)
    display = ndi.gaussian_filter(stretch, 1.3)
    disk = _find_disk(raw, display, float(low), float(high), crop, mask.core_margin_px)
    if disk is None:
        return Detection("no_bands", "disk_geometry_unavailable", crop, None)
    origin = np.array(disk.center) - [crop.x0, crop.y0]
    y, x = np.indices(raw.shape) - origin[::-1, None, None]
    radius = np.hypot(x, y)
    outer = mask.outer_radius_px
    if disk.cutoff_radius_px is not None:
        outer = min(outer, disk.cutoff_radius_px - mask.cutoff_margin_px)
    usable = (radius >= disk.core_exclusion_px) & (radius <= outer)
    if not usable.any():
        return Detection("no_bands", "mask_leaves_no_search_area", crop, disk)
    detail = display - ndi.gaussian_filter(stretch, 9)
    background = detail[radius >= MAX_OUTER_RADIUS_PX]
    noise = float(np.quantile(np.abs(background - np.median(background)), .90))
    threshold = max(.012, 3 * noise)

    proposed = []
    for theta, rho in _hough_peaks(detail, usable, x, y):
        candidate = _score_line(display, usable, origin, theta, rho, threshold, crop)
        if candidate is not None:
            proposed.append(candidate)
    accepted = []
    for candidate in sorted(proposed, key=lambda band: -band.score):
        if any(_duplicate(candidate, current) for current in accepted):
            continue
        # Refine the local segment at one-degree offsets around the Hough direction.
        midpoint = np.mean(candidate.centerline, axis=0) - np.array(disk.center)
        alternatives = [candidate]
        for theta in (candidate.normal_angle_deg - 1, candidate.normal_angle_deg + 1):
            angle = np.deg2rad(theta)
            rho = midpoint @ [np.cos(angle), np.sin(angle)]
            refined = _score_line(display, usable, origin, theta, rho, threshold, crop)
            if refined is not None and _duplicate(candidate, refined):
                alternatives.append(refined)
        best = max(alternatives, key=lambda band: band.score)
        if not any(_duplicate(best, current) for current in accepted):
            accepted.append(best)
        if len(accepted) == MAX_BANDS:
            break
    accepted.sort(key=lambda band: -band.score)
    if not accepted:
        return Detection("no_bands", "no_supported_paired_edges", crop, disk, edge_threshold=threshold)
    return Detection("unindexed_candidates", "family_assignment_unverified", crop, disk, tuple(accepted), threshold)
