"""Pixel-only review ranking for the FluCam on-axis sweep."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi

from .band_detection import Detection, FluCamMask, detect_bands
from .images import flucam_geometry
from .manual_geometry import intersect_bands


DEFAULT_RADII = (1.2, 2.7)
DEFAULT_MODES = (5, 24)
MIN_RADIAL_COVERAGE = .75
MIN_FINE_CONTRAST = .003
NEAR_CENTER_RADII = .5
ANGULAR_SAMPLES = 360


@dataclass(frozen=True)
class Crossing:
    point: tuple[float, float]
    offset_px: float
    residual_px: float
    bands: tuple[int, int, int]


@dataclass(frozen=True)
class FrameEvidence:
    detection: Detection
    smoothed: np.ndarray
    nearest_crossing: Crossing | None
    nearest_supported: Crossing | None
    mask: FluCamMask = FluCamMask()


@dataclass(frozen=True)
class Annulus:
    energy: np.ndarray
    sampled_radii: int
    radial_coverage: float

    def odd_fraction(self, modes: tuple[int, int]) -> float | None:
        lo, hi = modes
        band = self.energy[lo:hi + 1]
        total = band.sum()
        if total <= 0:
            return None
        odd = np.arange(lo, hi + 1) % 2 == 1
        return float(band[odd].sum() / total)

    def contrast(self, modes: tuple[int, int]) -> float:
        lo, hi = modes
        # One-sided Parseval scaling, with neither DC nor Nyquist in this band.
        return float(np.sqrt(2 * self.energy[lo:hi + 1].sum()) / ANGULAR_SAMPLES)


@dataclass(frozen=True)
class FrameCandidate:
    odd_fraction: float | None
    contrast: float | None
    crossing_offset_px: float | None
    supported_near_center: bool
    reason: str


def _crossings(geometry: Detection) -> tuple[Crossing | None, Crossing | None]:
    nearest, supported = None, None
    if geometry.disk is None:
        return nearest, supported
    for selection in combinations(enumerate(geometry.bands, start=1), 3):
        indices, triplet = zip(*selection, strict=True)
        angles = np.array([band.normal_angle_deg for band in triplet])
        separation = np.abs(angles[:, None] - angles[None, :])
        acute = np.minimum(separation, 180 - separation)
        if acute[np.triu_indices(3, k=1)].min() < 15:
            continue
        lines = np.array([band.centerline for band in triplet])
        try:
            fit = intersect_bands(lines, np.ones(3))
        except ValueError:
            continue
        if fit.residual_px > 2:
            continue
        offset = float(np.linalg.norm(fit.point - geometry.disk.center))
        current = Crossing(tuple(fit.point.tolist()), offset, fit.residual_px, indices)
        if nearest is None or offset < nearest.offset_px:
            nearest = current
        if fit.supported and (supported is None or offset < supported.offset_px):
            supported = current
    return nearest, supported


def characterize_frame(pixels: np.ndarray, *, mask: FluCamMask = FluCamMask()) -> FrameEvidence:
    detection = detect_bands(pixels, mask=mask)
    raw = flucam_geometry(pixels).canvas.crop(pixels).astype(np.float32)
    low, high = np.percentile(raw, [1, 99.97])
    scaled = np.clip((raw - low) / max(1, high - low), 0, 1)
    display = np.arcsinh(7 * scaled) / np.arcsinh(7)
    closest, supported = _crossings(detection)
    return FrameEvidence(detection, ndi.gaussian_filter(display, 1.3), closest, supported, mask)


def sample_annulus(frame: FrameEvidence, radial_range: tuple[float, float] = DEFAULT_RADII,
                   center_shift: tuple[float, float] = (0, 0), *, absolute_pixels: bool = False
                   ) -> tuple[np.ndarray, float] | None:
    """Sample the visible annulus with a consistent angular grid."""
    disk = frame.detection.disk
    if disk is None:
        return None
    low, high = radial_range
    if absolute_pixels:
        radii = np.linspace(low, high, 34)
    else:
        radii = np.linspace(max(disk.core_exclusion_px, low * disk.radius_px), high * disk.radius_px, 34)
    center_margin = np.hypot(*center_shift)
    valid = (radii >= disk.core_exclusion_px + center_margin) & (radii <= frame.mask.outer_radius_px - center_margin)
    if disk.cutoff_radius_px is not None:
        valid &= radii < disk.cutoff_radius_px - frame.mask.cutoff_margin_px - center_margin
    fraction = float(valid.mean())
    radii = radii[valid]
    if radii.size == 0:
        return None
    x, y = np.array(disk.center) + center_shift
    angles = np.linspace(0, 2 * np.pi, ANGULAR_SAMPLES, endpoint=False)
    ring = ndi.map_coordinates(frame.smoothed, [y + radii[:, None] * np.sin(angles),
                                                 x + radii[:, None] * np.cos(angles)], order=1)
    return ring, fraction


def annulus_evidence(frame: FrameEvidence, radial_range: tuple[float, float] = DEFAULT_RADII,
                     center_shift: tuple[float, float] = (0, 0), *, absolute_pixels: bool = False) -> Annulus | None:
    """Measure angular power after removing each ring's mean intensity."""
    sampled = sample_annulus(frame, radial_range, center_shift, absolute_pixels=absolute_pixels)
    if sampled is None:
        return None
    ring, fraction = sampled
    angular = np.fft.rfft(ring - ring.mean(axis=1, keepdims=True), axis=1)
    return Annulus(np.mean(np.abs(angular)**2, axis=0), len(ring), fraction)


def review_candidate(frame: FrameEvidence, radial_range: tuple[float, float] = DEFAULT_RADII,
                     modes: tuple[int, int] = DEFAULT_MODES,
                     center_shift: tuple[float, float] = (0, 0)) -> FrameCandidate:
    """Rank useful review candidates while preserving the extrapolation flag."""
    disk = frame.detection.disk
    if disk is None:
        return FrameCandidate(None, None, None, False, "disk_unavailable")
    center = np.array(disk.center) + center_shift
    limits = NEAR_CENTER_RADII * disk.radius_px
    nearest = frame.nearest_crossing
    supported = frame.nearest_supported
    offset = float(np.linalg.norm(center - nearest.point)) if nearest else None
    supported_near = bool(supported and np.linalg.norm(center - supported.point) <= limits)
    annulus = annulus_evidence(frame, radial_range, center_shift)
    if annulus is None or annulus.radial_coverage < MIN_RADIAL_COVERAGE:
        return FrameCandidate(None, None, offset, supported_near, "insufficient_off_core_coverage")
    sharpness = annulus.contrast(modes)
    odd = annulus.odd_fraction(modes)
    if odd is None or sharpness < MIN_FINE_CONTRAST:
        return FrameCandidate(None, sharpness, offset, supported_near, "weak_fine_contrast")
    if offset is None or offset > limits:
        return FrameCandidate(odd, sharpness, offset, supported_near, "no_near_center_triplet")
    reason = "review_only" if supported_near else "extrapolated_crossing"
    return FrameCandidate(odd, sharpness, offset, supported_near, reason)


def rank_for_review(candidates: dict[str, FrameCandidate]) -> list[str]:
    """Order the frames with enough evidence for on-axis review."""
    eligible = [key for key, value in candidates.items() if value.reason in {"review_only", "extrapolated_crossing"}]
    return sorted(eligible, key=lambda key: (-candidates[key].odd_fraction, candidates[key].crossing_offset_px, key))
