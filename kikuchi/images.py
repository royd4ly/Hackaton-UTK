"""Load TIFF pixels and describe FluCam geometry without holder labels."""

from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
from PIL import Image
import tifffile


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    def crop(self, pixels: np.ndarray) -> np.ndarray:
        return pixels[self.y0:self.y1, self.x0:self.x1]

    def to_original(self, x: float, y: float) -> tuple[float, float]:
        return (x + self.x0, y + self.y0)


@dataclass(frozen=True)
class FluCamGeometry:
    canvas: Box
    center_crop: Box
    excluded_footer: Box | None
    scale_bar: Box | None


def read_flucam(stream: BinaryIO) -> np.ndarray:
    """Return the raw grayscale TIFF pixels, with no normalization or label input."""
    with tifffile.TiffFile(stream) as tiff:
        if len(tiff.pages) != 1:
            raise ValueError("expected a single TIFF page")
        pixels = tiff.pages[0].asarray()
    if pixels.ndim != 2 or pixels.dtype.kind != "u" or pixels.dtype.itemsize != 2:
        raise ValueError(f"expected a 2-D unsigned 16-bit TIFF, got {pixels.shape} {pixels.dtype}")
    return pixels


def flucam_geometry(pixels: np.ndarray) -> FluCamGeometry:
    """Use the verified export geometry for this dataset and reject other sizes."""
    if pixels.shape not in {(512, 512), (533, 512)}:
        raise ValueError(f"unsupported FluCam export shape {pixels.shape}")

    footer = None
    scale_bar = None
    if pixels.shape[0] == 533:
        footer = Box(0, 512, 512, 533)
        mark_y, mark_x = np.nonzero(footer.crop(pixels))
        if mark_x.size:
            scale_bar = Box(
                int(mark_x.min()), int(mark_y.min()) + footer.y0,
                int(mark_x.max()) + 1, int(mark_y.max()) + 1 + footer.y0,
            )

    return FluCamGeometry(Box(0, 0, 512, 512), Box(128, 128, 384, 384), footer, scale_bar)


def flucam_display(pixels: np.ndarray, canvas: Box, strength: float = 25, upper: float = 99.9) -> Image.Image:
    """Create an 8-bit preview with display-stretch levels measured on the canvas."""
    low, high = np.percentile(canvas.crop(pixels), [1, upper])
    scaled = np.clip((pixels.astype(np.float32) - low) / max(1, high - low), 0, 1)
    display = np.rint(np.arcsinh(strength * scaled) / np.arcsinh(strength) * 255).astype(np.uint8)
    return Image.fromarray(display)
