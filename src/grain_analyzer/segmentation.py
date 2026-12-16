"""Grain instance segmentation with FastSAM (automatic mask generation, no training)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np

class Segmenter(Protocol):
    def segment(self, image_rgb: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Return [(bool mask HxW, quality score)] for every candidate region."""


def select_grain_masks(candidates: list[tuple[np.ndarray, float]], *, min_area_px: int,
                       max_area_frac: float, exclude: np.ndarray | None = None,
                       max_overlap: float = 0.5) -> list[np.ndarray]:
    """Turn raw SAM candidates into a clean, non-duplicated set of grain masks.

    SAM returns nested/overlapping masks (grain, part of grain, grain+neighbour).
    Keep the best-scoring ones greedily and drop any mask that overlaps an already
    accepted one by more than ``max_overlap`` of its own area.
    """
    h, w = candidates[0][0].shape if candidates else (0, 0)
    max_area = max_area_frac * h * w
    taken = np.zeros((h, w), bool)
    kept: list[np.ndarray] = []
    for mask, _ in sorted(candidates, key=lambda c: -c[1]):
        area = int(mask.sum())
        if area < min_area_px or area > max_area:
            continue
        if exclude is not None and (mask & exclude).sum() > 0.2 * area:
            continue
        if (mask & taken).sum() > max_overlap * area:
            continue
        kept.append(mask)
        taken |= mask
    return kept


# ----------------------------------------------------------------------------- alternatives
def weights_dir() -> str:
    d = os.environ.get("GRAIN_WEIGHTS_DIR") or os.path.join(os.path.expanduser("~"), ".cache",
                                                              "grain_analyzer", "weights")
    os.makedirs(d, exist_ok=True)
    return d


def _fit_masks(masks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize (N, h, w) bool masks to the image shape if they differ."""
    if masks.shape[1:] == tuple(shape):
        return masks
    import cv2

    return np.stack([cv2.resize(m.astype(np.uint8), (shape[1], shape[0]),
                                interpolation=cv2.INTER_NEAREST) for m in masks]).astype(bool)


class UltralyticsSegmenter:
    """FastSAM (or any ultralytics SAM family) through the ``ultralytics`` package. Weights are
    fetched from the project's GitHub releases into ``weights_dir()`` on first use."""

    def __init__(self, weights: str, family: str = "sam", device: str | None = None,
                 imgsz: int = 1024, conf: float = 0.2, iou: float = 0.7, max_det: int = 2000):
        self.weights, self.family, self.device = weights, family, device
        self.imgsz, self.conf, self.iou, self.max_det = imgsz, conf, iou, max_det
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import SAM, FastSAM
            from ultralytics.utils.downloads import attempt_download_asset

            path = os.path.join(weights_dir(), self.weights)
            if not os.path.exists(path):
                attempt_download_asset(path)
            self._model = (FastSAM if self.family == "fastsam" else SAM)(path)
        return self._model

    def segment(self, image_rgb: np.ndarray) -> list[tuple[np.ndarray, float]]:
        from .device import pick_device

        model = self._load()
        kw = dict(verbose=False, device=self.device or pick_device())
        if self.family == "fastsam":
            # max_det: ultralytics keeps only the 300 best detections per image by default, which
            # silently drops the small stones in a dense pile (observed: 300 -> 513 masks per tile)
            kw.update(imgsz=self.imgsz, conf=self.conf, iou=self.iou, retina_masks=True,
                      max_det=self.max_det)
        r = model(np.ascontiguousarray(image_rgb[..., ::-1]), **kw)[0]     # ultralytics expects BGR
        if r.masks is None:
            return []
        # no copy when the tensor is already bool on the CPU: hundreds of tile-sized masks add up
        masks = _fit_masks(r.masks.data.cpu().numpy().astype(bool, copy=False), image_rgb.shape[:2])
        conf = (r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(masks)))
        return [(m, float(c)) for m, c in zip(masks, conf)]


@dataclass(frozen=True)
class SegmenterSpec:
    label: str
    ref: str                # weights file name
    tile: int = 640         # tile size [px]
    max_tiles: int = 30     # tile budget on a small host


# FastSAM is ~30x faster per tile than SAM. A smaller tile (upscaled to its 1024 input) shows small
# stones larger and keeps the per-tile mask memory low -> small tiles, big budget.
SEGMENTER = SegmenterSpec("FastSAM", "FastSAM-s.pt")


def make_segmenter() -> Segmenter:
    return UltralyticsSegmenter(SEGMENTER.ref, "fastsam")
