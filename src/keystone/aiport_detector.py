"""Apache-2.0 YOLOX ONNX object detector, motion gate, and Protect SmartDetect tracker."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .aiport_camera_clock import CLOCK_STEP_TOLERANCE_MS
from .aiport_motion import MATCH_GATE, Kinematics, box_geometry, min_cost_matching, prior_for
from .brand import USER_AGENT
from .color import (
    appearance_signature,
    appearance_similarity,
    classify_person_color,
    classify_vehicle_color,
)
from .config import AccelerationConfig
from .face import DetectedFace, crop_square_jpeg
from .lpr import PlateDetection, plate_recognition_attrs
from .native_face import build_face_track_attributes, face_mask, link_person_tracker
from .ort_runtime import create_onnx_session, session_provider_label

LOG = logging.getLogger(__name__)

YOLOX_URLS: dict[str, tuple[str, int]] = {
    "yolox_tiny": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
        416,
    ),
    "yolox_s": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        640,
    ),
    "yolox_m": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx",
        640,
    ),
    "yolox_l": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx",
        640,
    ),
}

YOLOX_SHA256: dict[str, str] = {
    "yolox_tiny": "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    "yolox_s": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    "yolox_m": "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
    "yolox_l": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
}


def _download_verified(url: str, dest: Path, expected_sha256: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as handle:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                handle.write(chunk)
        digest = hasher.hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}"
            )
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

_REF_ANALYZE_WIDTH = 960.0
_MIN_BOX_PX_AT_REF_WIDTH = 12.0
# Color-name histogram overlap (see appearance_similarity). Measured on MOT17 pedestrians, 0.8 keeps
# half of real returns while accepting ~11% of different people in dim crowds, so a return also has
# to come back where the object left. Below 0.5 two fragments are taken to be different objects.
_SAME_APPEARANCE = 0.8
_DIFFERENT_APPEARANCE = 0.5
# Near the border a person may need a few samples to step into view and give a usable color crop.
_REENTRY_BORDER = 0.005
_REENTRY_REVIEW_MS = 2_500
# Fragments this close in time can be merged at leave on position alone (about two missed samples).
_STITCH_GAP_MS = 2_000

# COCO-80 class index -> (Protect objectType, optional vehicleType attribute)
_COCO_TO_PROTECT: dict[int, tuple[str, str | None]] = {
    0: ("person", None),
    1: ("vehicle", "bike"),
    2: ("vehicle", "car"),
    3: ("vehicle", "motorcycle"),
    5: ("vehicle", "bus"),
    7: ("vehicle", "truck"),
    14: ("animal", None),  # bird
    15: ("animal", None),  # cat
    16: ("animal", None),  # dog
    17: ("animal", None),  # horse
    18: ("animal", None),  # sheep
    19: ("animal", None),  # cow
    21: ("animal", None),  # bear
}


@dataclass(frozen=True)
class Detection:
    object_type: str  # "person" | "vehicle" | "animal" | "package"
    confidence: float  # 0.0..1.0
    box_1000: tuple[int, int, int, int]  # Protect 0..1000 integer [x, y, w, h]
    box_norm: tuple[float, float, float, float]  # [x1, y1, x2, y2] in 0..1
    vehicle_type: str | None = None
    plate: PlateDetection | None = None


def _iou_norm(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _box_center_shift(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Euclidean distance between box centers in normalized 0..1 coordinates."""
    dx = ((a[0] + a[2]) - (b[0] + b[2])) * 0.5
    dy = ((a[1] + a[3]) - (b[1] + b[3])) * 0.5
    return math.hypot(dx, dy)


def _frame_edges(box: tuple[float, float, float, float]) -> set[tuple[str, int]]:
    """Frame edges a box touches, with tenths of the edge its span covers (within its size, at most 12%)."""
    x1, y1, x2, y2 = box
    mx, my = min(0.12, x2 - x1), min(0.12, y2 - y1)
    edges = set()
    for edge, near, (lo, hi) in (
        ("left", x1 <= mx, (y1, y2)),
        ("right", 1 - x2 <= mx, (y1, y2)),
        ("top", y1 <= my, (x1, x2)),
        ("bottom", 1 - y2 <= my, (x1, x2)),
    ):
        if near:
            edges.update((edge, tenth) for tenth in range(max(0, int(lo * 10)), min(9, int(hi * 10)) + 1))
    return edges


def _decode_rgb(frame_bytes: bytes) -> Image.Image | None:
    if not frame_bytes:
        return None
    try:
        with Image.open(BytesIO(frame_bytes)) as img:
            return img.convert("RGB")
    except (OSError, ValueError):
        return None


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thresh]
    return keep


def _build_yolox_grids(input_size: int) -> tuple[np.ndarray, np.ndarray]:
    grids: list[np.ndarray] = []
    strides: list[np.ndarray] = []
    for stride in (8, 16, 32):
        h = input_size // stride
        w = input_size // stride
        yv, xv = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2).astype(np.float32)
        grids.append(grid)
        strides.append(np.full((1, grid.shape[1], 1), stride, dtype=np.float32))
    return np.concatenate(grids, axis=1), np.concatenate(strides, axis=1)


def finalize_detections(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    class_map: dict[int, tuple[str, str | None]],
    frame_size: tuple[int, int],
    nms_threshold: float,
) -> list[Detection]:
    """Turn thresholded model output (pixel xyxy boxes) into Protect-class detections.

    Shared by every detector backend: a per-Protect-class NMS so overlapping car+truck labels
    collapse cleanly, a minimum box size, and Protect's normalized and 0..1000 box encodings.
    """
    orig_w, orig_h = frame_size
    out: list[Detection] = []
    grouped: dict[str, list[int]] = {}
    for idx, cid in enumerate(class_ids.tolist()):
        mapped = class_map.get(cid)
        if mapped is None:
            continue
        grouped.setdefault(mapped[0], []).append(idx)

    # Drop boxes under 12px at the historical 960px analyzer width. Scale the floor with the
    # frame so aiport.analyze_max_width=416/640 keeps the same normalized minimum size
    # instead of silently discarding small/distant objects.
    min_side_px = _MIN_BOX_PX_AT_REF_WIDTH * min(1.0, orig_w / _REF_ANALYZE_WIDTH)

    for obj_type, indices in grouped.items():
        idx_arr = np.array(indices, dtype=np.int64)
        keep = _nms(boxes_xyxy[idx_arr], scores[idx_arr], nms_threshold)
        for k in keep:
            orig_idx = int(idx_arr[k])
            bx1, by1, bx2, by2 = boxes_xyxy[orig_idx].tolist()
            if (bx2 - bx1) < min_side_px or (by2 - by1) < min_side_px:
                continue
            nx1, ny1, nx2, ny2 = bx1 / orig_w, by1 / orig_h, bx2 / orig_w, by2 / orig_h
            box_1000 = (
                int(round(nx1 * 1000.0)),
                int(round(ny1 * 1000.0)),
                max(1, int(round((nx2 - nx1) * 1000.0))),
                max(1, int(round((ny2 - ny1) * 1000.0))),
            )
            _, vtype = class_map[int(class_ids[orig_idx])]
            out.append(
                Detection(
                    object_type=obj_type,
                    confidence=float(scores[orig_idx]),
                    box_1000=box_1000,
                    box_norm=(nx1, ny1, nx2, ny2),
                    vehicle_type=vtype,
                )
            )
    return out


class YoloxDetector:
    """Thread-safe Apache-2.0 YOLOX detector running on ONNX Runtime."""

    def __init__(
        self,
        *,
        model_dir: Path,
        variant: str = "yolox_tiny",
        auto_download: bool = True,
        threads: int = 2,
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        acceleration: AccelerationConfig | None = None,
    ) -> None:
        if variant not in YOLOX_URLS:
            raise ValueError(f"Unsupported YOLOX variant {variant!r}; expected {sorted(YOLOX_URLS)}")
        self.model_dir = model_dir
        self.variant = variant
        self.url, self.input_size = YOLOX_URLS[variant]
        self.auto_download = auto_download
        self.threads = max(1, threads)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.acceleration = acceleration

        self._session: Any = None
        self._input_name: str = "images"
        self._grids, self._strides = _build_yolox_grids(self.input_size)
        self._lock = asyncio.Lock()

    @property
    def model_path(self) -> Path:
        return self.model_dir / f"{self.variant}.onnx"

    @property
    def active_provider(self) -> str:
        return session_provider_label(self._session) if self._session is not None else "unloaded"

    async def prepare(self) -> None:
        async with self._lock:
            if self._session is not None:
                return
            await asyncio.to_thread(self._load_sync)

    def _load_sync(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        if not self.model_path.is_file():
            if not self.auto_download:
                raise FileNotFoundError(f"YOLOX model missing: {self.model_path}")
            LOG.info("Downloading Apache-2.0 %s ONNX model -> %s", self.variant, self.model_path)
            _download_verified(self.url, self.model_path, YOLOX_SHA256[self.variant])

        self._session, _ = create_onnx_session(
            self.model_path,
            threads=self.threads,
            acceleration=self.acceleration,
            allow_openvino=True,
            allow_cuda=True,
            allow_migraphx=True,
            # The CoreML speedup for YOLOX required the ALL compute-unit setting.
            allow_coreml=self.acceleration is not None and self.acceleration.coreml_compute_units == "ALL",
            label=f"aiport:{self.variant}",
        )
        self._input_name = self._session.get_inputs()[0].name
        LOG.info(
            "Loaded %s ONNX detector from %s (input=%dx%d, provider=%s, threads=%d)",
            self.variant,
            self.model_path,
            self.input_size,
            self.input_size,
            self.active_provider,
            self.threads,
        )

    async def detect(self, image_bytes: bytes) -> list[Detection]:
        await self.prepare()
        return await asyncio.to_thread(self._detect_sync, image_bytes)

    def _detect_sync(self, image_bytes: bytes) -> list[Detection]:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            orig_w, orig_h = rgb.size
            if orig_w <= 0 or orig_h <= 0:
                return []
            ratio = min(self.input_size / orig_w, self.input_size / orig_h)
            new_w = max(1, int(round(orig_w * ratio)))
            new_h = max(1, int(round(orig_h * ratio)))
            resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)

        # Official YOLOX preprocessing: BGR, 0..255 float32, padded with 114
        canvas = np.full((self.input_size, self.input_size, 3), 114.0, dtype=np.float32)
        arr_rgb = np.asarray(resized, dtype=np.float32)
        canvas[:new_h, :new_w, :] = arr_rgb[:, :, ::-1]  # RGB -> BGR
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...])

        raw = self._session.run(None, {self._input_name: blob})[0]
        preds = raw.copy()
        preds[..., :2] = (preds[..., :2] + self._grids) * self._strides
        preds[..., 2:4] = np.exp(np.clip(preds[..., 2:4], -10.0, 10.0)) * self._strides
        pred = preds[0]  # (N, 85)

        obj_conf = pred[:, 4:5]
        cls_probs = pred[:, 5:]
        scores_mat = obj_conf * cls_probs
        cls_ids = scores_mat.argmax(axis=1)
        scores = scores_mat[np.arange(scores_mat.shape[0]), cls_ids]

        mask = scores >= self.confidence_threshold
        if not np.any(mask):
            return []

        pred_f = pred[mask]
        cls_f = cls_ids[mask]
        scores_f = scores[mask]

        cx, cy, bw, bh = pred_f[:, 0], pred_f[:, 1], pred_f[:, 2], pred_f[:, 3]
        x1 = np.clip((cx - bw * 0.5) / ratio, 0.0, orig_w)
        y1 = np.clip((cy - bh * 0.5) / ratio, 0.0, orig_h)
        x2 = np.clip((cx + bw * 0.5) / ratio, 0.0, orig_w)
        y2 = np.clip((cy + bh * 0.5) / ratio, 0.0, orig_h)
        boxes_xyxy = np.stack((x1, y1, x2, y2), axis=1)

        return finalize_detections(
            boxes_xyxy,
            scores_f,
            cls_f,
            class_map=_COCO_TO_PROTECT,
            frame_size=(orig_w, orig_h),
            nms_threshold=self.nms_threshold,
        )


def _roi_bounds(
    shape: tuple[int, int], box_norm: tuple[float, float, float, float]
) -> tuple[int, int, int, int]:
    """Clamp normalized [x1, y1, x2, y2] box to non-empty pixel indices on a (h, w) map."""
    h, w = shape
    x1 = max(0, min(w - 1, int(box_norm[0] * w)))
    y1 = max(0, min(h - 1, int(box_norm[1] * h)))
    x2 = max(x1 + 1, min(w, int(math.ceil(box_norm[2] * w))))
    y2 = max(y1 + 1, min(h, int(math.ceil(box_norm[3] * h))))
    return x1, y1, x2, y2


def _outside_exposure_shift(delta: np.ndarray, bounds: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bounds
    if delta.size - (y2 - y1) * (x2 - x1) >= delta.size * 0.05:
        outside = np.ones(delta.shape, dtype=bool)
        outside[y1:y2, x1:x2] = False
        return float(np.median(delta[outside]))
    # For a nearly full-frame box, only subtract a shift that is uniform across the image.
    shift = float(np.median(delta))
    return shift if np.mean(np.abs(delta - shift) <= 5.0) >= 0.90 else 0.0


def _exposure_gain(previous: np.ndarray, current: np.ndarray) -> float:
    """Fit a global luma gain only when the corresponding pixels support it."""
    x = previous[::3, ::3]
    y = current[::3, ::3]
    fit_x, fit_y = x, y
    for refit in (False, True):
        centered = fit_x - fit_x.mean()
        variance = np.mean(centered ** 2)
        if variance < 25.0:
            return 1.0
        gain = float(np.mean(centered * (fit_y - fit_y.mean())) / variance)
        residual = y - gain * x
        error = np.abs(residual - np.median(residual))
        support = np.mean(error <= 5.0)
        if refit or support >= 0.95:
            break
        # Refit once without local outliers, such as an object arriving during the ramp.
        inliers = error <= max(5.0, 3.0 * np.median(error))
        fit_x, fit_y = x[inliers], y[inliers]

    if support < 0.80 or gain <= 0 or abs(gain - 1.0) * math.sqrt(variance) < 0.5:
        return 1.0
    delta = y - x
    # Cap outlier influence when comparing the affine and additive models.
    additive_error = np.abs(delta - np.median(delta))
    if np.minimum(error, 5.0).mean() < 0.95 * np.minimum(additive_error, 5.0).mean():
        return gain
    return 1.0


_MAX_BLACKOUT_FRAMES = 3


class MotionGate:
    """Downsampled frame differencing and background model for motion/foreground gating."""

    def __init__(
        self,
        threshold: float = 1.8,
        *,
        pixel_delta: float = 22.0,
        active_fraction: float = 0.012,
    ) -> None:
        self.threshold = threshold
        self.pixel_delta = pixel_delta
        self.active_fraction = active_fraction
        self._prev: np.ndarray | None = None
        self._bg: np.ndarray | None = None
        self._bg_frames: int = 0
        self._last_local_delta: np.ndarray | None = None
        self._local_shift: float = 0.0
        self._last_bg_delta: np.ndarray | None = None
        self._prev_chroma: float = 0.0
        self._blackout_frames: int = 0
        self.scene_transition: bool = False

    def has_motion(self, jpeg_bytes: bytes) -> bool:
        with Image.open(BytesIO(jpeg_bytes)) as img:
            thumb = img.resize((160, 90), Image.Resampling.BILINEAR)
            gray = np.asarray(thumb.convert("L"), dtype=np.float32)
        # Sample the perimeter so a close, colorful object in the middle of the frame
        # cannot by itself look like the camera switched out of monochrome IR.
        rgb = np.asarray(thumb.convert("RGB"))
        border = np.concatenate((rgb[0, ::3], rgb[-1, ::3], rgb[1:-1:3, 0], rgb[1:-1:3, -1]))
        chroma = float(np.median(np.ptp(border, axis=1)))
        previous, previous_chroma = self._prev, self._prev_chroma
        self.scene_transition = False
        if previous is None or self._bg is None:
            self._prev, self._prev_chroma = gray, chroma
            self._bg = gray.copy()
            self._bg_frames = 1
            return True

        delta = gray - previous
        diff = np.abs(delta)
        shift = float(np.median(delta))
        additive_diff = np.abs(delta - shift)

        # A blackout loses usable scene contrast; keep the pre-blackout reference for a few
        # frames so a brief drop recovers cleanly, then settle if the scene stays dark.
        luma = float(gray.mean())
        was_blackout = self._blackout_frames > 0
        is_dark = luma <= 12.0 and gray.std() <= 10.0
        still_blackout = is_dark and (
            was_blackout or (previous.mean() >= 3.0 * luma and np.mean(delta <= -12.0) >= 0.65)
        )
        if still_blackout and self._blackout_frames < _MAX_BLACKOUT_FRAMES:
            self._blackout_frames += 1
            self.scene_transition = True
            return True
        self._blackout_frames = 0
        if still_blackout:
            self._prev, self._prev_chroma = gray, chroma
            self._bg = gray.copy()
            self.scene_transition = True
            return True

        self._prev, self._prev_chroma = gray, chroma

        gain = _exposure_gain(previous, gray)
        local_diff = additive_diff
        raw_shift = shift
        if gain != 1.0:
            raw_shift = float(np.median(gray - gain * previous))
            predicted = np.clip(gain * previous + raw_shift, 0.0, 255.0)
            delta = gray - predicted
            shift = float(np.median(delta))
            local_diff = np.abs(delta - shift)

        low_chroma, high_chroma = sorted((chroma, previous_chroma))
        changed_mode = (
            low_chroma <= 5.0
            and high_chroma - low_chroma >= 3.0
            and low_chroma <= 0.5 * high_chroma
            and np.mean(additive_diff >= 8.0) >= 0.45
        )
        if changed_mode or (was_blackout and float(np.mean(local_diff >= 8.0)) >= 0.45):
            self._bg = gray.copy()
            self.scene_transition = True
            return True

        if gain != 1.0:
            # Keep the background in the current exposure without blending in moving objects.
            prev_bg_delta = previous - self._bg
            prev_bg_shift = float(np.median(prev_bg_delta))
            if float(np.mean(np.abs(prev_bg_delta - prev_bg_shift) <= 8.0)) >= 0.65:
                self._bg += prev_bg_shift
                np.clip(self._bg, 0.0, 255.0, out=self._bg)
            self._bg *= gain
            self._bg += raw_shift
            np.clip(self._bg, 0.0, 255.0, out=self._bg)
        self._last_local_delta, self._local_shift = delta, shift

        bg_delta = gray - self._bg
        self._last_bg_delta = bg_delta
        bg_diff = np.abs(bg_delta - float(np.median(bg_delta)))

        if self._bg_frames < 5:
            # Blend quickly during startup warmup to flush any transient frame-0 artifact.
            alpha: np.float32 | np.ndarray = np.where(
                bg_diff < 10.0, np.float32(0.25), np.float32(0.10)
            )
        elif (
            float(np.mean(local_diff)) < self.threshold
            and float(np.mean(bg_diff >= 8.0)) >= 0.35
        ):
            # Scene settled after a lighting or IR cut-filter switch; fast-adapt the background.
            alpha = np.float32(0.35)
        else:
            alpha = np.where(bg_diff < 10.0, np.float32(0.03), np.float32(0.002))
        self._bg += alpha * bg_delta
        self._bg_frames += 1

        if float(np.mean(diff)) >= self.threshold:
            return True
        return float(np.mean(diff >= self.pixel_delta)) >= self.active_fraction

    def box_has_motion(
        self,
        box_norm: tuple[float, float, float, float],
        *,
        pixel_delta: float = 18.0,
        min_active_fraction: float = 0.04,
        min_mean: float = 3.0,
    ) -> bool:
        """Return True if local (exposure-compensated) motion occurred inside box_norm."""
        if self.scene_transition:
            return False
        delta = self._last_local_delta
        if delta is None:
            return True
        bounds = _roi_bounds(delta.shape, box_norm)
        x1, y1, x2, y2 = bounds
        shift = self._local_shift
        if (x2 - x1) * (y2 - y1) >= delta.size * 0.5:
            shift = _outside_exposure_shift(delta, bounds)
        roi = np.abs(delta[y1:y2, x1:x2] - shift)
        if float(np.mean(roi)) >= min_mean:
            return True
        return float(np.mean(roi >= pixel_delta)) >= min_active_fraction

    def box_has_foreground(
        self,
        box_norm: tuple[float, float, float, float],
        *,
        pixel_delta: float = 14.0,
        min_core_fraction: float = 0.35,
        min_core_median: float = 8.0,
    ) -> bool:
        """Return True if the interior core of box_norm differs materially from the static background."""
        if self.scene_transition:
            return False
        delta = self._last_bg_delta
        if delta is None:
            return True
        bounds = _roi_bounds(delta.shape, box_norm)
        x1, y1, x2, y2 = bounds
        mx = int((x2 - x1) * 0.2)
        my = int((y2 - y1) * 0.2)
        core = delta[y1 + my : y2 - my, x1 + mx : x2 - mx]
        # Exclude the candidate so a close-up object cannot cancel its own contrast.
        bg_shift = _outside_exposure_shift(delta, bounds)
        core_diff = np.abs(core - bg_shift)
        if float(np.median(core_diff)) >= min_core_median:
            return True
        return float(np.mean(core_diff >= pixel_delta)) >= min_core_fraction


class SnapshotRingBuffer:
    """Bounded LRU cache storing cropped and full-FOV JPEGs for Protect DS GetRequest uploads."""

    def __init__(self, max_items: int = 128) -> None:
        self._max = max_items
        self._store: OrderedDict[str, bytes] = OrderedDict()

    def put(self, filename: str, data: bytes) -> None:
        self._store[filename] = data
        self._store.move_to_end(filename)
        while len(self._store) > self._max:
            self._store.popitem(last=False)

    def get(self, filename: str) -> bytes | None:
        return self._store.get(filename)


def crop_detection_jpeg(
    frame_bytes: bytes, box_norm: tuple[float, float, float, float]
) -> tuple[bytes, int, int]:
    """Square object snapshot from a frame JPEG -> (jpeg_bytes, width, height).

    We advertise ``squareEventThumbnail``, so Protect lays these out as squares; a tall person
    crop would be stretched sideways. The square spans the box's long side plus 15% each way.
    """
    with Image.open(BytesIO(frame_bytes)) as img:
        w, h = img.size
        x1, y1, x2, y2 = box_norm
        return crop_square_jpeg(img, (x1 * w, y1 * h, x2 * w, y2 * h), padding=1.3, max_side=512)


@dataclass
class SmartZone:
    """Protect smart detection or exclude zone polygon in 0..1000 camera coordinates."""

    zone_id: int
    polygon: list[tuple[float, float]]
    object_types: set[str] | None = None


def point_in_polygon(px: float, py: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test in 2D camera coordinates."""
    n = len(polygon)
    if n < 3:
        return True
    inside = False
    x1, y1 = polygon[-1]
    for x2, y2 in polygon:
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def parse_protect_zones(raw_zones: Any) -> list[SmartZone]:
    """Parse Protect ChangeSmartDetectSettings zones/excludeZones map into SmartZone polygons."""
    if not isinstance(raw_zones, dict):
        return []
    parsed: list[SmartZone] = []
    for key, val in raw_zones.items():
        if not isinstance(val, dict):
            continue
        try:
            zid = int(key)
        except (ValueError, TypeError):
            continue
        coord = val.get("coord")
        polygon: list[tuple[float, float]] = []
        if isinstance(coord, list) and len(coord) >= 6 and len(coord) % 2 == 0:
            try:
                polygon = [
                    (float(coord[i]), float(coord[i + 1]))
                    for i in range(0, len(coord), 2)
                ]
            except (ValueError, TypeError):
                polygon = []
        raw_types = val.get("objectTypes")
        obj_types = (
            {str(t) for t in raw_types if isinstance(t, str)}
            if isinstance(raw_types, list)
            else None
        )
        parsed.append(SmartZone(zone_id=zid, polygon=polygon, object_types=obj_types))
    return sorted(parsed, key=lambda z: z.zone_id)


LINE_DIRECTIONS = ("A2B", "B2A", "none")
DEFAULT_LOITER_TRIGGER_MS = 5_000
MIN_LOITER_TRIGGER_MS = 1_000
MAX_LOITER_TRIGGER_MS = 3_600_000


def _cross(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Z component of (A - O) x (B - O)."""
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """True when finite segment a-b intersects finite segment c-d (touching endpoints counts)."""
    d1 = _cross(c[0], c[1], d[0], d[1], a[0], a[1])
    d2 = _cross(c[0], c[1], d[0], d[1], b[0], b[1])
    d3 = _cross(a[0], a[1], b[0], b[1], c[0], c[1])
    d4 = _cross(a[0], a[1], b[0], b[1], d[0], d[1])
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    def _on_seg(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
        return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])

    return (
        (d1 == 0 and _on_seg(c, d, a))
        or (d2 == 0 and _on_seg(c, d, b))
        or (d3 == 0 and _on_seg(a, b, c))
        or (d4 == 0 and _on_seg(a, b, d))
    )


def _finite_floats(values: list[Any]) -> list[float] | None:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in out):
        return None
    return out


def _parse_object_types(raw: Any) -> set[str] | None:
    if isinstance(raw, list):
        return {str(t) for t in raw if isinstance(t, str)}
    return None


@dataclass
class SmartLine:
    """Protect line-crossing tripwire in 0..1000 camera coordinates.

    ``point_a`` is any point on Side A (Protect sends midpoint + perpendicular). A2B means an object
    moved from the half-plane containing ``point_a`` to the opposite one.
    """

    line_id: int
    p1: tuple[float, float]
    p2: tuple[float, float]
    point_a: tuple[float, float]
    direction: str = "none"  # "A2B" | "B2A" | "none" (both)
    object_types: set[str] | None = None
    sensitivity: int = 50

    @property
    def length(self) -> float:
        return math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])

    def signed_distance(self, px: float, py: float) -> float:
        """Signed perpendicular distance (0..1000 units) of P from the infinite line P1->P2."""
        length = self.length
        if length <= 0:
            return 0.0
        return _cross(self.p1[0], self.p1[1], self.p2[0], self.p2[1], px, py) / length

    @property
    def side_a(self) -> int:
        return 1 if self.signed_distance(*self.point_a) > 0 else -1

    def accepts(self, object_type: str) -> bool:
        return self.object_types is None or object_type in self.object_types

    def allows(self, direction: str) -> bool:
        return self.direction == "none" or self.direction == direction


def default_point_a(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
    """Midpoint offset along the left-hand perpendicular of P1->P2 (used when Protect omits PointA)."""
    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy) or 1.0
    offset = 50.0
    return (mx - dy / length * offset, my + dx / length * offset)


def _normalize_direction(raw: Any) -> str:
    val = str(raw or "").strip()
    upper = val.upper()
    if upper in {"A2B", "B2A"}:
        return upper
    return "none"


def parse_protect_lines(raw_lines: Any) -> list[SmartLine]:
    """Parse Protect smartDetectSettings ``lines`` map into SmartLine tripwires (skips malformed)."""
    if not isinstance(raw_lines, dict):
        return []
    parsed: list[SmartLine] = []
    for key, val in raw_lines.items():
        if not isinstance(val, dict):
            continue
        try:
            lid = int(key)
        except (ValueError, TypeError):
            continue
        coord = val.get("coord")
        if not isinstance(coord, list) or len(coord) not in (4, 6):
            continue
        nums = _finite_floats(coord)
        if nums is None:
            continue
        p1, p2 = (nums[0], nums[1]), (nums[2], nums[3])
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1e-6:
            continue
        line = SmartLine(
            line_id=lid,
            p1=p1,
            p2=p2,
            point_a=default_point_a(p1, p2),
            direction=_normalize_direction(val.get("crosslineDirection")),
            object_types=_parse_object_types(val.get("objectTypes")),
        )
        if len(nums) == 6 and abs(line.signed_distance(nums[4], nums[5])) > 1e-6:
            line.point_a = (nums[4], nums[5])
        sens = val.get("sensitivity")
        if isinstance(sens, (int, float)) and not isinstance(sens, bool):
            line.sensitivity = int(sens)
        parsed.append(line)
    return sorted(parsed, key=lambda ln: ln.line_id)


@dataclass
class SmartLoiterZone:
    """Protect loitering zone polygon (0..1000) with per-object-type dwell trigger times in ms."""

    zone_id: int
    polygon: list[tuple[float, float]]
    object_types: set[str] | None = None
    trigger_ms: dict[str, int] = field(default_factory=dict)
    default_trigger_ms: int = DEFAULT_LOITER_TRIGGER_MS
    sensitivity: int = 50

    def accepts(self, object_type: str) -> bool:
        return self.object_types is None or object_type in self.object_types

    def trigger_ms_for(self, object_type: str) -> int:
        return self.trigger_ms.get(object_type, self.default_trigger_ms)

    def contains(self, px: float, py: float) -> bool:
        return point_in_polygon(px, py, self.polygon)


def _clamp_trigger_ms(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    return int(min(MAX_LOITER_TRIGGER_MS, max(MIN_LOITER_TRIGGER_MS, raw)))


def _parse_loiter_triggers(raw: Any) -> dict[str, int]:
    """Accept Protect's Object.assign({}, [...]) dict-of-dicts, a plain list, or {type: ms}."""
    items: list[Any]
    if isinstance(raw, dict):
        items = list(raw.values()) if all(isinstance(v, dict) for v in raw.values()) else [
            {"objectType": k, "loiterTriggerTime": v} for k, v in raw.items()
        ]
    elif isinstance(raw, list):
        items = raw
    else:
        return {}
    out: dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        obj_type = item.get("objectType")
        if not isinstance(obj_type, str):
            continue
        raw_ms = item.get("loiterTriggerTime", item.get("triggerTime"))
        ms = _clamp_trigger_ms(raw_ms)
        if ms is not None:
            out[obj_type] = ms
    return out


def parse_protect_loiter_zones(raw_zones: Any) -> list[SmartLoiterZone]:
    """Parse Protect smartDetectSettings ``loiterZones`` map into SmartLoiterZone polygons."""
    if not isinstance(raw_zones, dict):
        return []
    parsed: list[SmartLoiterZone] = []
    for key, val in raw_zones.items():
        if not isinstance(val, dict):
            continue
        try:
            zid = int(key)
        except (ValueError, TypeError):
            continue
        coord = val.get("coord")
        if not isinstance(coord, list) or len(coord) < 6 or len(coord) % 2 != 0:
            continue
        nums = _finite_floats(coord)
        if nums is None:
            continue
        polygon = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
        raw_triggers = val.get("loiterTriggerTimeMaps")
        if raw_triggers is None:
            raw_triggers = val.get("loiterTriggers")
        zone = SmartLoiterZone(
            zone_id=zid,
            polygon=polygon,
            object_types=_parse_object_types(val.get("objectTypes")),
            trigger_ms=_parse_loiter_triggers(raw_triggers),
        )
        default_ms = _clamp_trigger_ms(val.get("loiterTriggerTime", val.get("triggerTime")))
        if default_ms is not None:
            zone.default_trigger_ms = default_ms
        sens = val.get("sensitivity")
        if isinstance(sens, (int, float)) and not isinstance(sens, bool):
            zone.sensitivity = int(sens)
        parsed.append(zone)
    return sorted(parsed, key=lambda z: z.zone_id)


_FACE_FIELDS = (
    "face", "face_tracker_id", "face_first_ms", "face_best_wall_ms", "face_best_stream_ms", "face_seen_ms", "face_box_1000",
)


@dataclass
class _Track:
    tracker_id: int
    object_type: str
    vehicle_type: str | None
    box_norm: tuple[float, float, float, float]
    box_1000: tuple[int, int, int, int]
    confidence: float
    first_seen_ms: int
    last_seen_ms: int
    zones: list[int] = field(default_factory=lambda: [1])
    hits: int = 1
    confirmed: bool = False
    best_conf: float = 0.0
    best_wall_ms: int = 0
    best_stream_ms: int = 0
    best_box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    best_box_1000: tuple[int, int, int, int] = (0, 0, 1000, 1000)
    best_frame_bytes: bytes = b""
    color_wall_ms: int | None = None
    color: tuple[str, int] | None = None
    anchor_box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    last_moved_ms: int = 0
    stationary: bool = False
    wake_hits: int = 0
    missed_frames: int = 0
    has_moved: bool = False  # moved since it appeared or woke
    first_box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # box when this event first saw it
    first_motion_ms: int = 0  # motion-clock time of first_box_norm (matches motion.t_ms)
    reentry_pending: bool = False  # defer reporting while checking whether this arrival is a return
    motion: Kinematics | None = None
    appearance: np.ndarray | None = None
    appearance_wall_ms: int | None = None  # best_wall_ms the appearance signature was taken from
    # Line crossing state (0..1000 coords): committed side (+1/-1) and the anchor where it was committed
    line_side: dict[int, int] = field(default_factory=dict)
    line_side_pt: dict[int, tuple[float, float]] = field(default_factory=dict)
    line_last_cross_ms: dict[int, int] = field(default_factory=dict)
    pending_crossings: list[tuple[int, str]] = field(default_factory=list)
    lines_active: set[int] = field(default_factory=set)  # lines crossed and still reported open
    lines_crossed: set[int] = field(default_factory=set)  # every line crossed during this track's life
    # Loitering state: zone -> dwell start ms (continuous inside), zone -> trigger ms (actively loitering)
    loiter_entered: dict[int, int] = field(default_factory=dict)
    loitering: dict[int, int] = field(default_factory=dict)
    loiter_hit: set[int] = field(default_factory=set)
    idle_since_ms: int = 0
    # Native Protect face linked to this person track (best quality face seen during the event)
    face: DetectedFace | None = None
    face_tracker_id: int = 0
    face_first_ms: int = 0
    face_best_wall_ms: int = 0
    face_best_stream_ms: int = 0
    face_seen_ms: int = 0
    face_box_1000: tuple[int, int, int, int] = (0, 0, 0, 0)  # latest face box (live descriptors)

    # Best OCR result for a vehicle or standalone plate track
    plate_text: str = ""
    plate_conf: float = 0.0
    plate_candidates: list[tuple[str, float]] = field(default_factory=list)
    lpr_attempts: int = 0

    def rebase_after_clock_change(
        self, wall_ms: int, delta_ms: int, *, motion_ms: int | None = None
    ) -> None:
        """Keep matching and dwell state while starting a fresh event."""
        self.first_seen_ms = wall_ms
        self.first_box_norm = self.box_norm
        self.last_seen_ms += delta_ms
        self.last_moved_ms += delta_ms
        if motion_ms is not None:
            self.first_motion_ms = motion_ms
        else:
            self.first_motion_ms = wall_ms
            if self.motion is not None:
                self.motion.t_ms += delta_ms
        if self.idle_since_ms:
            self.idle_since_ms += delta_ms
        if self.color_wall_ms is not None:
            self.color_wall_ms += delta_ms
        for timestamps in (self.line_last_cross_ms, self.loiter_entered, self.loitering):
            for zone_id in timestamps:
                timestamps[zone_id] += delta_ms

        self.best_conf = 0.0
        self.best_wall_ms = 0
        self.best_stream_ms = 0
        self.best_frame_bytes = b""
        self.reset_face()
        self.lines_active.clear()
        self.lines_crossed.clear()
        self.loiter_hit = set(self.loitering)

    def reset_face(self) -> None:
        # Keep in step with _FACE_FIELDS.
        self.face = None
        self.face_tracker_id = 0
        self.face_first_ms = 0
        self.face_best_wall_ms = 0
        self.face_best_stream_ms = 0
        self.face_seen_ms = 0
        self.face_box_1000 = (0, 0, 0, 0)

    def reset_geometry(self, *, keep_event_history: bool = False) -> None:
        self.line_side.clear()
        self.line_side_pt.clear()
        self.line_last_cross_ms.clear()
        self.pending_crossings.clear()
        self.lines_active.clear()
        if not keep_event_history:
            self.lines_crossed.clear()
            self.loiter_hit.clear()
        self.loiter_entered.clear()
        self.loitering.clear()
        self.idle_since_ms = 0


@dataclass
class SmartDetectTracker:
    """Multi-object tracker emitting Protect 7.3.74 EventSmartDetect enter/moving/leave payloads."""

    device_id: str
    snapshots: SnapshotRingBuffer
    allowed_types: set[str] = field(default_factory=lambda: {"person", "vehicle", "animal"})
    zones: list[SmartZone] | None = None
    exclude_zones: list[SmartZone] = field(default_factory=list)
    confirm_hits: int = 2
    instant_confirm_conf: float = 0.80
    leave_grace_ms: int = 3500
    max_event_ms: int = 60_000
    moving_interval_ms: int = 500
    stationary_timeout_ms: int = 12_000
    stationary_iou: float = 0.80
    stationary_shift: float = 0.035
    wake_iou: float = 0.72
    wake_shift: float = 0.05
    stationary_expire_frames: int = 5
    stationary_expire_ms: int = 15_000
    lines: list[SmartLine] = field(default_factory=list)
    loiter_zones: list[SmartLoiterZone] = field(default_factory=list)
    line_hysteresis: float = 6.0  # 0..1000 units an anchor must clear the line by to commit a side
    line_cooldown_ms: int = 1_500  # per-track per-line minimum gap between counted crossings
    face_good_quality: int = 90  # stop re-scanning a person once its face reaches this qualityScore

    # Hold an event open this long after its objects leave view, for a return that looks the same.
    reentry_ms: int = field(default=0, kw_only=True)
    frame_aspect: float = field(default=16 / 9, kw_only=True)  # frame width / height

    _next_id: int = 1000
    _tracks: dict[int, _Track] = field(default_factory=dict)
    _event_open: bool = False
    _event_started_ms: int = 0
    _event_tracks: dict[int, _Track] = field(default_factory=dict)
    _held_until_ms: int | None = None  # event waiting for a departed object to return
    _last_moving_ms: int = 0
    _published_boxes: dict[int, tuple[int, int, int, int]] = field(default_factory=dict, init=False)
    _last_frame_clocks: tuple[int, int, object | None] | None = None
    _last_frame_timeline_ms: int | None = None
    # Per line -> per objectType -> [cumulative A2B, cumulative B2A]
    _line_counts: dict[int, dict[str, list[int]]] = field(default_factory=dict)
    # Per line -> per objectType -> [A2B add, B2A add] not yet reported
    _line_deltas: dict[int, dict[str, list[int]]] = field(default_factory=dict)
    _line_open: set[int] = field(default_factory=set)
    _line_level: dict[int, int] = field(default_factory=dict)
    _loiter_open: set[int] = field(default_factory=set)
    _loiter_level: dict[int, int] = field(default_factory=dict)

    @property
    def lpr_enabled(self) -> bool:
        return "licensePlate" in self.allowed_types

    @property
    def last_frame_wall_ms(self) -> int | None:
        return self._last_frame_clocks[0] if self._last_frame_clocks is not None else None

    def lpr_candidates(
        self, wall_ms: int, *, lock_conf: float, max_attempts: int = 20
    ) -> list[tuple[int, tuple[float, float, float, float]]]:
        """Moving vehicle tracks seen in the frame at ``wall_ms`` that still need a plate read."""
        if not self.lpr_enabled:
            return []
        return [
            (tid, tr.box_norm)
            for tid, tr in self._tracks.items()
            if tr.object_type == "vehicle"
            and tr.last_seen_ms == wall_ms
            and not tr.stationary
            and tr.plate_conf < lock_conf
            and tr.lpr_attempts < max_attempts
        ]

    def note_lpr_attempt(self, tracker_id: int) -> None:
        tr = self._tracks.get(tracker_id)
        if tr is not None:
            tr.lpr_attempts += 1

    def set_plate(
        self, tracker_id: int, text: str, confidence: float, candidates: list[tuple[str, float]]
    ) -> bool:
        """Keep the best OCR result for a vehicle or standalone plate track."""
        tr = self._tracks.get(tracker_id)
        if tr is None or tr.object_type not in {"vehicle", "licensePlate"} or not text:
            return False
        if text == tr.plate_text:
            # Same plate again: keep the best confidence, refresh alternates.
            if confidence > tr.plate_conf:
                tr.plate_conf = confidence
                tr.plate_candidates = list(candidates) or [(text, confidence)]
            return True
        if confidence <= tr.plate_conf:
            return False
        tr.plate_text = text
        tr.plate_conf = confidence
        tr.plate_candidates = list(candidates) or [(text, confidence)]
        return True

    def _plate_for(self, tr: _Track) -> str:
        return tr.plate_text if (self.lpr_enabled and tr.object_type in {"vehicle", "licensePlate"}) else ""

    def set_lines(self, lines: list[SmartLine]) -> None:
        """Replace tripwires; keep counts/side state only for lines whose geometry is unchanged."""
        old = {ln.line_id: ln for ln in self.lines}
        new = {ln.line_id: ln for ln in lines}
        changed = {lid for lid in old if lid not in new or old[lid] != new[lid]}
        self.lines = list(lines)
        for lid in changed:
            self._line_counts.pop(lid, None)
            self._line_deltas.pop(lid, None)
            self._line_open.discard(lid)
            self._line_level.pop(lid, None)
            for tr in self._tracks.values():
                tr.line_side.pop(lid, None)
                tr.line_side_pt.pop(lid, None)
                tr.line_last_cross_ms.pop(lid, None)
                tr.lines_active.discard(lid)
                tr.pending_crossings = [pc for pc in tr.pending_crossings if pc[0] != lid]

    def set_loiter_zones(self, zones: list[SmartLoiterZone]) -> None:
        """Replace loiter zones; dwell timers survive only for zones whose definition is unchanged."""
        old = {z.zone_id: z for z in self.loiter_zones}
        new = {z.zone_id: z for z in zones}
        changed = {zid for zid in old if zid not in new or old[zid] != new[zid]}
        self.loiter_zones = list(zones)
        for zid in changed:
            self._loiter_open.discard(zid)
            self._loiter_level.pop(zid, None)
            for tr in self._tracks.values():
                tr.loiter_entered.pop(zid, None)
                tr.loitering.pop(zid, None)

    @property
    def active(self) -> bool:
        """True while tracking an object or an event still needs to be closed."""
        return self._event_open or self.needs_inference

    @property
    def needs_inference(self) -> bool:
        """Keep sampling open events and pending tracks, except during a hold with no active tracks."""
        return (
            (self._event_open and self._held_until_ms is None)
            or any(not tr.stationary for tr in self._tracks.values())
        )

    def _clock_changed(self, wall_ms: int, stream_ms: int, clock_epoch: object | None) -> bool:
        if self._last_frame_clocks is None:
            return False
        previous_wall_ms, previous_stream_ms, previous_epoch = self._last_frame_clocks
        return (
            clock_epoch is not previous_epoch
            or previous_wall_ms - wall_ms > CLOCK_STEP_TOLERANCE_MS
            or previous_stream_ms - stream_ms > CLOCK_STEP_TOLERANCE_MS
        )

    def hold_due(self, wall_ms: int, stream_ms: int, clock_epoch: object | None) -> bool:
        """True when a held event needs an update even if inference is skipped."""
        return self._held_until_ms is not None and (
            wall_ms >= self._held_until_ms or self._clock_changed(wall_ms, stream_ms, clock_epoch)
        )

    def has_active_person(self) -> bool:
        """True while any non-stationary person track is active."""
        return any(
            tr.object_type == "person" and not tr.stationary for tr in self._tracks.values()
        )

    def matches_zone(self, det: Detection) -> bool:
        """True when ``det`` is allowed and falls inside at least one non-excluded zone."""
        return bool(self._matching_zones(det))

    def tracks_detection(self, det: Detection) -> bool:
        """Include candidates used only by a tripwire or loiter rule."""
        return self.matches_zone(det) or self._line_or_loiter_eligible(det)

    def needs_face_scan(self) -> bool:
        """False once every moving person track already holds a sharp, frontal face."""
        persons = [
            tr for tr in self._tracks.values() if tr.object_type == "person" and not tr.stationary
        ]
        if not persons:
            return True  # a person in this frame may not be tracked yet
        return any(
            tr.face is None or tr.face.quality_score < self.face_good_quality for tr in persons
        )

    def _attach_faces(
        self,
        faces: Sequence[DetectedFace],
        matched_tids: set[int],
        *,
        wall_ms: int,
        stream_ms: int,
    ) -> None:
        """Link this frame's faces to the person tracks that unambiguously contain them."""
        persons = [
            tr
            for tid, tr in self._tracks.items()
            if tid in matched_tids and tr.object_type == "person" and not tr.stationary
        ]
        if not persons:
            return
        boxes = [(wall_ms, tr.tracker_id, tr.box_1000) for tr in persons]
        by_tid = {tr.tracker_id: tr for tr in persons}
        for face in faces:
            if face.embedding is None:
                continue
            tid = link_person_tracker(face.box_1000(), wall_ms, boxes)
            tr = by_tid.get(tid) if tid is not None else None
            if tr is None:
                continue
            tr.face_seen_ms = wall_ms
            tr.face_box_1000 = face.box_1000()
            if tr.face is None:
                tr.face_tracker_id = self._next_id
                self._next_id += 1
                tr.face_first_ms = wall_ms
            elif face.quality_score <= tr.face.quality_score:
                continue
            tr.face = face
            tr.face_best_wall_ms = wall_ms
            tr.face_best_stream_ms = stream_ms

    def seed_baseline(self, detections: list[Detection], *, wall_ms: int) -> None:
        """Seed pre-existing objects on startup as stationary so parked cars do not alert on restart."""
        if self._tracks or self._event_open:
            return
        for det in detections:
            zids = self._matching_zones(det)
            if not zids and not self._line_or_loiter_eligible(det):
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(
                tracker_id=tid,
                object_type=det.object_type,
                vehicle_type=det.vehicle_type,
                box_norm=det.box_norm,
                box_1000=det.box_1000,
                confidence=det.confidence,
                first_seen_ms=wall_ms,
                last_seen_ms=wall_ms,
                zones=zids,
                hits=1,
                confirmed=True,
                anchor_box_norm=det.box_norm,
                first_box_norm=det.box_norm,
                last_moved_ms=wall_ms,
                stationary=True,
            )

    def _matching_zones(self, det: Detection) -> list[int]:
        if det.object_type not in self.allowed_types:
            return []
        x, y, w, h = det.box_1000
        cx, cy = x + w * 0.5, y + h * 0.5
        bx, by = cx, min(1000.0, float(y + h))

        for ez in self.exclude_zones:
            if ez.object_types is not None and det.object_type not in ez.object_types:
                continue
            if len(ez.polygon) >= 3 and point_in_polygon(cx, cy, ez.polygon):
                return []

        if self.zones is None:
            return [1]

        matched: list[int] = []
        for z in self.zones:
            if z.object_types is not None and det.object_type not in z.object_types:
                continue
            if len(z.polygon) < 3 or point_in_polygon(cx, cy, z.polygon) or point_in_polygon(bx, by, z.polygon):
                matched.append(z.zone_id)
        return matched

    @staticmethod
    def _anchors(box_norm: tuple[float, float, float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
        """(bottom-center ground anchor, box center) in Protect 0..1000 coordinates."""
        x1, y1, x2, y2 = box_norm
        cx = (x1 + x2) * 500.0
        return (cx, min(1000.0, y2 * 1000.0)), (cx, (y1 + y2) * 500.0)

    def _excluded(self, det: Detection) -> bool:
        x, y, w, h = det.box_1000
        cx, cy = x + w * 0.5, y + h * 0.5
        for ez in self.exclude_zones:
            if ez.object_types is not None and det.object_type not in ez.object_types:
                continue
            if len(ez.polygon) >= 3 and point_in_polygon(cx, cy, ez.polygon):
                return True
        return False

    def _line_or_loiter_eligible(self, det: Detection) -> bool:
        """Detections outside smart zones are still tracked when a tripwire/loiter zone could use them."""
        if not self.lines and not self.loiter_zones:
            return False
        if det.object_type not in self.allowed_types or self._excluded(det):
            return False
        if any(ln.accepts(det.object_type) for ln in self.lines):
            return True
        (bx, by), (cx, cy) = self._anchors(det.box_norm)
        return any(
            z.accepts(det.object_type) and (z.contains(bx, by) or z.contains(cx, cy))
            for z in self.loiter_zones
        )

    def _observe_geometry(self, tr: _Track, wall_ms: int) -> None:
        """Update loiter dwell timers and line-crossing side state from the track's current box."""
        (ax, ay), (cx, cy) = self._anchors(tr.box_norm)

        inside = {
            z.zone_id
            for z in self.loiter_zones
            if z.accepts(tr.object_type) and (z.contains(ax, ay) or z.contains(cx, cy))
        }
        for zid in list(tr.loiter_entered):
            if zid not in inside:
                del tr.loiter_entered[zid]
                tr.loitering.pop(zid, None)
        for zid in inside:
            tr.loiter_entered.setdefault(zid, wall_ms)

        for ln in self.lines:
            if not ln.accepts(tr.object_type):
                continue
            lid = ln.line_id
            dist = ln.signed_distance(ax, ay)
            if abs(dist) < self.line_hysteresis:
                continue  # inside the jitter band: keep the previously committed side
            side = 1 if dist > 0 else -1
            prev = tr.line_side.get(lid)
            if prev is not None and prev != side:
                last_cross = tr.line_last_cross_ms.get(lid)
                if last_cross is not None and wall_ms - last_cross < self.line_cooldown_ms:
                    continue  # bounce right after a crossing: keep committed side, count nothing
                if segments_intersect(tr.line_side_pt[lid], (ax, ay), ln.p1, ln.p2):
                    direction = "A2B" if prev == ln.side_a else "B2A"
                    tr.pending_crossings.append((lid, direction))
                    tr.line_last_cross_ms[lid] = wall_ms
            tr.line_side[lid] = side
            tr.line_side_pt[lid] = (ax, ay)

    def _may_go_stationary(self, tr: _Track, wall_ms: int) -> bool:
        """Stationary suppression waits for longer pauses and for loitering to be reported.

        People and animals that have moved get their type's pause_factor stationary timeouts of
        stillness, so a walker who stops briefly keeps their event. Before every entered loiter zone
        has triggered the track can never go stationary. After the trigger it needs a full
        stationary_timeout of stillness measured from the trigger, so a loitering person stays
        reported while a frozen object (parked car) gets one alert then goes quiet.
        """
        if not tr.loiter_entered:
            pause = prior_for(tr.object_type).pause_factor if tr.has_moved else 1.0
            return wall_ms - tr.last_moved_ms >= pause * self.stationary_timeout_ms
        if any(zid not in tr.loitering for zid in tr.loiter_entered):
            return False
        last_trigger = max(tr.loitering.values())
        return wall_ms - max(tr.last_moved_ms, last_trigger) >= self.stationary_timeout_ms

    def _apply_line_and_loiter_triggers(self, wall_ms: int) -> None:
        lines_by_id = {ln.line_id: ln for ln in self.lines}
        loiter_by_id = {z.zone_id: z for z in self.loiter_zones}
        for tr in self._tracks.values():
            if tr.stationary or not tr.confirmed:
                continue
            level = max(1, min(99, round(tr.confidence * 100)))
            for lid, direction in tr.pending_crossings:
                ln = lines_by_id.get(lid)
                if ln is None or not ln.allows(direction):
                    continue
                idx = 0 if direction == "A2B" else 1
                self._line_counts.setdefault(lid, {}).setdefault(tr.object_type, [0, 0])[idx] += 1
                self._line_deltas.setdefault(lid, {}).setdefault(tr.object_type, [0, 0])[idx] += 1
                self._line_level[lid] = level
                tr.lines_active.add(lid)
                tr.lines_crossed.add(lid)
            tr.pending_crossings.clear()
            if tr.last_seen_ms != wall_ms:
                continue  # only trigger loitering on frames where the object is actually observed inside
            for zid, entered_ms in tr.loiter_entered.items():
                if zid in tr.loitering:
                    continue
                zone = loiter_by_id.get(zid)
                if zone is not None and wall_ms - entered_ms >= zone.trigger_ms_for(tr.object_type):
                    tr.loitering[zid] = wall_ms
                    tr.loiter_hit.add(zid)
                    if not tr.idle_since_ms:
                        tr.idle_since_ms = entered_ms

    def _live_tracks(self) -> list[_Track]:
        return [tr for tr in self._tracks.values() if tr.confirmed and not tr.stationary]

    def _line_loiter_changed(self) -> bool:
        """True when a crossing, loiter trigger, or line/loiter leave must be reported right away."""
        if self._line_deltas:
            return True
        live = self._live_tracks()
        live_lines = {lid for tr in live for lid in tr.lines_active}
        live_loiter = {zid for tr in live for zid in tr.loitering}
        return bool(
            (self._line_open - live_lines)
            or (live_loiter - self._loiter_open)
            or (self._loiter_open - live_loiter)
        )

    def _lines_status(self, *, final: bool) -> dict[str, Any] | None:
        live = self._live_tracks()
        live_lines: dict[int, int] = {}
        for tr in live:
            lvl = max(1, min(99, round(tr.confidence * 100)))
            for lid in tr.lines_active:
                live_lines[lid] = max(live_lines.get(lid, 0), lvl)
        known = {ln.line_id for ln in self.lines}
        ids = (self._line_open | set(live_lines) | set(self._line_deltas)) & known
        out: dict[str, Any] = {}
        for lid in sorted(ids):
            deltas = self._line_deltas.get(lid, {})
            if final:
                status = "leave"
            elif deltas:
                status = "enter"
            elif lid not in live_lines:
                status = "leave"
            else:
                status = "moving"
            level = live_lines.get(lid) or self._line_level.get(lid, 0)
            entry: dict[str, Any] = {"status": status, "level": level}
            for obj_type, (a2b, b2a) in sorted(self._line_counts.get(lid, {}).items()):
                add = deltas.get(obj_type, [0, 0])
                entry[obj_type] = {
                    "crosslineA2B": a2b,
                    "crosslineB2A": b2a,
                    "crosslineA2BAdd": add[0],
                    "crosslineB2AAdd": add[1],
                }
            out[str(lid)] = entry
            if status == "leave":
                self._line_open.discard(lid)
            else:
                self._line_open.add(lid)
        self._line_deltas.clear()
        if final:
            self._line_open.clear()
            for tr in self._tracks.values():
                tr.lines_active.clear()
        return out or None

    def _loiter_zones_status(self, *, final: bool) -> dict[str, Any] | None:
        live: dict[int, int] = {}
        for tr in self._live_tracks():
            lvl = max(1, min(99, round(tr.confidence * 100)))
            for zid in tr.loitering:
                live[zid] = max(live.get(zid, 0), lvl)
        known = {z.zone_id for z in self.loiter_zones}
        out: dict[str, Any] = {}
        for zid in sorted((self._loiter_open | set(live)) & known):
            if final or zid not in live:
                if zid not in self._loiter_open:
                    continue  # never announced: nothing to close
                status = "leave"
                self._loiter_open.discard(zid)
            elif zid in self._loiter_open:
                status = "moving"
            else:
                status = "enter"
                self._loiter_open.add(zid)
            if zid in live:
                self._loiter_level[zid] = live[zid]
            out[str(zid)] = {"status": status, "level": live.get(zid) or self._loiter_level.get(zid, 0)}
        if final:
            self._loiter_open.clear()
        return out or None

    def _desc_zones(self, tr: _Track) -> list[int]:
        if tr.zones:
            return list(tr.zones)
        # Line/loiter-only tracks sit outside every smart zone; never attribute them to zone 1.
        return [1] if self.zones is None else []

    def _motion_cost(self, tr: _Track, det: Detection, motion_ms: int) -> float | None:
        if tr.stationary:
            # Parked objects keep their place: match on overlap with the latest or anchored box.
            overlap = max(_iou_norm(tr.box_norm, det.box_norm), _iou_norm(tr.anchor_box_norm, det.box_norm))
            return MATCH_GATE * (1.0 - overlap) / 0.75 if overlap > 0.25 else None
        assert tr.motion is not None
        if tr.missed_frames and tr.motion.has_left_frame(motion_ms, tr.box_norm):
            return None  # it walked or drove out of view; a later arrival is someone else
        return tr.motion.match_cost(det.box_norm, motion_ms)

    def _kinematics(self, object_type: str, box: tuple[float, float, float, float], t_ms: int) -> Kinematics:
        return Kinematics(box, t_ms, prior_for(object_type), self.frame_aspect)

    def _associate(self, filtered: list[tuple[Detection, list[int]]], motion_ms: int) -> dict[int, int]:
        """Assign detections to same-type tracks at the lowest total distance from where each was expected."""
        costs: dict[tuple[int, int], float] = {}
        for index, (det, _) in enumerate(filtered):
            for tid, tr in self._tracks.items():
                if tr.object_type == det.object_type and (cost := self._motion_cost(tr, det, motion_ms)) is not None:
                    costs[index, tid] = cost
        return min_cost_matching(costs)

    def _track_appearance(self, tr: _Track) -> np.ndarray | None:
        if tr.appearance_wall_ms != tr.best_wall_ms:
            tr.appearance_wall_ms = tr.best_wall_ms
            rgb = _decode_rgb(tr.best_frame_bytes)
            tr.appearance = None if rgb is None else appearance_signature(rgb, tr.best_box_norm, tr.object_type)
        return tr.appearance

    def _similarity(self, a: _Track, b: _Track) -> float | None:
        """How alike two tracks look at their best frames, or None when either cannot be sampled."""
        sig_a, sig_b = self._track_appearance(a), self._track_appearance(b)
        return None if sig_a is None or sig_b is None else appearance_similarity(sig_a, sig_b)

    def _returns_where_it_left(self, tr: _Track, box: tuple[float, float, float, float]) -> bool:
        """Whether ``box`` is at the spot ``tr`` was last seen, or comes in through the edge it left by."""
        lx, ly, lsize = box_geometry(tr.box_norm, self.frame_aspect)
        ax, ay, asize = box_geometry(box, self.frame_aspect)
        if math.hypot(ax - lx, ay - ly) <= 1.5 * max(lsize, asize):
            return True
        exits = _frame_edges(tr.box_norm)
        if tr.motion is not None:
            exits |= _frame_edges(tr.motion.heading_box(tr.box_norm))
        return bool(exits & _frame_edges(box))

    def _reattach(
        self,
        filtered: list[tuple[Detection, list[int]]],
        matches: dict[int, int],
        frame_bytes: bytes,
        wall_ms: int,
        box_motion_fn: Callable[[tuple[float, float, float, float]], bool] | None,
    ) -> set[int]:
        """Restore returning IDs and return indexes of arrivals still under review."""
        waiting: set[int] = set()
        if not (filtered and self.reentry_ms and self._event_open):
            return waiting
        holding = self._held_until_ms is not None
        departed = {tr.tracker_id: tr for tr in self._departed() if wall_ms - tr.last_seen_ms <= self.reentry_ms}
        types = {tr.object_type for tr in departed.values()}
        arrivals = []
        for index, (det, _) in enumerate(filtered):
            if det.object_type not in types:
                continue
            arrival = self._tracks[matches[index]] if index in matches else None
            if arrival is not None and (
                not holding or arrival.stationary or arrival.tracker_id in self._event_tracks
                or (arrival.confirmed and not arrival.reentry_pending)
            ):
                continue
            if box_motion_fn is None or box_motion_fn(det.box_norm):
                arrivals.append((index, det, arrival))
        rgb = _decode_rgb(frame_bytes) if arrivals else None
        if rgb is None:
            return waiting
        costs: dict[tuple[int, int], float] = {}
        for index, det, arrival in arrivals:
            first_box = det.box_norm if arrival is None else arrival.first_box_norm
            first_seen_ms = wall_ms if arrival is None else arrival.first_seen_ms
            x1, y1, x2, y2 = first_box
            review = (
                holding and det.object_type == "person"
                and wall_ms - first_seen_ms < _REENTRY_REVIEW_MS
            )
            clipped = min(x1, y1, 1 - x2, 1 - y2) <= _REENTRY_BORDER
            seen = appearance_signature(rgb, det.box_norm, det.object_type)
            for tid, tr in departed.items():
                if tr.object_type != det.object_type or first_seen_ms <= tr.last_seen_ms:
                    continue  # the visits must not overlap
                same_origin = self._returns_where_it_left(tr, first_box)
                if not same_origin and (arrival is None or not self._returns_where_it_left(tr, det.box_norm)):
                    continue
                known = self._track_appearance(tr)
                if known is None:
                    continue
                similarity = appearance_similarity(seen, known) if seen is not None else 0.0
                if review and same_origin and (
                    clipped or (arrival is not None and arrival.reentry_pending)
                    or (similarity >= _DIFFERENT_APPEARANCE and _frame_edges(first_box))
                ):
                    # Motion gating can skip the clipped sample. In that case, review a near-edge
                    # arrival only when its appearance is still ambiguous.
                    waiting.add(index)
                if similarity >= _SAME_APPEARANCE:
                    costs[index, tid] = MATCH_GATE * (1.0 - similarity)
        for index, tid in min_cost_matching(costs).items():
            provisional = self._tracks.pop(matches[index]) if index in matches else None
            tr = departed[tid]
            # The unseen path cannot count toward line crossings or dwell, and its old velocity is stale.
            tr.reset_geometry(keep_event_history=True)
            if provisional is not None:
                tr.line_side = provisional.line_side
                tr.line_side_pt = provisional.line_side_pt
                tr.line_last_cross_ms = provisional.line_last_cross_ms
                tr.pending_crossings = provisional.pending_crossings
                tr.loiter_entered = provisional.loiter_entered
            tr.motion = None
            tr.last_moved_ms = wall_ms
            self._tracks[tid] = tr
            matches[index] = tid
            waiting.discard(index)
        return waiting

    def _hold_for_return(self, wall_ms: int) -> bool:
        """Keep an emptied event open while a departed object may still come back, when reentry is on."""
        if (
            not self.reentry_ms
            or self._line_open
            or self._loiter_open
            or wall_ms - self._event_started_ms >= self.max_event_ms
        ):
            return False  # an alarm still closes on ordinary expiry, and long events still close promptly
        last_departure = max((tr.last_seen_ms for tr in self._departed()), default=None)
        if last_departure is None:
            return False
        deadline = min(last_departure + self.reentry_ms, self._event_started_ms + self.max_event_ms)
        if wall_ms >= deadline:
            return False
        self._held_until_ms = deadline
        return True

    def _departed(self) -> list[_Track]:
        """Objects of the open event that have left view (expired rather than parked)."""
        # Skip the stale key a stationary wake leaves behind under the object's old tracker ID.
        return [
            tr
            for tid, tr in self._event_tracks.items()
            if tid == tr.tracker_id and tid not in self._tracks and not tr.stationary
        ]

    def update(
        self,
        detections: list[Detection],
        frame_bytes: bytes,
        *,
        wall_ms: int,
        stream_ms: int,
        clock_epoch: object | None = None,
        frame_timeline_ms: int | None = None,
        box_motion_fn: Callable[[tuple[float, float, float, float]], bool] | None = None,
        box_foreground_fn: Callable[[tuple[float, float, float, float]], bool] | None = None,
        faces: Sequence[DetectedFace] | None = None,
    ) -> list[dict[str, Any]]:
        """Process one frame's detections; returns 0..2 EventSmartDetect payload dicts.

        ``faces`` (optional) are native Protect face observations for this same frame; each is
        linked to the person track containing it and reported as an ``objectType: "face"`` track.
        """
        events: list[dict[str, Any]] = []
        previous_wall_ms, previous_stream_ms, _ = self._last_frame_clocks or (wall_ms, stream_ms, clock_epoch)
        if self._clock_changed(wall_ms, stream_ms, clock_epoch):
            # Finish the old event in its own clock domain before tracking this frame.
            if self._event_open:
                events.append(self._close_event(wall_ms=previous_wall_ms, stream_ms=previous_stream_ms))
            else:
                self._held_until_ms = None
                self._event_tracks.clear()
            elapsed_ms = 0
            if frame_timeline_ms is not None and self._last_frame_timeline_ms is not None:
                elapsed_ms = max(0, frame_timeline_ms - self._last_frame_timeline_ms)
            clock_offset_ms = wall_ms - previous_wall_ms - elapsed_ms
            for track in self._tracks.values():
                track.rebase_after_clock_change(wall_ms, clock_offset_ms, motion_ms=frame_timeline_ms)
        else:
            wall_ms = max(wall_ms, previous_wall_ms)
            stream_ms = max(stream_ms, previous_stream_ms)
        self._last_frame_clocks = wall_ms, stream_ms, clock_epoch
        self._last_frame_timeline_ms = frame_timeline_ms
        motion_ms = frame_timeline_ms if frame_timeline_ms is not None else wall_ms

        if self._held_until_ms is not None and wall_ms >= self._held_until_ms:
            # A new sighting at or after the deadline belongs to the next event.
            events.append(self._close_event(wall_ms=wall_ms, stream_ms=stream_ms))

        filtered: list[tuple[Detection, list[int]]] = []
        for d in detections:
            zids = self._matching_zones(d)
            if zids or self._line_or_loiter_eligible(d):
                filtered.append((d, zids))
        matched_tids: set[int] = set()
        matches = self._associate(filtered, motion_ms)
        waiting = self._reattach(filtered, matches, frame_bytes, wall_ms, box_motion_fn)

        for index, (det, zids) in enumerate(filtered):
            exempt = det.object_type == "package" or det.plate is not None
            best_tid = matches.get(index)

            if best_tid is not None:
                tr = self._tracks[best_tid]
                if not tr.stationary:
                    if tr.motion is None:  # just reattached: its old velocity is stale
                        tr.motion = self._kinematics(tr.object_type, det.box_norm, motion_ms)
                    else:
                        tr.motion.correct(det.box_norm, motion_ms)
                tr.box_norm = det.box_norm
                tr.box_1000 = det.box_1000
                tr.confidence = det.confidence
                tr.last_seen_ms = wall_ms
                tr.zones = zids
                tr.hits += 1
                tr.missed_frames = 0
                was_pending = tr.reentry_pending
                tr.reentry_pending = index in waiting
                if det.vehicle_type:
                    tr.vehicle_type = det.vehicle_type

                if det.plate is not None:
                    self.set_plate(best_tid, det.plate.text, det.plate.confidence, det.plate.candidates)

                iou_anchor = _iou_norm(tr.anchor_box_norm, det.box_norm)
                shift_anchor = _box_center_shift(tr.anchor_box_norm, det.box_norm)
                if tr.stationary:
                    if iou_anchor < self.wake_iou or shift_anchor >= self.wake_shift:
                        tr.wake_hits += 1
                        big_move = iou_anchor < 0.45 or shift_anchor >= 0.12
                        if tr.wake_hits >= 2 or big_move:
                            # Stationary object started moving -> promote to fresh active track
                            del self._tracks[best_tid]
                            new_tid = self._next_id
                            self._next_id += 1
                            tr.tracker_id = new_tid
                            tr.stationary = False
                            tr.wake_hits = 0
                            tr.confirmed = True
                            tr.first_seen_ms = wall_ms
                            tr.first_box_norm = det.box_norm
                            tr.first_motion_ms = motion_ms
                            tr.last_moved_ms = wall_ms
                            tr.has_moved = False
                            tr.motion = self._kinematics(tr.object_type, det.box_norm, motion_ms)
                            tr.anchor_box_norm = det.box_norm
                            tr.best_conf = det.confidence
                            tr.best_wall_ms = wall_ms
                            tr.best_stream_ms = stream_ms
                            tr.best_box_norm = det.box_norm
                            tr.best_box_1000 = det.box_1000
                            tr.best_frame_bytes = frame_bytes
                            tr.reset_geometry()
                            tr.reset_face()
                            self._observe_geometry(tr, wall_ms)
                            self._tracks[new_tid] = tr
                            matched_tids.add(new_tid)
                            continue
                    else:
                        tr.wake_hits = 0
                    matched_tids.add(best_tid)
                    continue

                self._observe_geometry(tr, wall_ms)
                moved = iou_anchor < self.stationary_iou or shift_anchor >= self.stationary_shift
                anchor_locked = False
                if not tr.confirmed:
                    has_motion = exempt or box_motion_fn is None or box_motion_fn(det.box_norm)
                    if not has_motion:
                        del self._tracks[best_tid]
                        continue
                    has_fg = (
                        exempt
                        or box_foreground_fn is None
                        or box_foreground_fn(det.box_norm)
                    )
                    clear_move = iou_anchor < 0.65 or shift_anchor >= self.wake_shift
                    if not has_fg and not clear_move:
                        # Interior still matches the static background and the box has not
                        # translated (e.g. spiderweb, foliage, or codec glitch over a fixed patch).
                        tr.hits = 0
                        anchor_locked = True
                    else:
                        if not has_fg:
                            # Clear translation proves at least two distinct positions (anchor -> now).
                            tr.hits = max(tr.hits, 2)
                        required_hits = self.confirm_hits
                        if det.object_type == "person" and not moved and not tr.pending_crossings:
                            # Two brief classifications of a fixed patch can coincide with IR noise.
                            required_hits = max(3, required_hits)
                        if (
                            exempt
                            or tr.hits >= required_hits
                            or det.confidence >= self.instant_confirm_conf
                        ):
                            tr.confirmed = True

                if moved and not anchor_locked:
                    tr.anchor_box_norm = det.box_norm
                    tr.last_moved_ms = wall_ms
                    tr.has_moved = True
                elif (
                    tr.confirmed
                    and not (was_pending or tr.reentry_pending)
                    and self.stationary_timeout_ms > 0
                    and (wall_ms - tr.last_moved_ms) >= self.stationary_timeout_ms
                    and self._may_go_stationary(tr, wall_ms)
                ):
                    tr.stationary = True
                    tr.wake_hits = 0
                    tr.loiter_entered.clear()
                    tr.loitering.clear()
                    tr.lines_active.clear()
                    tr.pending_crossings.clear()

                if not tr.stationary and (
                    (moved and det.confidence >= tr.best_conf)
                    or det.confidence >= tr.best_conf + 0.01
                ):
                    tr.best_conf = det.confidence
                    tr.best_wall_ms = wall_ms
                    tr.best_stream_ms = stream_ms
                    tr.best_box_norm = det.box_norm
                    tr.best_box_1000 = det.box_1000
                    tr.best_frame_bytes = frame_bytes
                matched_tids.add(best_tid)
            else:
                if (
                    not exempt
                    and box_motion_fn is not None
                    and not box_motion_fn(det.box_norm)
                ):
                    # Ignore static background false positives that show no local pixel motion
                    continue
                has_fg = exempt or box_foreground_fn is None or box_foreground_fn(det.box_norm)
                tid = self._next_id
                self._next_id += 1
                confirmed = exempt or (
                    has_fg
                    and (det.confidence >= self.instant_confirm_conf or self.confirm_hits <= 1)
                )
                tr = _Track(
                    tracker_id=tid,
                    object_type=det.object_type,
                    vehicle_type=det.vehicle_type,
                    box_norm=det.box_norm,
                    box_1000=det.box_1000,
                    confidence=det.confidence,
                    first_seen_ms=wall_ms,
                    last_seen_ms=wall_ms,
                    zones=zids,
                    hits=1 if has_fg else 0,
                    confirmed=confirmed,
                    best_conf=det.confidence,
                    best_wall_ms=wall_ms,
                    best_stream_ms=stream_ms,
                    best_box_norm=det.box_norm,
                    best_box_1000=det.box_1000,
                    best_frame_bytes=frame_bytes,
                    anchor_box_norm=det.box_norm,
                    last_moved_ms=wall_ms,
                    first_box_norm=det.box_norm,
                    first_motion_ms=motion_ms,
                    reentry_pending=index in waiting,
                    motion=self._kinematics(det.object_type, det.box_norm, motion_ms),
                )
                self._tracks[tid] = tr
                if det.plate is not None:
                    self.set_plate(tid, det.plate.text, det.plate.confidence, det.plate.candidates)
                self._observe_geometry(tr, wall_ms)
                matched_tids.add(tid)

        # Expire stale tracks (keep stationary parked tracks across brief occlusions/sleeps)
        expired: list[int] = []
        for tid, tr in self._tracks.items():
            if tid in matched_tids:
                continue
            # Release a confirmed arrival if we ran out of observations to compare.
            tr.reentry_pending = False
            tr.missed_frames += 1
            if tr.stationary:
                if (
                    tr.missed_frames >= self.stationary_expire_frames
                    and (wall_ms - tr.last_seen_ms) > self.stationary_expire_ms
                ):
                    expired.append(tid)
            # Tentative hits must be consecutive; only confirmed tracks get occlusion grace.
            elif not tr.confirmed or wall_ms - tr.last_seen_ms > self.leave_grace_ms:
                expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        if faces:
            self._attach_faces(faces, matched_tids, wall_ms=wall_ms, stream_ms=stream_ms)

        if self._held_until_ms is not None:
            live = [tr for tr in self._live_tracks() if not tr.reentry_pending]
            arrived = any(
                self._event_tracks.get(tr.tracker_id) is not tr
                and (tr.zones or tr.pending_crossings or tr.loiter_entered)
                for tr in live
            )
            if arrived:
                # Close the earlier visit before a new arrival can contribute line or loiter triggers.
                closed = {id(tr) for tr in self._event_tracks.values()}
                events.append(self._close_event(wall_ms=wall_ms, stream_ms=stream_ms))
                surviving = [tr for tr in self._tracks.values() if id(tr) in closed]
                self._reset_tracks_for_new_event(
                    surviving, matched_tids, frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms, motion_ms=motion_ms,
                )
            elif live:
                self._held_until_ms = None  # a departed object came back
            else:
                return events  # still waiting; publish no boxes for the empty scene

        self._apply_line_and_loiter_triggers(wall_ms)
        urgent = self._line_loiter_changed()

        # Tracks outside every smart zone only drive events while crossing a line or loitering
        confirmed_active = [
            tr for tr in self._live_tracks() if tr.zones or tr.lines_active or tr.loitering
        ]
        for tr in confirmed_active:
            self._event_tracks[tr.tracker_id] = tr

        if self._event_open and not confirmed_active and self._hold_for_return(wall_ms):
            return events
        # Force-close very long events so Protect + AI Key caption them promptly
        if self._event_open and (wall_ms - self._event_started_ms >= self.max_event_ms or not confirmed_active):
            events.append(self._close_event(wall_ms=wall_ms, stream_ms=stream_ms))
            for tr in self._tracks.values():
                # Per-event descriptor history restarts; ongoing loitering carries into the next event
                tr.lines_crossed.clear()
                tr.loiter_hit = set(tr.loitering)
            # Leave closed every line; zone-less survivors only continue if still loitering
            confirmed_active = [tr for tr in confirmed_active if tr.zones or tr.loitering]
            if not confirmed_active:
                return events
            # Reset best-snapshot state on surviving tracks so the new event never reuses old snapshots
            self._reset_tracks_for_new_event(
                confirmed_active, matched_tids, frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms, motion_ms=motion_ms,
            )
            for tr in confirmed_active:
                self._event_tracks[tr.tracker_id] = tr

        if confirmed_active and not self._event_open:
            self._event_open = True
            self._event_started_ms = wall_ms
            events.append(self._build_payload("enter", confirmed_active, wall_ms=wall_ms, stream_ms=stream_ms))
        elif confirmed_active and (
            urgent
            or wall_ms - self._last_moving_ms >= self.moving_interval_ms
            or any(
                self._published_boxes.get(tr.tracker_id, tr.box_1000) != tr.box_1000
                or self._published_boxes.get(tr.face_tracker_id, tr.face_box_1000) != tr.face_box_1000
                for tr in confirmed_active
                if tr.tracker_id in matched_tids
            )
        ):
            events.append(self._build_payload("moving", confirmed_active, wall_ms=wall_ms, stream_ms=stream_ms))

        return events

    def _descriptor(self, tr: _Track, wall_ms: int, *, use_best: bool = False) -> dict[str, Any]:
        conf_val = tr.best_conf if (use_best and tr.best_conf > 0) else tr.confidence
        box_1000 = tr.best_box_1000 if (use_best and tr.best_conf > 0) else tr.box_1000
        ts_val = tr.best_wall_ms if (use_best and tr.best_wall_ms > 0) else wall_ms
        conf_int = max(1, min(99, round(conf_val * 100)))
        attrs: dict[str, Any] = {"color": None, "faceMask": None, "vehicleType": None}
        if tr.color is not None:
            name, confidence = tr.color
            attrs["color"] = {"confidence": confidence, "val": name}
        if tr.object_type == "vehicle" and tr.vehicle_type:
            attrs["vehicleType"] = {"confidence": conf_int, "val": tr.vehicle_type}
        if use_best:
            line_ids = sorted(tr.lines_crossed)
            loiter_ids = sorted(tr.loiter_hit)
            idle_since = tr.idle_since_ms
        else:
            line_ids = sorted(tr.lines_active)
            loiter_ids = sorted(tr.loitering)
            idle_since = min((tr.loiter_entered[z] for z in tr.loitering if z in tr.loiter_entered), default=0)
        return {
            "attributes": attrs,
            "confidenceLevel": conf_int,
            "coord": [int(v) for v in box_1000],
            "coord3d": [-1, -1],
            "depth": None,
            "duration": max(500, wall_ms - tr.first_seen_ms),
            "firstShownTimeMs": tr.first_seen_ms,
            "idleSinceTimeMs": idle_since,
            "intelligenceZones": [],
            "licensePlate": None,
            "lines": line_ids,
            "loiterZones": loiter_ids,
            "matchedId": None,
            "name": self._plate_for(tr),
            "objectType": tr.object_type,
            "speed": None,
            "stationary": False,
            "timestamp": ts_val,
            "trackerID": int(tr.tracker_id),
            "zones": self._desc_zones(tr),
        }

    def _face_descriptor(self, tr: _Track, wall_ms: int, *, use_best: bool = False) -> dict[str, Any] | None:
        """``objectType: "face"`` descriptor for the face linked to person track ``tr``."""
        face = tr.face
        if face is None or not tr.face_tracker_id:
            return None
        if not use_best and wall_ms - tr.face_seen_ms > self.leave_grace_ms:
            return None  # face no longer visible; the person descriptor carries on alone
        box = face.box_1000() if use_best else tr.face_box_1000
        conf_int = max(1, min(99, round(face.score * 100)))
        return {
            "attributes": {"color": None, "faceMask": face_mask(face.score), "vehicleType": None},
            "confidenceLevel": conf_int,
            "coord": [int(v) for v in box],
            "coord3d": [-1, -1],
            "depth": None,
            "duration": max(500, wall_ms - tr.face_first_ms),
            "firstShownTimeMs": tr.face_first_ms,
            "idleSinceTimeMs": 0,
            "intelligenceZones": [],
            "licensePlate": None,
            "lines": [],
            "loiterZones": [],
            "matchedId": None,
            "name": "",
            "objectType": "face",
            "speed": None,
            "stationary": False,
            "timestamp": tr.face_best_wall_ms if use_best else wall_ms,
            "trackerID": int(tr.face_tracker_id),
            "zones": self._desc_zones(tr),
        }

    def _descriptors(self, tracks: list[_Track], wall_ms: int, *, use_best: bool = False) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # Several tracks commonly share the same best JPEG. Decode it once per payload
        # and cache only the small classification result between events.
        decoded_frame = None
        rgb = None
        for tr in tracks:
            if tr.object_type in {"vehicle", "person"} and tr.color_wall_ms != tr.best_wall_ms:
                tr.color_wall_ms = tr.best_wall_ms
                tr.color = None
                if decoded_frame is not tr.best_frame_bytes:
                    decoded_frame = tr.best_frame_bytes
                    rgb = _decode_rgb(decoded_frame)
                if rgb is not None:
                    classify = classify_vehicle_color if tr.object_type == "vehicle" else classify_person_color
                    tr.color = classify(rgb, tr.best_box_norm)
            out.append(self._descriptor(tr, wall_ms, use_best=use_best))
            face_desc = self._face_descriptor(tr, wall_ms, use_best=use_best)
            if face_desc is not None:
                out.append(face_desc)
        return out

    def _zones_status(self, tracks: list[_Track], edge_type: str, *, use_best: bool = False) -> dict[str, Any]:
        per_zone: dict[int, int] = {}
        for tr in tracks:
            lvl = max(1, min(99, round((tr.best_conf if use_best else tr.confidence) * 100)))
            for zid in self._desc_zones(tr):
                if lvl > per_zone.get(zid, 0):
                    per_zone[zid] = lvl
        if not per_zone:
            if any(not tr.zones for tr in tracks):
                return {}  # line/loiter-only event: report no smart zone activity
            per_zone[1] = 0
        return {str(zid): {"level": lvl, "status": edge_type} for zid, lvl in sorted(per_zone.items())}

    def _build_payload(
        self,
        edge_type: str,
        tracks: list[_Track],
        *,
        wall_ms: int,
        stream_ms: int,
    ) -> dict[str, Any]:
        descriptors = self._descriptors(tracks, wall_ms)
        self._published_boxes = {desc["trackerID"]: tuple(desc["coord"]) for desc in descriptors}
        self._last_moving_ms = wall_ms
        return {
            "deviceID": self.device_id,
            "clockWall": wall_ms,
            "clockStream": stream_ms,
            "clockStreamRate": 1000,
            "edgeType": edge_type,
            "descriptors": descriptors,
            "zonesStatus": self._zones_status(tracks, edge_type),
            "linesStatus": self._lines_status(final=False),
            "loiterZonesStatus": self._loiter_zones_status(final=False),
            "intelligenceZonesStatus": None,
            "tamperStatus": None,
            "smartDetectSnapshots": None,
            "smartDetectSnapshotFullFoV": "",
            "trackerIDAttrMap": None,
        }

    def _continues(self, earlier: _Track, later: _Track) -> bool:
        """Whether ``later`` is plausibly ``earlier`` seen again after the tracker lost it."""
        if earlier.object_type != later.object_type or earlier.last_seen_ms >= later.first_seen_ms:
            return False  # different kinds of object, or both in view at once
        gap_ms = later.first_seen_ms - earlier.last_seen_ms
        if gap_ms > max(_STITCH_GAP_MS, self.reentry_ms):
            return False
        # Geometry first: colors need the best frames decoded.
        if gap_ms > _STITCH_GAP_MS:
            # A longer absence needs a return where the object left, in the same colors.
            if not self._returns_where_it_left(earlier, later.first_box_norm):
                return False
            return (self._similarity(earlier, later) or 0.0) >= _SAME_APPEARANCE
        motion = earlier.motion
        if motion is None or motion.has_left_frame(later.first_motion_ms, earlier.box_norm):
            return False  # it left view; a later arrival is someone else
        # The later track must start next to where the earlier one was last seen or was heading.
        lx, ly, lsize = box_geometry(later.first_box_norm, self.frame_aspect)
        ex, ey = motion.predicted_center(later.first_motion_ms)
        (px, *_), (py, *_) = motion.axes
        motion_gap_ms = max(0, later.first_motion_ms - motion.t_ms)
        reach = (motion.prior.speed * motion_gap_ms / 1000 + 1.0) * math.sqrt(motion.size * lsize)
        distance = min(math.hypot(lx - ex, ly - ey), math.hypot(lx - px, ly - py))
        if not (0.4 <= lsize / motion.size <= 2.5 and distance <= reach):
            return False
        similarity = self._similarity(earlier, later)
        return similarity is None or similarity >= _DIFFERENT_APPEARANCE

    def _leave_tracks(self) -> list[_Track]:
        """This event's objects for the leave payload, with each object's fragments merged into one.

        The merged entry keeps the best snapshot and every fragment's line, loiter, plate and face history.
        """
        tracks = sorted(
            {id(tr): tr for tr in self._event_tracks.values()}.values(),
            key=lambda tr: (tr.first_seen_ms, tr.tracker_id),
        )
        chains: list[list[_Track]] = []
        for tr in tracks:
            # Continue the candidate chain whose last fragment was seen most recently.
            candidates = [chain for chain in chains if self._continues(chain[-1], tr)]
            if candidates:
                max(candidates, key=lambda chain: chain[-1].last_seen_ms).append(tr)
            else:
                chains.append([tr])
        merged = []
        for chain in chains:
            best = max(chain, key=lambda tr: (bool(tr.best_frame_bytes), tr.best_conf))
            if len(chain) > 1:
                faced = max(chain, key=lambda tr: tr.face.quality_score if tr.face is not None else -1)
                plated = max(chain, key=lambda tr: (bool(tr.plate_text), tr.plate_conf))
                best = replace(
                    best,
                    first_seen_ms=min(tr.first_seen_ms for tr in chain),
                    lines_crossed=set().union(*(tr.lines_crossed for tr in chain)),
                    loiter_hit=set().union(*(tr.loiter_hit for tr in chain)),
                    plate_text=plated.plate_text,
                    plate_conf=plated.plate_conf,
                    plate_candidates=list(plated.plate_candidates),
                    **{name: getattr(faced, name) for name in _FACE_FIELDS},
                )
            merged.append(best)
        return merged

    def _reset_tracks_for_new_event(
        self,
        tracks: list[_Track],
        matched_tids: set[int],
        frame_bytes: bytes,
        *,
        wall_ms: int,
        stream_ms: int,
        motion_ms: int,
    ) -> None:
        """Reset per-event history and best-snapshot state on tracks carrying into a new event."""
        for tr in tracks:
            tr.first_seen_ms = wall_ms
            tr.first_box_norm = tr.box_norm
            tr.first_motion_ms = motion_ms
            tr.lines_crossed.clear()
            tr.loiter_hit = set(tr.loitering)
            tr.reset_face()  # a new event publishes a fresh face track
            if tr.tracker_id in matched_tids:
                tr.best_conf = tr.confidence
                tr.best_wall_ms = wall_ms
                tr.best_stream_ms = stream_ms
                tr.best_box_norm = tr.box_norm
                tr.best_box_1000 = tr.box_1000
                tr.best_frame_bytes = frame_bytes
            else:
                tr.best_conf = 0.0
                tr.best_wall_ms = wall_ms
                tr.best_stream_ms = stream_ms
                tr.best_frame_bytes = b""

    def _close_event(self, *, wall_ms: int, stream_ms: int) -> dict[str, Any]:
        """Build the leave payload and reset per-event open/hold state."""
        payload = self._build_leave_payload(wall_ms=wall_ms, stream_ms=stream_ms)
        self._event_open = False
        self._held_until_ms = None
        self._event_tracks.clear()
        self._published_boxes.clear()
        return payload

    def _build_leave_payload(self, *, wall_ms: int, stream_ms: int) -> dict[str, Any]:
        snaps: list[dict[str, Any]] = []
        attr_map: dict[str, dict[str, Any]] = {}
        full_fov_name = ""
        full_fov_w = 0
        full_fov_h = 0

        # Keep top 4 tracks: line crossers / loiterers / packages first, then highest confidence
        ranked = sorted(
            self._leave_tracks(),
            key=lambda t: (
                not (t.lines_crossed or t.loiter_hit or t.object_type == "package"),
                -t.best_conf,
            ),
        )[:4]
        descriptors = self._descriptors(ranked, wall_ms, use_best=True)
        for tr in ranked:
            if not tr.best_frame_bytes:
                continue
            crop_bytes, cw, ch = crop_detection_jpeg(tr.best_frame_bytes, tr.best_box_norm)
            fname = f"smartdetectsnap_zone_{tr.tracker_id}_{tr.best_wall_ms}.jpg"
            self.snapshots.put(fname, crop_bytes)

            if not full_fov_name:
                full_fov_name = f"smartdetectsnap_zone_fullfov_{tr.tracker_id}_{tr.best_wall_ms}.jpg"
                self.snapshots.put(full_fov_name, tr.best_frame_bytes)
                with Image.open(BytesIO(tr.best_frame_bytes)) as full_img:
                    full_fov_w, full_fov_h = full_img.size

            conf_int = max(1, min(99, round(tr.best_conf * 100)))
            x, y, bw, bh = tr.best_box_1000
            plate = self._plate_for(tr)
            snap: dict[str, Any] = {
                "trackerID": int(tr.tracker_id),
                "clockBestWall": tr.best_wall_ms,
                "clockBestMonotonic": tr.best_stream_ms,
                "smartDetectSnapshot": fname,
                "smartDetectSnapshotType": tr.object_type,
                "smartDetectSnapshotWidth": cw,
                "smartDetectSnapshotHeight": ch,
                "smartDetectHeatmap": "",
                "boundingBox": [int(x), int(y), int(bw), int(bh)],
            }
            if plate:
                # Protect's parseSnapshotSmartDetectTypes: vehicle snapshot + name -> licensePlate
                snap["smartDetectSnapshotName"] = plate
            snaps.append(snap)
            entry: dict[str, Any] = {
                "objectType": tr.object_type,
                "confidence": conf_int,
                "zone": self._desc_zones(tr),
                "trackerId": int(tr.tracker_id),
            }
            if tr.color is not None:
                name, confidence = tr.color
                entry["color"] = {"confidence": confidence, "val": name}
            if tr.object_type == "vehicle" and tr.vehicle_type:
                entry["vehicleType"] = {"confidence": conf_int, "val": tr.vehicle_type}
            if plate:
                # VehicleRecognizer: matchedName on a vehicle joins smartDetectObjectGroup vehicle_LPR-<PLATE>
                entry.update(plate_recognition_attrs(tr.object_type, plate, tr.plate_candidates))
            attr_map[str(tr.tracker_id)] = entry
            self._add_face_leave_entries(tr, entry, snaps, attr_map)

        return {
            "deviceID": self.device_id,
            "clockWall": wall_ms,
            "clockStream": stream_ms,
            "clockStreamRate": 1000,
            "edgeType": "leave",
            "descriptors": descriptors,
            "zonesStatus": self._zones_status(ranked, "leave", use_best=True),
            "linesStatus": self._lines_status(final=True),
            "loiterZonesStatus": self._loiter_zones_status(final=True),
            "intelligenceZonesStatus": None,
            "tamperStatus": None,
            "smartDetectSnapshots": snaps or None,
            "smartDetectSnapshotFullFoV": full_fov_name,
            "smartDetectSnapshotFullFoVWidth": full_fov_w,
            "smartDetectSnapshotFullFoVHeight": full_fov_h,
            "trackerIDAttrMap": attr_map or None,
        }

    def _add_face_leave_entries(
        self,
        tr: _Track,
        person_entry: dict[str, Any],
        snaps: list[dict[str, Any]],
        attr_map: dict[str, dict[str, Any]],
    ) -> None:
        """Square face crop snapshot + ``trackerIDAttrMap`` face entry for a linked person track."""
        face = tr.face
        if face is None or not tr.face_tracker_id or face.embedding is None:
            return
        try:
            crop = face.crop_jpeg()
            with Image.open(BytesIO(crop)) as im:
                cw, ch = im.size
            entry = build_face_track_attributes(
                tr.face_tracker_id,
                face,
                linked_person_tracker_id=tr.tracker_id,
                zones=self._desc_zones(tr),
            )
        except Exception as exc:  # a bad face must never drop the person leave event
            LOG.warning("Skipping AI Port face track %s: %s", tr.face_tracker_id, exc)
            return
        fname = f"smartdetectsnap_face_{tr.face_tracker_id}_{tr.face_best_wall_ms}.jpg"
        self.snapshots.put(fname, crop)
        snaps.append(
            {
                "trackerID": int(tr.face_tracker_id),
                "clockBestWall": tr.face_best_wall_ms,
                "clockBestMonotonic": tr.face_best_stream_ms,
                "smartDetectSnapshot": fname,
                "smartDetectSnapshotType": "face",
                "smartDetectSnapshotWidth": cw,
                "smartDetectSnapshotHeight": ch,
                "smartDetectHeatmap": "",
                "boundingBox": [int(v) for v in face.box_1000()],
            }
        )
        attr_map[str(tr.face_tracker_id)] = entry
        person_entry["associatedFaceTrackerID"] = int(tr.face_tracker_id)
