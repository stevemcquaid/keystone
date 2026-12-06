"""Google Coral Edge TPU object detector for the AI Port, with a YOLOX fallback.

The Edge TPU only runs int8 models compiled for it, through the TensorFlow Lite / LiteRT
runtime and the ``libedgetpu`` delegate, so it cannot be an ONNX Runtime provider. This
backend uses Coral's Apache-2.0 SSD MobileNet v2 (COCO, 300x300) and feeds the same
``Detection`` objects, thresholds and Protect class mapping as ``YoloxDetector``.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .aiport_detector import (
    Detection,
    YoloxDetector,
    _download_verified,
    finalize_detections,
)

LOG = logging.getLogger(__name__)

_BASE_URL = "https://raw.githubusercontent.com/google-coral/test_data/master/"
# (file name, SHA-256) for the Edge TPU build and the identical uncompiled CPU model.
CORAL_MODEL_FILES: dict[bool, tuple[str, str]] = {
    True: (
        "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
        "b94e2d58222c32f31062c7604e10488e2aba9259ab77462039476a3ba4597fef",
    ),
    False: (
        "ssd_mobilenet_v2_coco_quant_postprocess.tflite",
        "42fb3d70ffb7bb37dd518f730f7be784b831c2078f30c497d0019cc2e987fa26",
    ),
}

# Class index of Coral's coco_labels.txt (COCO ids minus one, with gaps) -> Protect objectType
# and optional vehicleType, matching the YOLOX mapping.
_CORAL_TO_PROTECT: dict[int, tuple[str, str | None]] = {
    0: ("person", None),
    1: ("vehicle", "bike"),
    2: ("vehicle", "car"),
    3: ("vehicle", "motorcycle"),
    5: ("vehicle", "bus"),
    7: ("vehicle", "truck"),
    15: ("animal", None),  # bird
    16: ("animal", None),  # cat
    17: ("animal", None),  # dog
    18: ("animal", None),  # horse
    19: ("animal", None),  # sheep
    20: ("animal", None),  # cow
    22: ("animal", None),  # bear
}

_INPUT_SIZE = 300
# After the Edge TPU fails or is unplugged, YOLOX serves detections and the TPU is retried this
# often, so a replugged accelerator is picked up without restarting Keystone.
_TPU_RETRY_S = 60.0


class _TpuError(RuntimeError):
    """The interpreter or Edge TPU failed while running a frame (not a bad input image)."""


def _edgetpu_library() -> str:
    return "libedgetpu.1.dylib" if sys.platform == "darwin" else "libedgetpu.so.1"


def _import_interpreter() -> tuple[Any, Any]:
    """Return (Interpreter, load_delegate) from whichever LiteRT/TFLite package is installed."""
    for module in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            mod = __import__(module, fromlist=["Interpreter", "load_delegate"])
        except ImportError:
            continue
        return mod.Interpreter, mod.load_delegate
    raise RuntimeError(
        "A TensorFlow Lite runtime is required for the Coral backend: "
        "pip install 'keystone[coral]'"
    )


def coral_runtime_available() -> bool:
    try:
        _import_interpreter()
    except RuntimeError:
        return False
    return True


class CoralDetector:
    """Thread-safe Edge TPU detector with the same interface as ``YoloxDetector``.

    Falls back to ``fallback`` (YOLOX on ONNX Runtime) when the TPU, its driver or the
    runtime is unavailable, and retries the TPU periodically.
    """

    variant = "ssd_mobilenet_v2"

    def __init__(
        self,
        *,
        model_dir: Path,
        auto_download: bool = True,
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        device: str = "",
        threads: int = 1,
        edgetpu: bool = True,
        fallback: YoloxDetector | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.auto_download = auto_download
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = device.strip()
        self.threads = max(1, threads)
        self.edgetpu = edgetpu
        self.fallback = fallback

        self._interpreter: Any = None
        self._input_index = 0
        self._output_indices: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._invoke_lock = threading.Lock()
        self._load_lock = asyncio.Lock()
        self._retry_at = 0.0
        self.last_error = ""

    @property
    def model_path(self) -> Path:
        return self.model_dir / CORAL_MODEL_FILES[self.edgetpu][0]

    @property
    def active_provider(self) -> str:
        if self._interpreter is not None:
            return "EdgeTPU" if self.edgetpu else "TFLiteCPU"
        if self.fallback is not None and self.last_error:
            return f"{self.fallback.active_provider} (Edge TPU unavailable)"
        return "unloaded"

    async def prepare(self) -> None:
        async with self._load_lock:
            if self._interpreter is not None:
                return
            if self.last_error and time.monotonic() < self._retry_at:
                await self._prepare_fallback()
                return
            try:
                await asyncio.to_thread(self._load_sync)
            except Exception as exc:
                self._record_failure(f"Edge TPU unavailable: {exc}")
                await self._prepare_fallback()

    async def _prepare_fallback(self) -> None:
        if self.fallback is None:
            raise RuntimeError(self.last_error)
        await self.fallback.prepare()

    def _record_failure(self, message: str) -> None:
        self.last_error = message
        self._retry_at = time.monotonic() + _TPU_RETRY_S
        if self.fallback is None:
            LOG.error("%s", message)
        else:
            LOG.warning("%s; using %s on CPU/GPU, retrying in %.0fs", message,
                        self.fallback.variant, _TPU_RETRY_S)

    def _load_sync(self) -> None:
        Interpreter, load_delegate = _import_interpreter()
        self.model_dir.mkdir(parents=True, exist_ok=True)
        name, sha256 = CORAL_MODEL_FILES[self.edgetpu]
        if not self.model_path.is_file():
            if not self.auto_download:
                raise FileNotFoundError(f"Coral model missing: {self.model_path}")
            LOG.info("Downloading Apache-2.0 SSD MobileNet v2 model -> %s", self.model_path)
            _download_verified(_BASE_URL + name, self.model_path, sha256)

        kwargs: dict[str, Any] = {"model_path": str(self.model_path)}
        if self.edgetpu:
            options = {"device": self.device} if self.device else {}
            kwargs["experimental_delegates"] = [load_delegate(_edgetpu_library(), options)]
        else:
            kwargs["num_threads"] = self.threads
        interpreter = Interpreter(**kwargs)
        interpreter.allocate_tensors()

        inp = interpreter.get_input_details()[0]
        if tuple(inp["shape"][1:3]) != (_INPUT_SIZE, _INPUT_SIZE) or inp["dtype"] != np.uint8:
            raise RuntimeError(f"Unexpected Coral model input {inp['shape']} {inp['dtype']}")
        # TFLite_Detection_PostProcess emits boxes, classes, scores, count in that order.
        outs = sorted(interpreter.get_output_details(), key=lambda o: o["index"])
        if len(outs) != 4 or outs[0]["shape"][-1] != 4:
            raise RuntimeError("Unexpected Coral model outputs; expected SSD post-processed boxes")
        self._input_index = inp["index"]
        self._output_indices = tuple(o["index"] for o in outs)  # type: ignore[assignment]
        self._interpreter = interpreter
        self.last_error = ""
        LOG.info("Loaded SSD MobileNet v2 detector from %s (provider=%s)",
                 self.model_path, self.active_provider)

    async def detect(self, image_bytes: bytes) -> list[Detection]:
        await self.prepare()
        if self._interpreter is None:
            assert self.fallback is not None
            return await self.fallback.detect(image_bytes)
        try:
            return await asyncio.to_thread(self._detect_sync, image_bytes)
        except _TpuError as exc:
            if self.fallback is None:
                raise
            self._interpreter = None
            self._record_failure(f"Edge TPU inference failed: {exc}")
            return await self.fallback.detect(image_bytes)

    def _detect_sync(self, image_bytes: bytes) -> list[Detection]:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            orig_w, orig_h = rgb.size
            if orig_w <= 0 or orig_h <= 0:
                return []
            blob = np.asarray(
                rgb.resize((_INPUT_SIZE, _INPUT_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8
            )[None, ...]

        interpreter = self._interpreter
        try:
            with self._invoke_lock:
                interpreter.set_tensor(self._input_index, blob)
                interpreter.invoke()
                boxes, classes, scores, count = (
                    np.array(interpreter.get_tensor(i)) for i in self._output_indices
                )
        except Exception as exc:
            raise _TpuError(str(exc)) from exc
        n = int(count.reshape(-1)[0])
        boxes, classes, scores = boxes[0][:n], classes[0][:n].astype(np.int64), scores[0][:n]
        keep = scores >= self.confidence_threshold
        if not np.any(keep):
            return []
        boxes, classes, scores = boxes[keep], classes[keep], scores[keep]
        # Normalized [ymin, xmin, ymax, xmax] -> pixel [x1, y1, x2, y2].
        boxes_xyxy = np.stack(
            (
                np.clip(boxes[:, 1], 0.0, 1.0) * orig_w,
                np.clip(boxes[:, 0], 0.0, 1.0) * orig_h,
                np.clip(boxes[:, 3], 0.0, 1.0) * orig_w,
                np.clip(boxes[:, 2], 0.0, 1.0) * orig_h,
            ),
            axis=1,
        )
        return finalize_detections(
            boxes_xyxy,
            scores,
            classes,
            class_map=_CORAL_TO_PROTECT,
            frame_size=(orig_w, orig_h),
            nms_threshold=self.nms_threshold,
        )
