"""Coral Edge TPU detector backend, tested with a fake TFLite interpreter (no TPU needed)."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from keystone import aiport_coral, hw_probe
from keystone.aiport import AiPortService
from keystone.aiport_coral import CORAL_MODEL_FILES, CoralDetector
from keystone.config import Config, load_config


def _jpeg(size: tuple[int, int] = (640, 360)) -> bytes:
    out = BytesIO()
    Image.new("RGB", size, "gray").save(out, format="JPEG")
    return out.getvalue()


class FakeInterpreter:
    """Mimics a TFLite interpreter running Coral's post-processed SSD MobileNet v2."""

    instances: list[FakeInterpreter] = []
    detections: list[tuple[float, float, float, float, int, float]] = []  # ymin xmin ymax xmax cls score
    fail_invoke = False

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.input: np.ndarray | None = None
        FakeInterpreter.instances.append(self)

    def allocate_tensors(self) -> None:
        pass

    def get_input_details(self) -> list[dict[str, Any]]:
        return [{"index": 7, "shape": np.array([1, 300, 300, 3]), "dtype": np.uint8}]

    def get_output_details(self) -> list[dict[str, Any]]:
        # Deliberately out of order: the detector must sort by tensor index.
        return [
            {"index": 13, "shape": np.array([1])},
            {"index": 10, "shape": np.array([1, 20, 4])},
            {"index": 12, "shape": np.array([1, 20])},
            {"index": 11, "shape": np.array([1, 20])},
        ]

    def set_tensor(self, index: int, value: np.ndarray) -> None:
        assert index == 7 and value.shape == (1, 300, 300, 3) and value.dtype == np.uint8

    def invoke(self) -> None:
        if FakeInterpreter.fail_invoke:
            raise RuntimeError("Edge TPU device lost")

    def get_tensor(self, index: int) -> np.ndarray:
        dets = FakeInterpreter.detections
        boxes = np.zeros((1, 20, 4), dtype=np.float32)
        classes = np.zeros((1, 20), dtype=np.float32)
        scores = np.zeros((1, 20), dtype=np.float32)
        for i, (ymin, xmin, ymax, xmax, cls, score) in enumerate(dets):
            boxes[0, i] = (ymin, xmin, ymax, xmax)
            classes[0, i], scores[0, i] = cls, score
        return {
            10: boxes, 11: classes, 12: scores, 13: np.array([len(dets)], dtype=np.float32),
        }[index]


@pytest.fixture(autouse=True)
def fake_runtime(monkeypatch: pytest.MonkeyPatch):
    FakeInterpreter.instances = []
    FakeInterpreter.detections = []
    FakeInterpreter.fail_invoke = False
    delegates: list[tuple[str, dict[str, str]]] = []

    def load_delegate(library: str, options: dict[str, str] | None = None) -> str:
        delegates.append((library, options or {}))
        return "delegate"

    monkeypatch.setattr(aiport_coral, "_import_interpreter", lambda: (FakeInterpreter, load_delegate))
    return delegates


class FakeFallback:
    variant = "yolox_m"
    active_provider = "CPUExecutionProvider"

    def __init__(self) -> None:
        self.prepared = 0
        self.detected = 0

    async def prepare(self) -> None:
        self.prepared += 1

    async def detect(self, image_bytes: bytes) -> list[Any]:
        self.detected += 1
        return []


def _detector(tmp_path: Path, **kwargs: Any) -> CoralDetector:
    model = tmp_path / CORAL_MODEL_FILES[True][0]
    model.write_bytes(b"stub")
    return CoralDetector(model_dir=tmp_path, auto_download=False, **kwargs)


def test_model_pins_are_sha256():
    for name, digest in CORAL_MODEL_FILES.values():
        assert name.endswith(".tflite")
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert len({digest for _, digest in CORAL_MODEL_FILES.values()}) == 2


async def test_decodes_boxes_classes_and_scores(tmp_path: Path, fake_runtime):
    FakeInterpreter.detections = [
        (0.25, 0.10, 0.75, 0.30, 0, 0.90),  # person
        (0.40, 0.50, 0.60, 0.90, 2, 0.80),  # car
        (0.41, 0.52, 0.61, 0.92, 7, 0.60),  # truck over the car: per-type NMS keeps the car
        (0.10, 0.10, 0.20, 0.20, 17, 0.70),  # dog -> animal
        (0.10, 0.60, 0.30, 0.70, 0, 0.30),  # person below the threshold
        (0.50, 0.50, 0.90, 0.90, 62, 0.95),  # tv: not a Protect class
    ]
    det = _detector(tmp_path, confidence_threshold=0.5, device="pci:1")
    found = await det.detect(_jpeg())

    by_type = {d.object_type: d for d in found}
    assert sorted(d.object_type for d in found) == ["animal", "person", "vehicle"]
    person = by_type["person"]
    # Output order is [ymin, xmin, ymax, xmax]; Protect wants [x, y, w, h] in 0..1000.
    assert person.box_1000 == (100, 250, 200, 500)
    assert person.box_norm == pytest.approx((0.10, 0.25, 0.30, 0.75))
    assert by_type["vehicle"].vehicle_type == "car"
    assert by_type["vehicle"].confidence == pytest.approx(0.80)
    assert det.active_provider == "EdgeTPU"
    assert fake_runtime == [("libedgetpu.so.1", {"device": "pci:1"})]
    assert FakeInterpreter.instances[0].kwargs["experimental_delegates"] == ["delegate"]


async def test_cpu_reference_model_has_no_delegate(tmp_path: Path, fake_runtime):
    (tmp_path / CORAL_MODEL_FILES[False][0]).write_bytes(b"stub")
    det = CoralDetector(model_dir=tmp_path, auto_download=False, edgetpu=False, threads=3)
    await det.detect(_jpeg())
    assert fake_runtime == []
    assert FakeInterpreter.instances[0].kwargs["num_threads"] == 3
    assert det.active_provider == "TFLiteCPU"


async def test_falls_back_to_yolox_when_tpu_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def missing(*_a: Any, **_k: Any):
        raise ValueError("Failed to load delegate from libedgetpu.so.1")

    monkeypatch.setattr(
        aiport_coral, "_import_interpreter", lambda: (FakeInterpreter, missing)
    )
    fallback = FakeFallback()
    det = _detector(tmp_path, fallback=fallback)  # type: ignore[arg-type]
    await det.prepare()
    assert fallback.prepared == 1
    assert "Failed to load delegate" in det.last_error
    assert det.active_provider == "CPUExecutionProvider (Edge TPU unavailable)"
    await det.detect(_jpeg())
    assert fallback.detected == 1

    # Within the retry window the TPU is not reopened on every frame.
    attempts = len(FakeInterpreter.instances)
    await det.detect(_jpeg())
    assert len(FakeInterpreter.instances) == attempts

    # After the window, a replugged TPU is picked up again.
    monkeypatch.setattr(
        aiport_coral, "_import_interpreter", lambda: (FakeInterpreter, lambda *_a, **_k: "d")
    )
    det._retry_at = 0.0
    await det.detect(_jpeg())
    assert det.active_provider == "EdgeTPU"
    assert det.last_error == ""
    assert fallback.detected == 2


async def test_no_fallback_raises_when_tpu_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def missing() -> Any:
        raise RuntimeError("A TensorFlow Lite runtime is required")

    monkeypatch.setattr(aiport_coral, "_import_interpreter", missing)
    det = _detector(tmp_path)
    with pytest.raises(RuntimeError, match="TensorFlow Lite runtime"):
        await det.detect(_jpeg())


async def test_inference_failure_switches_to_fallback(tmp_path: Path):
    fallback = FakeFallback()
    det = _detector(tmp_path, fallback=fallback)  # type: ignore[arg-type]
    await det.detect(_jpeg())
    assert det.active_provider == "EdgeTPU"

    FakeInterpreter.fail_invoke = True
    assert await det.detect(_jpeg()) == []
    assert fallback.detected == 1
    assert "inference failed" in det.last_error
    assert det.active_provider.endswith("(Edge TPU unavailable)")


async def test_undecodable_frame_does_not_drop_the_tpu(tmp_path: Path):
    fallback = FakeFallback()
    det = _detector(tmp_path, fallback=fallback)  # type: ignore[arg-type]
    await det.prepare()
    with pytest.raises(OSError):
        await det.detect(b"not an image")
    assert det.active_provider == "EdgeTPU"
    assert fallback.detected == 0


async def test_missing_model_without_download_uses_fallback(tmp_path: Path):
    fallback = FakeFallback()
    det = CoralDetector(
        model_dir=tmp_path / "empty", auto_download=False, fallback=fallback  # type: ignore[arg-type]
    )
    await det.detect(_jpeg())
    assert "Coral model missing" in det.last_error
    assert fallback.detected == 1


def test_real_runtime_import_error_is_actionable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.undo()
    for name in ("ai_edge_litert", "ai_edge_litert.interpreter",
                 "tflite_runtime", "tflite_runtime.interpreter"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(RuntimeError, match=r"keystone\[coral\]"):
        aiport_coral._import_interpreter()
    assert aiport_coral.coral_runtime_available() is False


@pytest.mark.parametrize("backend", ["tpu", "openvino"])
def test_config_rejects_unknown_backend(tmp_path: Path, backend: str):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(f"aiport:\n  detector_backend: {backend}\n")
    with pytest.raises(ValueError, match="detector_backend"):
        load_config(cfg_file, use_env=False)


@pytest.mark.parametrize("device", ["gpu", "usb:", "pci:x", "usb0"])
def test_config_rejects_bad_coral_device(tmp_path: Path, device: str):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(f"aiport:\n  coral_device: '{device}'\n")
    with pytest.raises(ValueError, match="coral_device"):
        load_config(cfg_file, use_env=False)


def test_config_defaults_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    empty = tmp_path / "empty.yaml"
    empty.write_text("{}\n")
    cfg = load_config(empty, use_env=False)
    assert cfg.aiport.detector_backend == "onnx"
    assert Path(cfg.aiport.coral_model_dir) == cfg.state_dir / "models" / "coral"

    monkeypatch.setenv("KEYSTONE_AIPORT_DETECTOR_BACKEND", "Coral")
    monkeypatch.setenv("KEYSTONE_AIPORT_CORAL_DEVICE", "USB:0")
    cfg = load_config(empty)
    assert cfg.aiport.detector_backend == "coral"
    assert cfg.aiport.coral_device == "usb:0"


def test_service_builds_coral_detector_with_yolox_fallback(tmp_path: Path):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.detector_backend = "coral"
    cfg.aiport.coral_device = "usb"
    cfg.aiport.detector_variant = "yolox_tiny"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64)
    assert isinstance(svc.detector, CoralDetector)
    assert svc.detector.device == "usb"
    assert svc.detector.fallback.variant == "yolox_tiny"

    cfg.aiport.detector_backend = "onnx"
    assert not isinstance(AiPortService(cfg, expected_fingerprint="0" * 64).detector, CoralDetector)


def test_probe_coral_devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    usb = tmp_path / "usb"
    for name, ids in {
        "1-2": ("1a6e", "089a"),  # before firmware load
        "1-3": ("18d1", "9302"),  # after
        "1-4": ("046d", "c52b"),  # unrelated
    }.items():
        (usb / name).mkdir(parents=True)
        (usb / name / "idVendor").write_text(ids[0] + "\n")
        (usb / name / "idProduct").write_text(ids[1] + "\n")
    monkeypatch.setattr(hw_probe, "_USB_SYSFS", usb)
    monkeypatch.setattr(sys, "platform", "linux")
    assert hw_probe.probe_coral_devices()[:2] == ("usb:1-2", "usb:1-3")
