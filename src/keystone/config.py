"""Configuration schema and YAML/environment loader."""

from __future__ import annotations

import hashlib
import math
import os
import re
import secrets
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .brand import DEFAULT_HOSTNAME, env_var
from .homebrew import resolve_tool
from .hw_probe import DEFAULT_VAAPI_DEVICE
from .peer_networks import normalize_trusted_peers


def detect_local_ip(target_host: str = "192.168.1.1") -> str:
    """Best-effort detection of the LAN IPv4 address used to reach the controller."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((target_host, 7442))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def generate_unicast_mac() -> str:
    """Generate a locally administered unicast MAC (12 uppercase hex chars, no separators)."""
    raw = bytearray(secrets.token_bytes(6))
    raw[0] = (raw[0] | 0x02) & 0xFE  # locally administered, unicast
    return raw.hex().upper()


def normalize_mac(mac: str) -> str:
    cleaned = mac.replace(":", "").replace("-", "").strip().upper()
    if len(cleaned) != 12 or any(c not in "0123456789ABCDEF" for c in cleaned):
        raise ValueError(f"Invalid MAC address: {mac!r}")
    if int(cleaned[:2], 16) & 1:
        raise ValueError(f"MAC address must be unicast: {mac!r}")
    return cleaned


def normalize_camera_id(camera_id: str) -> str:
    """Normalize a Protect camera ID for comparison."""
    return camera_id.replace(":", "").replace("-", "").strip().upper()


CONTROL_PROFILES = ("device-service", "ucp4")
PROTECT_API_PORT = 443


@dataclass
class ControllerConfig:
    host: str = "192.168.1.1"
    control_port: int = 7442
    search_port: int = 7443
    media_port: int = 7444
    control_profile: str = "device-service"  # "device-service" (Protect 7.3+) or "ucp4"
    control_fingerprint: str = ""
    search_fingerprint: str = ""
    auto_pin_tls: bool = True  # Trust-on-first-use if fingerprint not pinned yet
    trusted_peers: list[str] = field(default_factory=list)
    api_key: str = field(default="", repr=False)  # Optional Protect integration API key for camera names
    api_fingerprint: str = ""  # UniFi OS HTTPS (443) can use a different cert from Protect


@dataclass
class DeviceConfig:
    enabled: bool = True  # Set false for standalone AI-Port-only instances (no AI Key or PostgreSQL)
    hostname: str = DEFAULT_HOSTNAME
    model: str = "UP-AI-KEY"
    sysid: str = "0xa5f0"
    firmware_version: str = "2.2.8"
    mac: str = ""  # Auto-generated and persisted in state_dir if blank
    advertise_ip: str = ""  # Auto-detected toward controller.host if blank
    bind_host: str = "0.0.0.0"
    mgmt_port: int = 8080
    mgmt_use_tls: bool = True
    discovery_enabled: bool = True
    discovery_port: int = 10001
    discovery_controller_port: int = 0  # Optional cross-VLAN Protect UDP discovery port (from ss -ulpn)
    username: str = "ubnt"
    password: str = "ubnt"  # Factory enrollment password; Protect rotates on adoption
    sync_postgres_password: bool = False  # Sync rotated password to local PG 'unifi-protect' role
    psql_path: str = ""  # Optional override for the PostgreSQL client executable
    postgres_admin_url: str = ""  # Optional libpq DSN for psql sync (e.g. Docker Compose pgvector)


@dataclass
class VisionConfig:
    provider: str = "ollama"  # "ollama", "openai", "openai-compatible", "anthropic", "disabled"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3.5:9b"
    api_key: str = ""
    keep_alive: str = "30m"
    timeout_seconds: float = 75.0
    max_tokens: int = 220
    reasoning_max_tokens: int = 2048  # Retry budget when reasoning uses up max_tokens (0 disables)
    num_ctx: int = 4096
    max_image_side: int = 960
    max_frames: int = 3
    frame_layout: str = "separate"  # "separate" | "strip" | "hybrid"
    max_concurrency: int = 1
    process_past_deadline: bool = True
    custom_prompt: str = ""
    cross_camera_context_seconds: int = 90  # 0 disables cross-camera context sharing
    cross_camera_min_similarity: float = 0.62
    cross_camera_relaxed_similarity: float = 0.35  # Cross-view / lighting-shift floor for VLM-verified context
    cross_camera_max_sightings: int = 3  # Max chronological cross-camera sightings injected into the prompt
    extra_body: dict[str, Any] = field(default_factory=dict)
    reasoning_first: bool = False
    language: str = ""
    multimodal_content_order: str = "text-first"  # "text-first" | "image-first"
    structured_output: str = "json_object"  # "json_object" | "json_schema" | "none"
    caption_object_types: list[str] = field(default_factory=list)
    allowed_cameras: list[str] = field(default_factory=list)

    def allows_camera(self, camera_id: str | None) -> bool:
        if not self.allowed_cameras:
            return True
        normalized = normalize_camera_id(camera_id or "")
        return bool(normalized) and any(
            normalize_camera_id(allowed) == normalized for allowed in self.allowed_cameras
        )

    @property
    def captions_enabled(self) -> bool:
        return self.provider.lower() != "disabled" and bool(self.model)

    @property
    def localized_description_language(self) -> str:
        """Return the configured language, or an empty string for default English behavior."""
        language = (self.language or "").strip()
        return "" if language.casefold() in {"english", "en"} else language

    def resolved_api_key(self) -> str:
        key = str(self.api_key)
        if not key.startswith("${"):
            return key
        ref = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", key)
        if not ref:
            raise ValueError("vision.api_key requires a reference in the form ${VAR}")
        name = ref.group(1)
        value = os.environ.get(name, "")
        if not value.strip():
            raise ValueError(f"vision.api_key references unset or empty environment variable {name}")
        return value


@dataclass
class AccelerationConfig:
    """Hardware acceleration for ONNX inference and AI Port video decode."""

    provider: str = "auto"  # "auto" | "cpu" | "openvino" | "coreml" | "cuda" | "migraphx"
    cpu_models: list[str] = field(default_factory=list)  # Per-model overrides by inference label
    openvino_device: str = "AUTO:GPU,CPU"  # "GPU" | "NPU" | "CPU" | "AUTO:GPU,CPU" | "AUTO:NPU,GPU,CPU"
    openvino_cache_dir: str = ""  # Defaults to <state_dir>/ov_cache
    openvino_precision: str = "FP16"  # "FP16" | "FP32" | "ACCURACY" (applied on GPU/NPU)
    # Pass OpenVINO's GPU_ENABLE_LARGE_ALLOCATIONS=YES on GPU sessions so OpenCL USM
    # buffers bypass Intel NEO's 16 MiB device USM pool, preventing xe CCS page-fault
    # CAT errors on Intel Xe2/Xe3 GPUs. Ignored on CPU/NPU-only configs.
    openvino_gpu_large_allocations: bool = True
    coreml_compute_units: str = "CPUAndNeuralEngine"
    coreml_model_format: str = "MLProgram"
    coreml_cache_dir: str = ""  # Defaults to <state_dir>/coreml_cache
    migraphx_precision: str = "FP32"  # "FP16" | "FP32"
    migraphx_cache_dir: str = ""  # Defaults to <state_dir>/migraphx_cache
    ffmpeg_hwaccel: str = "auto"  # "none" | "auto" | "vaapi" | "videotoolbox"
    ffmpeg_device: str = DEFAULT_VAAPI_DEVICE
    # When the GPU context is lost (e.g. an Intel xe engine reset), exit so systemd/Docker
    # restart Keystone with a fresh one. After gpu_loss_max_restarts such restarts within
    # gpu_loss_window_minutes, start on the CPU instead to avoid a restart loop.
    restart_on_gpu_loss: bool = True
    gpu_loss_max_restarts: int = 3
    gpu_loss_window_minutes: int = 30
    enabled: bool = True


@dataclass
class CameraContextConfig:
    name: str = ""
    hint: str = ""


@dataclass
class EmbeddingsConfig:
    enabled: bool = True
    backend: str = "clip"  # "clip" (CLIP ViT-L/14 ONNX, 768-dim) or "ollama" (nomic-embed-text)
    model: str = "openai-vit-l-14"
    model_dir: str = ""  # Defaults to the profile's directory under <state_dir>/models
    auto_download: bool = True
    hf_repo: str = ""  # Defaults to the selected model profile's repository
    # CLIP ONNX weights: fp32 (default) | int8 (recommended for 2-4 GiB hosts) | fp16 | uint8 | q4 | q4f16
    quantization: str = "fp32"
    coreai_vision_model: str = ""  # Optional ViT-L/14 .aimodel package on Apple Silicon
    coreai_python: str = ""  # Optional separate Python environment with coreai-core
    lazy_text_model: bool = True  # Load the CLIP text encoder on the first text query, not at startup
    text_model_idle_unload_seconds: int = 0  # >0 unloads the idle text encoder again (lazy mode only)
    threads: int = 4
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "nomic-embed-text"
    # Opt-in: lets Protect 7.3.74+ backfill Find Anything embeddings for historical events.
    retroactive_processing: bool = False
    # Max retroactive (multipleImages) jobs held at once; live jobs use a separate queue.
    retroactive_max_queued: int = 32
    # Optional pause after each retroactive event so low-power hosts keep CPU headroom.
    retroactive_batch_delay_ms: int = 0
    reverification: bool = True
    max_objects_per_event: int = 8


@dataclass
class FacesConfig:
    """Local face detection and recognition against a known-faces gallery."""

    enabled: bool = False
    gallery_dir: str = ""  # Defaults to <state_dir>/faces (<gallery_dir>/<Person Name>/*.jpg)
    model_dir: str = ""  # Defaults to <state_dir>/models/face
    auto_download: bool = True
    detector: str = "scrfd_2.5g"  # scrfd_2.5g | scrfd_500m | yunet
    recognizer: str = "w600k_r50"  # w600k_r50 | w600k_mbf | sface
    threads: int = 2
    det_size: int = 640
    min_det_score: float = 0.6
    min_face_px: int = 40  # Minimum face box short side (source pixels) to attempt matching
    min_reference_face_px: int = 64
    min_sharpness: float = 15.0  # Laplacian variance of the native-resolution face crop
    max_yaw: float = 0.75  # Reject near-profile faces (0 = frontal)
    min_similarity: float = 0.45  # Combined (top-k mean + centroid)/2 cosine score
    min_margin: float = 0.10  # Required gap to the runner-up identity
    top_k: int = 3
    max_faces_per_frame: int = 8
    max_frames: int = 6  # Frames scanned per event (Protect thumbnails first, then VLM frames)
    frame_max_side: int = 2560  # Decode frames at up to this size (no upscaling) when enabled
    refresh_interval_seconds: float = 60.0
    propagate: bool = True
    propagation_seconds: int = 90
    propagation_min_similarity: float = 0.85  # CLIP person-crop similarity to inherit a name (fail-safe)
    propagation_min_margin: float = 0.05
    propagation_companion_min_similarity: float = 0.40  # Companion-object CLIP floor when unambiguous
    # Native UniFi Protect Face Recognition: AI Key supportFaceRecognition (legacy G4/G5 cameras)
    # and AI Port "face" smart detections (paired ONVIF cameras), sharing the same SCRFD + ArcFace
    # models. Works with an empty gallery: Protect's own Known Faces UI manages the names.
    native_protect: bool = True


@dataclass
class EnhanceConfig:
    """Protect Face Image Enhancement (``enhanceImage``) served locally."""

    enabled: bool = False
    backend: str = "gfpgan"  # "gfpgan" (GFPGAN v1.4 ONNX, ~340 MB) | "pillow" (zero-download)
    model_dir: str = ""  # Defaults to <state_dir>/models/gfpgan
    auto_download: bool = True
    preload: bool = False  # Load the model at startup instead of on the first enhanceImage
    threads: int = 2
    max_output_side: int = 512  # Long side of the JPEG stored in Protect's enhancedImages
    jpeg_quality: int = 92
    idle_unload_seconds: int = 300  # 0 keeps the model resident once loaded


@dataclass
class SttConfig:
    """Native Protect Speech-to-Text (featureFlag supportTts / speechToText command)."""

    enabled: bool = False  # Off by default: avoids surprise model downloads and RAM use
    backend: str = "onnx"  # "onnx" (local Whisper via onnxruntime) | "openai" (/v1/audio/transcriptions)
    model: str = "whisper-base"  # onnx: whisper-tiny | whisper-base | whisper-small; openai: server model id
    quantization: str = "int8"  # onnx only: int8 (default, ~77 MB for base) | fp32
    model_dir: str = ""  # Defaults to <state_dir>/models/<model>
    auto_download: bool = True
    language: str = ""  # "" / "auto" = detect per 30 s window, or an ISO code such as "en"
    threads: int = 2
    base_url: str = ""  # openai backend, e.g. http://127.0.0.1:8000/v1
    api_key: str = ""
    timeout_seconds: float = 90.0
    max_audio_seconds: float = 120.0
    cuda_encoder: bool = False  # Requires fp32 and acceleration.provider: cuda


@dataclass
class LprConfig:
    """Local license plate recognition (YOLOX plate detector + fast-plate-ocr) for native Protect LPR."""

    enabled: bool = False  # Off by default: avoids surprise model downloads (~25 MB) and CPU use
    native_protect: bool = True  # Advertise supportLicensePlateRecognition / AI Port "licensePlate"
    detector: str = "yolox_tiny"  # yolox_tiny (open-lpr, 20 MB) | yolox_s (Autolane US plates, 36 MB)
    ocr_model: str = "cct_s_v2"  # cct_s_v2 (5 MB) | cct_xs_v2 (3 MB) fast-plate-ocr global models
    model_dir: str = ""  # Defaults to <state_dir>/models/lpr
    auto_download: bool = True
    threads: int = 2
    min_det_score: float = 0.45
    min_ocr_confidence: float = 0.65
    min_plate_chars: int = 3
    max_plate_chars: int = 10
    min_plate_px: int = 24  # Minimum plate box short side (source pixels)
    max_frames: int = 6  # Frames scanned per AI Key event


@dataclass
class NotifierConfig:
    webhook_url: str = ""
    webhook_headers: dict[str, str] = field(default_factory=dict)
    mqtt_host: str = ""
    mqtt_port: int = 1883
    mqtt_username: str = ""
    mqtt_password: str = ""
    mqtt_topic_prefix: str = "keystone"


@dataclass
class WebConfig:
    enabled: bool = True
    bind_host: str = "127.0.0.1"
    port: int = 8088
    allowed_clients: list[str] = field(default_factory=list)  # Empty allows any client


MIN_ANALYZE_WIDTH = 320


DEFAULT_AUDIO_VAD_MIN_DBFS = -45.0
DEFAULT_AUDIO_VAD_YAMNET_THRESHOLD = 0.20
DEFAULT_AUDIO_ALARMS_MIN_DBFS = -42.0
CORAL_BACKENDS = ("onnx", "coral")


@dataclass
class AiPortConfig:
    enabled: bool = False
    hostname: str = f"{DEFAULT_HOSTNAME}-aiport"
    model: str = "UP AI PORT X"  # Supports up to 10x 1080p ONVIF cameras (3.0 capacity pts)
    sysid: str = "0xa5f5"
    firmware_version: str = "5.0.0"
    mac: str = ""  # Auto-generated and persisted under <state_dir>/aiport if blank
    bind_host: str = ""  # Optional dedicated bind IP for :443 (defaults to device.bind_host)
    advertise_ip: str = ""  # Optional dedicated LAN IP advertised to Protect (defaults to device.advertise_ip)
    mgmt_port: int = 443
    mgmt_use_tls: bool = True
    # Pull paired UniFi cameras (UiStreamControl) from Protect's RTSPS restream on TCP 7441
    # instead of plain RTSP on 7447. Protect serves the same stream token on both.
    restream_tls: bool = False
    username: str = "ubnt"
    password: str = "ubnt"
    detector_variant: str = "yolox_m"  # "yolox_tiny" (416px) | "yolox_s"/"yolox_m"/"yolox_l" (640px)
    detector_model_dir: str = ""  # Defaults to <state_dir>/models/yolox
    # "onnx" runs YOLOX on ONNX Runtime. "coral" runs Coral's SSD MobileNet v2 on a Google Coral
    # Edge TPU and falls back to the YOLOX settings above when the TPU is unavailable.
    detector_backend: str = "onnx"
    coral_device: str = ""  # "" (first Edge TPU) | "usb" | "pci" | "usb:0" | "pci:1"
    coral_model_dir: str = ""  # Defaults to <state_dir>/models/coral
    detector_auto_download: bool = True
    detector_threads: int = 2
    detect_fps: float = 1.0
    camera_clock: str = ""  # Experimental: ALL or one Protect camera device ID
    analyze_max_width: int = 960  # Analyzer frame width cap (never upscales); min 320
    # Width of the frames smart-detection snapshots are cropped from (never upscales). Above
    # analyze_max_width, ffmpeg also emits frames at this width; at or below it (or 0), snapshots
    # use the analyzer frames.
    snapshot_max_width: int = 1920
    motion_threshold: float = 1.8
    confidence_threshold: float = 0.55
    leave_grace_seconds: float = 3.5
    reentry_seconds: float = 0.0
    stationary_timeout_seconds: float = 12.0
    # Speech detection (Protect alrmSpeak / EventSmartAudio) via Silero VAD. Costs nothing until
    # Protect enables speech detection for an audio-capable camera (enableAlrmSpeak=1).
    audio_vad_enabled: bool = True
    audio_vad_model_dir: str = ""  # Defaults to <state_dir>/models/silero-vad
    audio_vad_auto_download: bool = True
    audio_vad_threads: int = 1
    audio_vad_threshold: float = 0.55
    audio_vad_min_speech_ms: int = 600
    audio_vad_hangover_ms: int = 2000
    audio_vad_max_event_seconds: float = 90.0
    audio_vad_min_dbfs: float = DEFAULT_AUDIO_VAD_MIN_DBFS
    audio_vad_yamnet_verify: bool = True  # Confirm Silero VAD candidates with YAMNet (rejects birds/animals)
    audio_vad_yamnet_threshold: float = DEFAULT_AUDIO_VAD_YAMNET_THRESHOLD
    # Smart Audio alarm classification (the other 8 Protect alrm* types) via Apache-2.0 YAMNet ONNX.
    # Lazy-loaded only when Protect enables at least one non-speech audio alarm on an audio camera.
    audio_alarms_enabled: bool = True
    audio_alarms_model_dir: str = ""  # Defaults to <state_dir>/models/yamnet
    audio_alarms_auto_download: bool = True
    audio_alarms_threads: int = 1
    audio_alarms_threshold: float = 0.35
    audio_alarms_hop_ms: int = 480
    audio_alarms_hangover_ms: int = 3500
    audio_alarms_cooldown_ms: int = 5000
    audio_alarms_max_event_seconds: float = 90.0
    audio_alarms_min_dbfs: float = DEFAULT_AUDIO_ALARMS_MIN_DBFS
    # Initial FLV audio header wait before falling back to video-only (retried on later reconnects).
    flv_audio_header_timeout: float = 15.0
    # Optional CLIP check before a YOLOX animal candidate reaches the smart-event tracker.
    animal_clip_verify: bool = False
    animal_clip_min_margin: float = -0.02
    animal_clip_timeout_seconds: float = 2.0
    animal_clip_cache_seconds: float = 8.0
    animal_clip_positive_prompts: list[str] = field(default_factory=lambda: [
        "a photo of a dog", "a photo of a domestic cat", "a photo of a bird", "a photo of a horse",
        "a photo of a sheep", "a photo of a cow", "a photo of a bear",
    ])
    animal_clip_negative_prompts: list[str] = field(default_factory=lambda: [
        "a photo of a person wearing a coat", "a photo of a person walking", "a photo of a person's legs and shoes",
        "a photo of a bag or a suitcase", "a photo of a piece of clothing", "a photo of furniture",
        "a photo of an empty hallway", "a photo of an empty floor", "a photo of a vehicle",
    ])
    # Package detection (Protect "package" + "packageMaincam") via Apache-2.0 D-FINE Small
    # Objects365 ONNX + optional CLIP zero-shot verification. Lazy: nothing downloads or loads
    # until Protect enables "package" on at least one paired camera.
    package_enabled: bool = True
    package_quantization: str = "int8"  # int8 (~11 MB, default) | fp16 (~21 MB) | fp32 (~42 MB)
    package_model_dir: str = ""  # Defaults to <state_dir>/models/dfine-package
    package_auto_download: bool = True
    package_confidence_threshold: float = 0.45
    package_clip_verify: bool = True
    package_clip_min_margin: float = 0.02
    package_scan_interval_seconds: float = 2.0
    package_threads: int = 2


@dataclass
class Config:
    state_dir: Path = Path("./state")
    ffmpeg_path: str = ""
    log_level: str = "INFO"
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    aiport: AiPortConfig = field(default_factory=AiPortConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    acceleration: AccelerationConfig = field(default_factory=AccelerationConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    faces: FacesConfig = field(default_factory=FacesConfig)
    enhance: EnhanceConfig = field(default_factory=EnhanceConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    lpr: LprConfig = field(default_factory=LprConfig)
    notifier: NotifierConfig = field(default_factory=NotifierConfig)
    web: WebConfig = field(default_factory=WebConfig)
    cameras: dict[str, CameraContextConfig] = field(default_factory=dict)
    vehicles: dict[str, str] = field(default_factory=dict)
    max_video_duration_ms: int = 120_000
    caption_window_ms: int = 15_000
    max_queue_size: int = 64

    @property
    def effective_aiport_bind_host(self) -> str:
        """Bind address for the AI Port HTTPS listener (falls back to device.bind_host)."""
        return (self.aiport.bind_host or self.device.bind_host).strip()

    @property
    def effective_aiport_advertise_ip(self) -> str:
        """LAN IP advertised to Protect for the AI Port (falls back to device.advertise_ip)."""
        return (self.aiport.advertise_ip or self.device.advertise_ip).strip()

    def resolve_defaults(self) -> Config:
        if isinstance(self.device.enabled, str):
            self.device.enabled = _as_bool(self.device.enabled)
        if isinstance(self.aiport.enabled, str):
            self.aiport.enabled = _as_bool(self.aiport.enabled)
        if not self.device.enabled and not self.aiport.enabled:
            raise ValueError("At least one of device.enabled or aiport.enabled must be true")
        self.state_dir = Path(self.state_dir).expanduser().resolve()
        if not self.ffmpeg_path:
            self.ffmpeg_path = resolve_tool("ffmpeg") or "/usr/bin/ffmpeg"
        if not self.device.advertise_ip:
            self.device.advertise_ip = detect_local_ip(self.controller.host)
        if self.device.mac:
            self.device.mac = normalize_mac(self.device.mac)
        if self.aiport.mac:
            self.aiport.mac = normalize_mac(self.aiport.mac)
        disc_ctrl_port = int(self.device.discovery_controller_port or 0)
        if not 0 <= disc_ctrl_port <= 65535:
            raise ValueError(
                f"device.discovery_controller_port must be between 0 and 65535 (got {disc_ctrl_port})"
            )
        self.device.discovery_controller_port = disc_ctrl_port
        if not self.aiport.detector_model_dir:
            self.aiport.detector_model_dir = str(self.state_dir / "models" / "yolox")
        if not self.aiport.coral_model_dir:
            self.aiport.coral_model_dir = str(self.state_dir / "models" / "coral")
        self.aiport.detector_backend = str(self.aiport.detector_backend or "onnx").strip().lower()
        if self.aiport.detector_backend not in CORAL_BACKENDS:
            raise ValueError(
                f"aiport.detector_backend must be one of {CORAL_BACKENDS} "
                f"(got {self.aiport.detector_backend!r})"
            )
        self.aiport.coral_device = str(self.aiport.coral_device or "").strip().lower()
        if not re.fullmatch(r"|usb|pci|(usb|pci):\d+", self.aiport.coral_device):
            raise ValueError(
                "aiport.coral_device must be empty, usb, pci, or usb:N / pci:N "
                f"(got {self.aiport.coral_device!r})"
            )
        if not self.aiport.audio_vad_model_dir:
            self.aiport.audio_vad_model_dir = str(self.state_dir / "models" / "silero-vad")
        if not self.aiport.audio_alarms_model_dir:
            self.aiport.audio_alarms_model_dir = str(self.state_dir / "models" / "yamnet")
        if not self.aiport.package_model_dir:
            self.aiport.package_model_dir = str(self.state_dir / "models" / "dfine-package")
        if not self.faces.gallery_dir:
            self.faces.gallery_dir = str(self.state_dir / "faces")
        if not self.faces.model_dir:
            self.faces.model_dir = str(self.state_dir / "models" / "face")
        if not self.enhance.model_dir:
            self.enhance.model_dir = str(self.state_dir / "models" / "gfpgan")
        if not self.acceleration.openvino_cache_dir:
            self.acceleration.openvino_cache_dir = str(self.state_dir / "ov_cache")
        self.validate_controller()
        self.validate_web()
        self.validate_acceleration()
        self.validate_vision()
        self.validate_resource_tuning()
        self.validate_stt()
        self.validate_lpr()
        if not self.lpr.model_dir:
            self.lpr.model_dir = str(self.state_dir / "models" / "lpr")
        if not self.stt.model_dir and self.stt.backend == "onnx":
            self.stt.model_dir = str(self.state_dir / "models" / self.stt.model)
        return self

    def validate_controller(self) -> None:
        """Normalize and validate controller.* settings."""
        profile = (self.controller.control_profile or "device-service").strip().lower()
        if profile not in CONTROL_PROFILES:
            raise ValueError(
                f"controller.control_profile must be one of {CONTROL_PROFILES} "
                f"(got {self.controller.control_profile!r})"
            )
        self.controller.control_profile = profile
        try:
            self.controller.trusted_peers = normalize_trusted_peers(self.controller.trusted_peers)
        except ValueError as exc:
            raise ValueError(f"controller.trusted_peers: {exc}") from exc

    def validate_web(self) -> None:
        """Normalize web.allowed_clients (raises ValueError on invalid entries)."""
        try:
            self.web.allowed_clients = normalize_trusted_peers(self.web.allowed_clients)
        except ValueError as exc:
            raise ValueError(f"web.allowed_clients: {exc}") from exc

    def validate_stt(self) -> None:
        """Normalize stt.* settings (raises ValueError on invalid values)."""
        from .stt import STT_BACKENDS, normalize_stt_model, normalize_stt_quantization

        stt = self.stt
        if isinstance(stt.enabled, str):
            stt.enabled = _as_bool(stt.enabled)
        if isinstance(stt.cuda_encoder, str):
            stt.cuda_encoder = _as_bool(stt.cuda_encoder)
        stt.backend = (stt.backend or "onnx").strip().lower()
        if stt.backend not in STT_BACKENDS:
            raise ValueError(f"stt.backend must be one of {STT_BACKENDS} (got {stt.backend!r})")
        if stt.backend == "onnx":
            stt.model = normalize_stt_model(stt.model)
            stt.quantization = normalize_stt_quantization(stt.quantization)
        elif stt.enabled and not stt.base_url:
            raise ValueError("stt.base_url is required when stt.backend is 'openai'")
        stt.language = (stt.language or "").strip().lower()
        stt.threads = max(1, int(stt.threads))
        stt.timeout_seconds = float(stt.timeout_seconds)
        stt.max_audio_seconds = float(stt.max_audio_seconds)
        if stt.timeout_seconds <= 0 or stt.max_audio_seconds <= 0:
            raise ValueError("stt.timeout_seconds and stt.max_audio_seconds must be > 0")

    def validate_lpr(self) -> None:
        """Normalize lpr.* settings (raises ValueError on invalid values)."""
        from .lpr import normalize_detector, normalize_ocr_model

        lpr = self.lpr
        for key in ("enabled", "native_protect", "auto_download"):
            if isinstance(getattr(lpr, key), str):
                setattr(lpr, key, _as_bool(getattr(lpr, key)))
        lpr.detector = normalize_detector(lpr.detector)
        lpr.ocr_model = normalize_ocr_model(lpr.ocr_model)
        lpr.threads = int(lpr.threads)
        if not 1 <= lpr.threads <= 16:
            raise ValueError("lpr.threads must be between 1 and 16")
        lpr.min_det_score = float(lpr.min_det_score)
        if not 0.05 <= lpr.min_det_score <= 0.99:
            raise ValueError("lpr.min_det_score must be between 0.05 and 0.99")
        lpr.min_ocr_confidence = float(lpr.min_ocr_confidence)
        if not 0.05 <= lpr.min_ocr_confidence <= 0.99:
            raise ValueError("lpr.min_ocr_confidence must be between 0.05 and 0.99")
        lpr.min_plate_chars = int(lpr.min_plate_chars)
        lpr.max_plate_chars = int(lpr.max_plate_chars)
        if not 1 <= lpr.min_plate_chars <= lpr.max_plate_chars <= 10:
            raise ValueError("lpr.min_plate_chars/max_plate_chars must satisfy 1 <= min <= max <= 10")
        lpr.min_plate_px = int(lpr.min_plate_px)
        if not 8 <= lpr.min_plate_px <= 512:
            raise ValueError("lpr.min_plate_px must be between 8 and 512")
        lpr.max_frames = int(lpr.max_frames)
        if not 1 <= lpr.max_frames <= 32:
            raise ValueError("lpr.max_frames must be between 1 and 32")

    def validate_resource_tuning(self) -> None:
        """Normalize and validate the low-RAM / CPU tuning knobs (raises ValueError)."""
        from .embedder import (
            CLIP_MODEL_SOURCES,
            LAION_CLIP_MODEL,
            normalize_clip_model,
            normalize_quantization,
        )

        emb = self.embeddings
        emb.backend = str(emb.backend or "clip").strip().lower()
        emb.model = normalize_clip_model(emb.model, backend=emb.backend)
        emb.quantization = normalize_quantization(emb.quantization, model=emb.model)
        default_repo = CLIP_MODEL_SOURCES[emb.model][0]
        emb.hf_repo = str(emb.hf_repo or "").strip() or default_repo
        if not emb.model_dir:
            dirname = "clip-vit-l-14-laion2b" if emb.model == LAION_CLIP_MODEL else "clip-vit-l-14"
            if emb.hf_repo != default_repo:
                repo_hash = hashlib.sha256(emb.hf_repo.encode("utf-8")).hexdigest()[:12]
                dirname = f"{dirname}-{repo_hash}"
            emb.model_dir = str(self.state_dir / "models" / dirname)
        coreai_model = str(self.embeddings.coreai_vision_model or "").strip()
        self.embeddings.coreai_vision_model = (
            str(Path(coreai_model).expanduser().resolve()) if coreai_model else ""
        )
        coreai_python = str(self.embeddings.coreai_python or "").strip()
        self.embeddings.coreai_python = (
            str(Path(coreai_python).expanduser().absolute()) if coreai_python else ""
        )
        if isinstance(self.embeddings.lazy_text_model, str):
            self.embeddings.lazy_text_model = _as_bool(self.embeddings.lazy_text_model)
        idle = int(self.embeddings.text_model_idle_unload_seconds or 0)
        if idle < 0:
            raise ValueError("embeddings.text_model_idle_unload_seconds must be >= 0")
        self.embeddings.text_model_idle_unload_seconds = idle
        if isinstance(self.embeddings.retroactive_processing, str):
            self.embeddings.retroactive_processing = _as_bool(
                self.embeddings.retroactive_processing
            )
        retro_cap = int(self.embeddings.retroactive_max_queued)
        if retro_cap < 1:
            raise ValueError("embeddings.retroactive_max_queued must be >= 1")
        self.embeddings.retroactive_max_queued = retro_cap
        retro_delay = int(self.embeddings.retroactive_batch_delay_ms or 0)
        if retro_delay < 0:
            raise ValueError("embeddings.retroactive_batch_delay_ms must be >= 0")
        self.embeddings.retroactive_batch_delay_ms = retro_delay
        width = int(self.aiport.analyze_max_width)
        if width < MIN_ANALYZE_WIDTH:
            raise ValueError(
                f"aiport.analyze_max_width must be >= {MIN_ANALYZE_WIDTH} (got {width})"
            )
        self.aiport.analyze_max_width = width - (width % 2)  # MJPEG/yuv420 needs even widths
        snapshot_width = int(self.aiport.snapshot_max_width or 0)
        if snapshot_width and snapshot_width < MIN_ANALYZE_WIDTH:
            raise ValueError(
                f"aiport.snapshot_max_width must be 0 or >= {MIN_ANALYZE_WIDTH} (got {snapshot_width})"
            )
        self.aiport.snapshot_max_width = snapshot_width - (snapshot_width % 2)
        reentry = float(self.aiport.reentry_seconds)
        if not 0 <= reentry <= 60:
            raise ValueError("aiport.reentry_seconds must be between 0 and 60")
        self.aiport.reentry_seconds = reentry
        self.validate_aiport_audio()
        self.validate_aiport_animals()
        self.validate_aiport_package()
        self.validate_enhance()

    def validate_aiport_audio(self) -> None:
        """Normalize and validate aiport.audio_vad_*, audio_alarms_*, and flv_audio_header_timeout."""
        ap = self.aiport
        for key in (
            "audio_vad_enabled",
            "audio_vad_auto_download",
            "audio_vad_yamnet_verify",
            "audio_alarms_enabled",
            "audio_alarms_auto_download",
        ):
            if isinstance(getattr(ap, key), str):
                setattr(ap, key, _as_bool(getattr(ap, key)))
        ap.audio_vad_threads = int(ap.audio_vad_threads)
        if not 1 <= ap.audio_vad_threads <= 16:
            raise ValueError("aiport.audio_vad_threads must be between 1 and 16")
        ap.audio_vad_threshold = float(ap.audio_vad_threshold)
        if not 0.05 <= ap.audio_vad_threshold <= 0.99:
            raise ValueError("aiport.audio_vad_threshold must be between 0.05 and 0.99")
        ap.audio_vad_min_speech_ms = int(ap.audio_vad_min_speech_ms)
        if not 32 <= ap.audio_vad_min_speech_ms <= 10_000:
            raise ValueError("aiport.audio_vad_min_speech_ms must be between 32 and 10000")
        ap.audio_vad_hangover_ms = int(ap.audio_vad_hangover_ms)
        if not 100 <= ap.audio_vad_hangover_ms <= 60_000:
            raise ValueError("aiport.audio_vad_hangover_ms must be between 100 and 60000")
        ap.audio_vad_max_event_seconds = float(ap.audio_vad_max_event_seconds)
        if not 5.0 <= ap.audio_vad_max_event_seconds <= 3600.0:
            raise ValueError("aiport.audio_vad_max_event_seconds must be between 5 and 3600")
        ap.audio_vad_min_dbfs = float(ap.audio_vad_min_dbfs)
        if not -90.0 <= ap.audio_vad_min_dbfs <= 0.0:
            raise ValueError("aiport.audio_vad_min_dbfs must be between -90 and 0")
        ap.audio_vad_yamnet_threshold = float(ap.audio_vad_yamnet_threshold)
        if not 0.05 <= ap.audio_vad_yamnet_threshold <= 0.95:
            raise ValueError("aiport.audio_vad_yamnet_threshold must be between 0.05 and 0.95")
        ap.audio_alarms_threads = int(ap.audio_alarms_threads)
        if not 1 <= ap.audio_alarms_threads <= 16:
            raise ValueError("aiport.audio_alarms_threads must be between 1 and 16")
        ap.audio_alarms_threshold = float(ap.audio_alarms_threshold)
        if not 0.05 <= ap.audio_alarms_threshold <= 0.99:
            raise ValueError("aiport.audio_alarms_threshold must be between 0.05 and 0.99")
        ap.audio_alarms_hop_ms = int(ap.audio_alarms_hop_ms)
        if not 100 <= ap.audio_alarms_hop_ms <= 2000:
            raise ValueError("aiport.audio_alarms_hop_ms must be between 100 and 2000")
        ap.audio_alarms_hangover_ms = int(ap.audio_alarms_hangover_ms)
        if not 100 <= ap.audio_alarms_hangover_ms <= 60_000:
            raise ValueError("aiport.audio_alarms_hangover_ms must be between 100 and 60000")
        ap.audio_alarms_cooldown_ms = int(ap.audio_alarms_cooldown_ms)
        if not 0 <= ap.audio_alarms_cooldown_ms <= 300_000:
            raise ValueError("aiport.audio_alarms_cooldown_ms must be between 0 and 300000")
        ap.audio_alarms_max_event_seconds = float(ap.audio_alarms_max_event_seconds)
        if not 5.0 <= ap.audio_alarms_max_event_seconds <= 3600.0:
            raise ValueError("aiport.audio_alarms_max_event_seconds must be between 5 and 3600")
        ap.audio_alarms_min_dbfs = float(ap.audio_alarms_min_dbfs)
        if not -90.0 <= ap.audio_alarms_min_dbfs <= 0.0:
            raise ValueError("aiport.audio_alarms_min_dbfs must be between -90 and 0")
        ap.flv_audio_header_timeout = float(ap.flv_audio_header_timeout)
        if not 2.0 <= ap.flv_audio_header_timeout <= 120.0:
            raise ValueError("aiport.flv_audio_header_timeout must be between 2 and 120")

    def validate_aiport_animals(self) -> None:
        ap = self.aiport
        if isinstance(ap.animal_clip_verify, str):
            ap.animal_clip_verify = _as_bool(ap.animal_clip_verify)
        if not isinstance(ap.animal_clip_verify, bool):
            raise ValueError("aiport.animal_clip_verify must be a boolean")
        ap.animal_clip_min_margin = float(ap.animal_clip_min_margin)
        if not -1.0 <= ap.animal_clip_min_margin <= 1.0:
            raise ValueError("aiport.animal_clip_min_margin must be between -1 and 1")
        ap.animal_clip_timeout_seconds = float(ap.animal_clip_timeout_seconds)
        if not 0.1 <= ap.animal_clip_timeout_seconds <= 30:
            raise ValueError("aiport.animal_clip_timeout_seconds must be between 0.1 and 30")
        ap.animal_clip_cache_seconds = float(ap.animal_clip_cache_seconds)
        if not math.isfinite(ap.animal_clip_cache_seconds) or ap.animal_clip_cache_seconds < 0:
            raise ValueError("aiport.animal_clip_cache_seconds must be finite and nonnegative")
        for key in ("animal_clip_positive_prompts", "animal_clip_negative_prompts"):
            prompts = getattr(ap, key)
            if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
                raise ValueError(f"aiport.{key} must be a nonempty list of text prompts")
            setattr(ap, key, [p.strip() for p in prompts])

    def validate_aiport_package(self) -> None:
        """Normalize and validate aiport.package_* (raises ValueError)."""
        from .aiport_package import normalize_package_quantization

        ap = self.aiport
        for key in ("package_enabled", "package_auto_download", "package_clip_verify"):
            if isinstance(getattr(ap, key), str):
                setattr(ap, key, _as_bool(getattr(ap, key)))
        ap.package_quantization = normalize_package_quantization(ap.package_quantization)
        ap.package_threads = int(ap.package_threads)
        if not 1 <= ap.package_threads <= 16:
            raise ValueError("aiport.package_threads must be between 1 and 16")
        ap.package_confidence_threshold = float(ap.package_confidence_threshold)
        if not 0.05 <= ap.package_confidence_threshold <= 0.99:
            raise ValueError("aiport.package_confidence_threshold must be between 0.05 and 0.99")
        ap.package_clip_min_margin = float(ap.package_clip_min_margin)
        if not -1.0 <= ap.package_clip_min_margin <= 1.0:
            raise ValueError("aiport.package_clip_min_margin must be between -1.0 and 1.0")
        ap.package_scan_interval_seconds = float(ap.package_scan_interval_seconds)
        if not 0.25 <= ap.package_scan_interval_seconds <= 300.0:
            raise ValueError("aiport.package_scan_interval_seconds must be between 0.25 and 300")

    def validate_enhance(self) -> None:
        """Normalize and validate enhance.* (raises ValueError)."""
        from .enhancer import normalize_backend

        enh = self.enhance
        for key in ("enabled", "auto_download", "preload"):
            if isinstance(getattr(enh, key), str):
                setattr(enh, key, _as_bool(getattr(enh, key)))
        enh.backend = normalize_backend(enh.backend)
        enh.threads = int(enh.threads)
        if enh.threads < 1:
            raise ValueError("enhance.threads must be >= 1")
        enh.max_output_side = int(enh.max_output_side)
        if not 64 <= enh.max_output_side <= 2048:
            raise ValueError("enhance.max_output_side must be between 64 and 2048")
        enh.jpeg_quality = int(enh.jpeg_quality)
        if not 50 <= enh.jpeg_quality <= 100:
            raise ValueError("enhance.jpeg_quality must be between 50 and 100")
        enh.idle_unload_seconds = int(enh.idle_unload_seconds or 0)
        if enh.idle_unload_seconds < 0:
            raise ValueError("enhance.idle_unload_seconds must be >= 0")

    def validate_acceleration(self) -> None:
        """Normalize and validate acceleration.* (raises ValueError on invalid values)."""
        from .ort_runtime import (
            COREML_COMPUTE_UNITS,
            COREML_MODEL_FORMATS,
            MIGRAPHX_PRECISIONS,
            normalize_accel_provider,
            normalize_ffmpeg_hwaccel,
            normalize_openvino_precision,
        )

        acc = self.acceleration
        acc.enabled = _as_bool(acc.enabled) if isinstance(acc.enabled, str) else bool(acc.enabled)
        acc.provider = normalize_accel_provider(acc.provider)
        if not isinstance(acc.cpu_models, list) or any(
            not isinstance(label, str) or not label.strip() for label in acc.cpu_models
        ):
            raise ValueError("acceleration.cpu_models must be a list of model labels")
        acc.cpu_models = [label.strip() for label in acc.cpu_models]
        acc.openvino_device = (acc.openvino_device or "AUTO:GPU,CPU").strip() or "AUTO:GPU,CPU"
        acc.openvino_precision = normalize_openvino_precision(acc.openvino_precision)
        acc.openvino_gpu_large_allocations = (
            _as_bool(acc.openvino_gpu_large_allocations)
            if isinstance(acc.openvino_gpu_large_allocations, str)
            else bool(acc.openvino_gpu_large_allocations)
        )
        for field_name, choices in (
            ("coreml_compute_units", COREML_COMPUTE_UNITS),
            ("coreml_model_format", COREML_MODEL_FORMATS),
            ("migraphx_precision", MIGRAPHX_PRECISIONS),
        ):
            value = str(getattr(acc, field_name) or choices[0]).strip()
            normalized = next((choice for choice in choices if choice.lower() == value.lower()), None)
            if normalized is None:
                raise ValueError(f"acceleration.{field_name} must be one of {choices} (got {value!r})")
            setattr(acc, field_name, normalized)
        for field_name, default_dir in (
            ("coreml_cache_dir", "coreml_cache"),
            ("migraphx_cache_dir", "migraphx_cache"),
        ):
            cache_dir = str(getattr(acc, field_name) or "").strip()
            setattr(
                acc,
                field_name,
                str(Path(cache_dir).expanduser().resolve() if cache_dir else self.state_dir / default_dir),
            )
        acc.ffmpeg_hwaccel = normalize_ffmpeg_hwaccel(acc.ffmpeg_hwaccel)
        acc.ffmpeg_device = (acc.ffmpeg_device or "").strip() or DEFAULT_VAAPI_DEVICE
        acc.restart_on_gpu_loss = (
            _as_bool(acc.restart_on_gpu_loss)
            if isinstance(acc.restart_on_gpu_loss, str)
            else bool(acc.restart_on_gpu_loss)
        )
        acc.gpu_loss_max_restarts = int(acc.gpu_loss_max_restarts)
        if acc.gpu_loss_max_restarts < 1:
            raise ValueError("acceleration.gpu_loss_max_restarts must be >= 1")
        acc.gpu_loss_window_minutes = int(acc.gpu_loss_window_minutes)
        if acc.gpu_loss_window_minutes < 1:
            raise ValueError("acceleration.gpu_loss_window_minutes must be >= 1")

    def validate_vision(self) -> None:
        """Normalize and validate vision.* request, token budget and cross-camera settings."""
        from .vlm import (
            SUBJECT_TYPES,
            VISION_MULTIMODAL_CONTENT_ORDERS,
            VISION_STRUCTURED_OUTPUTS,
            normalize_frame_layout,
            normalize_vision_option,
        )

        if isinstance(self.vision.process_past_deadline, str):
            self.vision.process_past_deadline = _as_bool(self.vision.process_past_deadline)
        if isinstance(self.vision.reasoning_first, str):
            self.vision.reasoning_first = _as_bool(self.vision.reasoning_first)
        object_types = self.vision.caption_object_types
        if isinstance(object_types, str):
            object_types = object_types.split(",")
        valid_types = ", ".join(SUBJECT_TYPES)
        if not isinstance(object_types, list):
            raise ValueError(
                f"vision.caption_object_types must be a list or comma-separated string (got {object_types!r}). "
                f"Valid types: {valid_types}"
            )
        normalized = []
        for value in object_types:
            kind = value.strip().lower() if isinstance(value, str) else value
            if kind == "":
                continue
            if kind not in SUBJECT_TYPES:
                raise ValueError(f"vision.caption_object_types has invalid type {value!r}. Valid types: {valid_types}")
            if kind not in normalized:
                normalized.append(kind)
        self.vision.caption_object_types = normalized
        allowed_cameras = self.vision.allowed_cameras
        if isinstance(allowed_cameras, str):
            allowed_cameras = allowed_cameras.split(",")
        if not isinstance(allowed_cameras, list):
            raise ValueError(
                f"vision.allowed_cameras must be a list or comma-separated string (got {allowed_cameras!r})"
            )
        cameras_by_id: dict[str, str] = {}
        for value in allowed_cameras:
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError(f"vision.allowed_cameras has invalid camera ID {value!r}")
            camera_id = str(value).strip()
            if camera_id:
                cameras_by_id.setdefault(normalize_camera_id(camera_id), camera_id)
        self.vision.allowed_cameras = list(cameras_by_id.values())
        self.vision.frame_layout = normalize_frame_layout(self.vision.frame_layout)
        self.vision.multimodal_content_order = normalize_vision_option(
            "multimodal_content_order",
            self.vision.multimodal_content_order,
            VISION_MULTIMODAL_CONTENT_ORDERS,
        )
        self.vision.structured_output = normalize_vision_option(
            "structured_output", self.vision.structured_output, VISION_STRUCTURED_OUTPUTS
        )
        # YAML reads unquoted no/yes/on/off as booleans (e.g. Norwegian "no").
        if self.vision.language is not None and not isinstance(self.vision.language, str):
            raise ValueError('vision.language must be text; quote YAML values such as "no"')
        self.vision.cross_camera_context_seconds = max(0, int(self.vision.cross_camera_context_seconds))
        self.vision.reasoning_max_tokens = max(0, int(self.vision.reasoning_max_tokens))
        self.vision.cross_camera_min_similarity = float(self.vision.cross_camera_min_similarity)
        if not 0.0 <= self.vision.cross_camera_min_similarity <= 1.0:
            raise ValueError("vision.cross_camera_min_similarity must be between 0.0 and 1.0")
        self.vision.cross_camera_relaxed_similarity = float(
            self.vision.cross_camera_relaxed_similarity
        )
        if not 0.0 <= self.vision.cross_camera_relaxed_similarity <= 1.0:
            raise ValueError("vision.cross_camera_relaxed_similarity must be between 0.0 and 1.0")
        self.vision.cross_camera_max_sightings = int(self.vision.cross_camera_max_sightings)
        if not 1 <= self.vision.cross_camera_max_sightings <= 8:
            raise ValueError("vision.cross_camera_max_sightings must be between 1 and 8")
        self.faces.propagation_companion_min_similarity = float(
            self.faces.propagation_companion_min_similarity
        )
        if not 0.0 <= self.faces.propagation_companion_min_similarity <= 1.0:
            raise ValueError("faces.propagation_companion_min_similarity must be between 0.0 and 1.0")


def _as_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_cameras(raw: dict[str, Any]) -> dict[str, CameraContextConfig]:
    parsed: dict[str, CameraContextConfig] = {}
    for cam_id, entry in raw.items():
        key = str(cam_id).strip()
        if not key or entry is None:
            continue
        if isinstance(entry, CameraContextConfig):
            parsed[key] = entry
        elif isinstance(entry, str):
            parsed[key] = CameraContextConfig(hint=entry.strip())
        elif isinstance(entry, dict):
            parsed[key] = CameraContextConfig(
                name=str(entry.get("name") or "").strip(),
                hint=str(entry.get("hint") or "").strip(),
            )
    return parsed


def _parse_vehicles(raw: dict[str, Any]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for plate, label in raw.items():
        norm = "".join(ch for ch in str(plate).upper() if ch.isalnum())
        val = " ".join(str(label or "").split())[:80]
        if norm and val:
            parsed[norm] = val
    return parsed


def _merge_dict(obj: Any, data: dict[str, Any]) -> None:
    for key, value in data.items():
        if hasattr(obj, key) and value is not None:
            current = getattr(obj, key)
            if isinstance(obj, Config) and key == "cameras" and isinstance(value, dict):
                setattr(obj, key, _parse_cameras(value))
            elif isinstance(obj, Config) and key == "vehicles" and isinstance(value, dict):
                setattr(obj, key, _parse_vehicles(value))
            elif isinstance(current, Path):
                setattr(obj, key, Path(value))
            elif hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
                _merge_dict(current, value)
            else:
                setattr(obj, key, value)


def load_config(config_path: str | Path | None = None, *, use_env: bool = True) -> Config:
    """Load config from YAML file (if present) and overlay environment variables."""
    cfg = Config()
    path_str = str(config_path) if config_path else (os.environ.get(env_var("CONFIG"), "") if use_env else "")
    if path_str:
        path = Path(path_str).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file must be a YAML mapping: {path}")
        vision = raw.get("vision")
        if isinstance(vision, dict) and not isinstance(vision.get("extra_body", {}), dict):
            raise ValueError("vision.extra_body must be a mapping")
        _merge_dict(cfg, raw)

    if not use_env:
        return cfg.resolve_defaults()

    # Environment variable overrides (all keyed through brand.env_var)
    env_map: list[tuple[str, Any, str, Any]] = [
        ("STATE_DIR", cfg, "state_dir", Path),
        ("FFMPEG_PATH", cfg, "ffmpeg_path", str),
        ("LOG_LEVEL", cfg, "log_level", str),
        ("CONTROLLER_HOST", cfg.controller, "host", str),
        ("CONTROLLER_TRUSTED_PEERS", cfg.controller, "trusted_peers", str),
        ("CONTROLLER_CONTROL_PORT", cfg.controller, "control_port", int),
        ("CONTROLLER_SEARCH_PORT", cfg.controller, "search_port", int),
        ("CONTROLLER_MEDIA_PORT", cfg.controller, "media_port", int),
        ("CONTROLLER_PROFILE", cfg.controller, "control_profile", str),
        ("CONTROLLER_FINGERPRINT", cfg.controller, "control_fingerprint", str),
        ("CONTROLLER_SEARCH_FINGERPRINT", cfg.controller, "search_fingerprint", str),
        ("CONTROLLER_API_KEY", cfg.controller, "api_key", str),
        ("CONTROLLER_API_FINGERPRINT", cfg.controller, "api_fingerprint", str),
        ("CONTROLLER_AUTO_PIN_TLS", cfg.controller, "auto_pin_tls", _as_bool),
        ("DEVICE_ENABLED", cfg.device, "enabled", _as_bool),
        ("DEVICE_HOSTNAME", cfg.device, "hostname", str),
        ("DEVICE_MAC", cfg.device, "mac", str),
        ("DEVICE_ADVERTISE_IP", cfg.device, "advertise_ip", str),
        ("DEVICE_BIND_HOST", cfg.device, "bind_host", str),
        ("DEVICE_MGMT_PORT", cfg.device, "mgmt_port", int),
        ("DEVICE_DISCOVERY_ENABLED", cfg.device, "discovery_enabled", _as_bool),
        ("DEVICE_DISCOVERY_CONTROLLER_PORT", cfg.device, "discovery_controller_port", int),
        ("DEVICE_USERNAME", cfg.device, "username", str),
        ("DEVICE_PASSWORD", cfg.device, "password", str),
        ("DEVICE_SYNC_POSTGRES_PASSWORD", cfg.device, "sync_postgres_password", _as_bool),
        ("DEVICE_PSQL_PATH", cfg.device, "psql_path", str),
        ("DEVICE_POSTGRES_ADMIN_URL", cfg.device, "postgres_admin_url", str),
        ("AIPORT_ENABLED", cfg.aiport, "enabled", _as_bool),
        ("AIPORT_HOSTNAME", cfg.aiport, "hostname", str),
        ("AIPORT_MAC", cfg.aiport, "mac", str),
        ("AIPORT_BIND_HOST", cfg.aiport, "bind_host", str),
        ("AIPORT_ADVERTISE_IP", cfg.aiport, "advertise_ip", str),
        ("AIPORT_MGMT_PORT", cfg.aiport, "mgmt_port", int),
        ("AIPORT_RESTREAM_TLS", cfg.aiport, "restream_tls", _as_bool),
        ("AIPORT_DETECTOR_VARIANT", cfg.aiport, "detector_variant", str),
        ("AIPORT_DETECTOR_BACKEND", cfg.aiport, "detector_backend", str),
        ("AIPORT_CORAL_DEVICE", cfg.aiport, "coral_device", str),
        ("AIPORT_CORAL_MODEL_DIR", cfg.aiport, "coral_model_dir", str),
        ("AIPORT_REENTRY_SECONDS", cfg.aiport, "reentry_seconds", float),
        ("AIPORT_DETECT_FPS", cfg.aiport, "detect_fps", float),
        ("AIPORT_CAMERA_CLOCK", cfg.aiport, "camera_clock", str),
        ("AIPORT_ANALYZE_MAX_WIDTH", cfg.aiport, "analyze_max_width", int),
        ("AIPORT_SNAPSHOT_MAX_WIDTH", cfg.aiport, "snapshot_max_width", int),
        ("AIPORT_AUDIO_VAD_ENABLED", cfg.aiport, "audio_vad_enabled", _as_bool),
        ("AIPORT_AUDIO_VAD_MODEL_DIR", cfg.aiport, "audio_vad_model_dir", str),
        ("AIPORT_AUDIO_VAD_AUTO_DOWNLOAD", cfg.aiport, "audio_vad_auto_download", _as_bool),
        ("AIPORT_AUDIO_VAD_THREADS", cfg.aiport, "audio_vad_threads", int),
        ("AIPORT_AUDIO_VAD_THRESHOLD", cfg.aiport, "audio_vad_threshold", float),
        ("AIPORT_AUDIO_VAD_MIN_SPEECH_MS", cfg.aiport, "audio_vad_min_speech_ms", int),
        ("AIPORT_AUDIO_VAD_HANGOVER_MS", cfg.aiport, "audio_vad_hangover_ms", int),
        ("AIPORT_AUDIO_VAD_MAX_EVENT_SECONDS", cfg.aiport, "audio_vad_max_event_seconds", float),
        ("AIPORT_AUDIO_VAD_MIN_DBFS", cfg.aiport, "audio_vad_min_dbfs", float),
        ("AIPORT_AUDIO_VAD_YAMNET_VERIFY", cfg.aiport, "audio_vad_yamnet_verify", _as_bool),
        ("AIPORT_AUDIO_VAD_YAMNET_THRESHOLD", cfg.aiport, "audio_vad_yamnet_threshold", float),
        ("AIPORT_AUDIO_ALARMS_ENABLED", cfg.aiport, "audio_alarms_enabled", _as_bool),
        ("AIPORT_AUDIO_ALARMS_MODEL_DIR", cfg.aiport, "audio_alarms_model_dir", str),
        ("AIPORT_AUDIO_ALARMS_AUTO_DOWNLOAD", cfg.aiport, "audio_alarms_auto_download", _as_bool),
        ("AIPORT_AUDIO_ALARMS_THREADS", cfg.aiport, "audio_alarms_threads", int),
        ("AIPORT_AUDIO_ALARMS_THRESHOLD", cfg.aiport, "audio_alarms_threshold", float),
        ("AIPORT_AUDIO_ALARMS_HOP_MS", cfg.aiport, "audio_alarms_hop_ms", int),
        ("AIPORT_AUDIO_ALARMS_HANGOVER_MS", cfg.aiport, "audio_alarms_hangover_ms", int),
        ("AIPORT_AUDIO_ALARMS_COOLDOWN_MS", cfg.aiport, "audio_alarms_cooldown_ms", int),
        (
            "AIPORT_AUDIO_ALARMS_MAX_EVENT_SECONDS",
            cfg.aiport,
            "audio_alarms_max_event_seconds",
            float,
        ),
        ("AIPORT_AUDIO_ALARMS_MIN_DBFS", cfg.aiport, "audio_alarms_min_dbfs", float),
        ("AIPORT_FLV_AUDIO_HEADER_TIMEOUT", cfg.aiport, "flv_audio_header_timeout", float),
        ("AIPORT_ANIMAL_CLIP_VERIFY", cfg.aiport, "animal_clip_verify", _as_bool),
        ("AIPORT_ANIMAL_CLIP_MIN_MARGIN", cfg.aiport, "animal_clip_min_margin", float),
        ("AIPORT_ANIMAL_CLIP_TIMEOUT_SECONDS", cfg.aiport, "animal_clip_timeout_seconds", float),
        ("AIPORT_ANIMAL_CLIP_CACHE_SECONDS", cfg.aiport, "animal_clip_cache_seconds", float),
        ("AIPORT_ANIMAL_CLIP_POSITIVE_PROMPTS", cfg.aiport, "animal_clip_positive_prompts", yaml.safe_load),
        ("AIPORT_ANIMAL_CLIP_NEGATIVE_PROMPTS", cfg.aiport, "animal_clip_negative_prompts", yaml.safe_load),
        ("AIPORT_PACKAGE_ENABLED", cfg.aiport, "package_enabled", _as_bool),
        ("AIPORT_PACKAGE_QUANTIZATION", cfg.aiport, "package_quantization", str),
        ("AIPORT_PACKAGE_MODEL_DIR", cfg.aiport, "package_model_dir", str),
        ("AIPORT_PACKAGE_AUTO_DOWNLOAD", cfg.aiport, "package_auto_download", _as_bool),
        ("AIPORT_PACKAGE_CONFIDENCE_THRESHOLD", cfg.aiport, "package_confidence_threshold", float),
        ("AIPORT_PACKAGE_CLIP_VERIFY", cfg.aiport, "package_clip_verify", _as_bool),
        ("AIPORT_PACKAGE_CLIP_MIN_MARGIN", cfg.aiport, "package_clip_min_margin", float),
        ("AIPORT_PACKAGE_SCAN_INTERVAL_SECONDS", cfg.aiport, "package_scan_interval_seconds", float),
        ("AIPORT_PACKAGE_THREADS", cfg.aiport, "package_threads", int),
        ("VISION_PROVIDER", cfg.vision, "provider", str),
        ("VISION_BASE_URL", cfg.vision, "base_url", str),
        ("VISION_MODEL", cfg.vision, "model", str),
        ("VISION_LANGUAGE", cfg.vision, "language", str),
        ("VISION_API_KEY", cfg.vision, "api_key", str),
        ("VISION_KEEP_ALIVE", cfg.vision, "keep_alive", str),
        ("VISION_TIMEOUT", cfg.vision, "timeout_seconds", float),
        ("VISION_PROCESS_PAST_DEADLINE", cfg.vision, "process_past_deadline", _as_bool),
        ("VISION_CAPTION_OBJECT_TYPES", cfg.vision, "caption_object_types", str),
        ("VISION_ALLOWED_CAMERAS", cfg.vision, "allowed_cameras", str),
        ("VISION_MAX_FRAMES", cfg.vision, "max_frames", int),
        ("VISION_FRAME_LAYOUT", cfg.vision, "frame_layout", str),
        ("VISION_MULTIMODAL_CONTENT_ORDER", cfg.vision, "multimodal_content_order", str),
        ("VISION_STRUCTURED_OUTPUT", cfg.vision, "structured_output", str),
        ("VISION_CROSS_CAMERA_SECONDS", cfg.vision, "cross_camera_context_seconds", int),
        ("VISION_CROSS_CAMERA_MIN_SIMILARITY", cfg.vision, "cross_camera_min_similarity", float),
        (
            "VISION_CROSS_CAMERA_RELAXED_SIMILARITY",
            cfg.vision,
            "cross_camera_relaxed_similarity",
            float,
        ),
        ("VISION_CROSS_CAMERA_MAX_SIGHTINGS", cfg.vision, "cross_camera_max_sightings", int),
        ("ACCEL_ENABLED", cfg.acceleration, "enabled", _as_bool),
        ("ACCEL_PROVIDER", cfg.acceleration, "provider", str),
        ("ACCEL_CPU_MODELS", cfg.acceleration, "cpu_models", lambda value: value.split(",")),
        ("ACCEL_OPENVINO_DEVICE", cfg.acceleration, "openvino_device", str),
        ("ACCEL_OPENVINO_CACHE_DIR", cfg.acceleration, "openvino_cache_dir", str),
        ("ACCEL_PRECISION", cfg.acceleration, "openvino_precision", str),
        ("ACCEL_COREML_COMPUTE_UNITS", cfg.acceleration, "coreml_compute_units", str),
        ("ACCEL_COREML_MODEL_FORMAT", cfg.acceleration, "coreml_model_format", str),
        ("ACCEL_COREML_CACHE_DIR", cfg.acceleration, "coreml_cache_dir", str),
        ("ACCEL_MIGRAPHX_PRECISION", cfg.acceleration, "migraphx_precision", str),
        ("ACCEL_MIGRAPHX_CACHE_DIR", cfg.acceleration, "migraphx_cache_dir", str),
        (
            "ACCEL_OPENVINO_GPU_LARGE_ALLOCATIONS",
            cfg.acceleration,
            "openvino_gpu_large_allocations",
            _as_bool,
        ),
        ("ACCEL_FFMPEG_HWACCEL", cfg.acceleration, "ffmpeg_hwaccel", str),
        ("ACCEL_FFMPEG_DEVICE", cfg.acceleration, "ffmpeg_device", str),
        ("EMBEDDINGS_ENABLED", cfg.embeddings, "enabled", _as_bool),
        ("EMBEDDINGS_BACKEND", cfg.embeddings, "backend", str),
        ("EMBEDDINGS_MODEL", cfg.embeddings, "model", str),
        ("EMBEDDINGS_MODEL_DIR", cfg.embeddings, "model_dir", str),
        ("EMBEDDINGS_AUTO_DOWNLOAD", cfg.embeddings, "auto_download", _as_bool),
        ("EMBEDDINGS_THREADS", cfg.embeddings, "threads", int),
        ("EMBEDDINGS_QUANTIZATION", cfg.embeddings, "quantization", str),
        ("EMBEDDINGS_COREAI_VISION_MODEL", cfg.embeddings, "coreai_vision_model", str),
        ("EMBEDDINGS_COREAI_PYTHON", cfg.embeddings, "coreai_python", str),
        ("EMBEDDINGS_LAZY_TEXT_MODEL", cfg.embeddings, "lazy_text_model", _as_bool),
        (
            "EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS",
            cfg.embeddings,
            "text_model_idle_unload_seconds",
            int,
        ),
        ("EMBEDDINGS_RETROACTIVE", cfg.embeddings, "retroactive_processing", _as_bool),
        (
            "EMBEDDINGS_RETROACTIVE_MAX_QUEUED",
            cfg.embeddings,
            "retroactive_max_queued",
            int,
        ),
        (
            "EMBEDDINGS_RETROACTIVE_BATCH_DELAY_MS",
            cfg.embeddings,
            "retroactive_batch_delay_ms",
            int,
        ),
        ("FACES_ENABLED", cfg.faces, "enabled", _as_bool),
        ("FACES_GALLERY_DIR", cfg.faces, "gallery_dir", str),
        ("FACES_MODEL_DIR", cfg.faces, "model_dir", str),
        ("FACES_AUTO_DOWNLOAD", cfg.faces, "auto_download", _as_bool),
        ("FACES_THREADS", cfg.faces, "threads", int),
        ("FACES_MIN_SIMILARITY", cfg.faces, "min_similarity", float),
        ("FACES_MIN_MARGIN", cfg.faces, "min_margin", float),
        ("FACES_PROPAGATE", cfg.faces, "propagate", _as_bool),
        ("FACES_PROPAGATION_SECONDS", cfg.faces, "propagation_seconds", int),
        ("FACES_PROPAGATION_MIN_SIMILARITY", cfg.faces, "propagation_min_similarity", float),
        (
            "FACES_PROPAGATION_COMPANION_MIN_SIMILARITY",
            cfg.faces,
            "propagation_companion_min_similarity",
            float,
        ),
        ("FACES_NATIVE_PROTECT", cfg.faces, "native_protect", _as_bool),
        ("ENHANCE_ENABLED", cfg.enhance, "enabled", _as_bool),
        ("ENHANCE_BACKEND", cfg.enhance, "backend", str),
        ("ENHANCE_MODEL_DIR", cfg.enhance, "model_dir", str),
        ("ENHANCE_AUTO_DOWNLOAD", cfg.enhance, "auto_download", _as_bool),
        ("ENHANCE_PRELOAD", cfg.enhance, "preload", _as_bool),
        ("ENHANCE_THREADS", cfg.enhance, "threads", int),
        ("ENHANCE_MAX_OUTPUT_SIDE", cfg.enhance, "max_output_side", int),
        ("ENHANCE_JPEG_QUALITY", cfg.enhance, "jpeg_quality", int),
        ("ENHANCE_IDLE_UNLOAD_SECONDS", cfg.enhance, "idle_unload_seconds", int),
        ("STT_ENABLED", cfg.stt, "enabled", _as_bool),
        ("STT_BACKEND", cfg.stt, "backend", str),
        ("STT_MODEL", cfg.stt, "model", str),
        ("STT_QUANTIZATION", cfg.stt, "quantization", str),
        ("STT_CUDA_ENCODER", cfg.stt, "cuda_encoder", _as_bool),
        ("STT_MODEL_DIR", cfg.stt, "model_dir", str),
        ("STT_AUTO_DOWNLOAD", cfg.stt, "auto_download", _as_bool),
        ("STT_LANGUAGE", cfg.stt, "language", str),
        ("STT_THREADS", cfg.stt, "threads", int),
        ("STT_BASE_URL", cfg.stt, "base_url", str),
        ("STT_API_KEY", cfg.stt, "api_key", str),
        ("STT_TIMEOUT", cfg.stt, "timeout_seconds", float),
        ("STT_MAX_AUDIO_SECONDS", cfg.stt, "max_audio_seconds", float),
        ("LPR_ENABLED", cfg.lpr, "enabled", _as_bool),
        ("LPR_NATIVE_PROTECT", cfg.lpr, "native_protect", _as_bool),
        ("LPR_DETECTOR", cfg.lpr, "detector", str),
        ("LPR_OCR_MODEL", cfg.lpr, "ocr_model", str),
        ("LPR_MODEL_DIR", cfg.lpr, "model_dir", str),
        ("LPR_AUTO_DOWNLOAD", cfg.lpr, "auto_download", _as_bool),
        ("LPR_THREADS", cfg.lpr, "threads", int),
        ("LPR_MIN_DET_SCORE", cfg.lpr, "min_det_score", float),
        ("LPR_MIN_OCR_CONFIDENCE", cfg.lpr, "min_ocr_confidence", float),
        ("LPR_MIN_PLATE_CHARS", cfg.lpr, "min_plate_chars", int),
        ("LPR_MAX_PLATE_CHARS", cfg.lpr, "max_plate_chars", int),
        ("LPR_MIN_PLATE_PX", cfg.lpr, "min_plate_px", int),
        ("LPR_MAX_FRAMES", cfg.lpr, "max_frames", int),
        ("WEBHOOK_URL", cfg.notifier, "webhook_url", str),
        ("MQTT_HOST", cfg.notifier, "mqtt_host", str),
        ("MQTT_PORT", cfg.notifier, "mqtt_port", int),
        ("MQTT_USERNAME", cfg.notifier, "mqtt_username", str),
        ("MQTT_PASSWORD", cfg.notifier, "mqtt_password", str),
        ("MQTT_TOPIC_PREFIX", cfg.notifier, "mqtt_topic_prefix", str),
        ("WEB_ENABLED", cfg.web, "enabled", _as_bool),
        ("WEB_BIND_HOST", cfg.web, "bind_host", str),
        ("WEB_PORT", cfg.web, "port", int),
        ("WEB_ALLOWED_CLIENTS", cfg.web, "allowed_clients", str),
    ]
    for suffix, target, attr, cast in env_map:
        raw_val = os.environ.get(env_var(suffix))
        if raw_val is not None and raw_val != "":
            setattr(target, attr, cast(raw_val))

    return cfg.resolve_defaults()
