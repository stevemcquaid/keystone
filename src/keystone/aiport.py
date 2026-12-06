"""Native UniFi Protect AI Port X (0xa5f5) emulator for third-party ONVIF cameras.

Portions adapted from Olli0103/unifi-protect-local-ai (Apache-2.0); modified for Keystone.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hmac
import json
import logging
import math
import os
import re
import secrets
import ssl
import sys
import time
import uuid
import zlib
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import aiohttp
from aiohttp import web
from yarl import URL

from .aiport_animal import AnimalDecision, AnimalVerifier
from .aiport_audio import (
    ALL_PROTECT_AUDIO_TYPES,
    FRAME_MS,
    SAMPLE_RATE,
    SPEAK_TYPE,
    WINDOW_SAMPLES,
    AudioEventTracker,
    SileroVadDetector,
    SileroVadStreamState,
    TrailingAudioBuffer,
    YamnetAudioClassifier,
    YamnetStreamState,
    parse_audio_events_settings,
    pcm_s16le_to_float32,
)
from .aiport_camera_clock import CLOCK_STEP_TOLERANCE_MS, CameraClock
from .aiport_coral import CoralDetector
from .aiport_detector import (
    Detection,
    MotionGate,
    SmartDetectTracker,
    SmartLine,
    SmartLoiterZone,
    SmartZone,
    SnapshotRingBuffer,
    YoloxDetector,
    parse_protect_lines,
    parse_protect_loiter_zones,
    parse_protect_zones,
)
from .aiport_flv import (
    FlvStreamRelay,
    redact_credentials,
    redact_stream_urls,
    terminate_process,
)
from .aiport_package import DFinePackageDetector, PackageCameraState
from .auth import (
    AuthRateLimiter,
    hash_password_sync,
    is_controller_peer,
    matches_controller_hosts,
    resolve_controller_ips,
    verify_credential_sync,
)
from .config import PROTECT_API_PORT, CameraContextConfig, Config, normalize_camera_id
from .control import DeviceStateStore, join_cancelled_task
from .embedder import Embedder
from .face import DetectedFace, FaceRecognizer
from .history import HistoryStore
from .hw_probe import probe_vaapi_device as probe_vaapi_device
from .hw_probe import probe_video_decode
from .launchd import AIPORT_SOCKET, activated_sockets
from .lpr import LPR_LOCK_CONFIDENCE, LicensePlateRecognizer, PlateDetection, PlateVoteTracker
from .tls import (
    PinnedTCPConnector,
    build_client_ssl_context,
    build_server_ssl_context,
    ensure_device_certificate,
    load_or_pin_fingerprint,
)
from .worker import ACTIVITY_MAX_ITEMS, append_activity

LOG = logging.getLogger(__name__)

# Protect's RTSPS restream port (same stream tokens as its plain RTSP restream on 7447).
PROTECT_RTSPS_PORT = 7441
CAMERA_NAME_REFRESH_SECONDS = 300


def _lookup_configured_camera_name(
    configured_cameras: Mapping[str, CameraContextConfig],
    *identifiers: str,
) -> str:
    for ident in identifiers:
        if not ident:
            continue
        entry = configured_cameras.get(ident)
        if entry and entry.name:
            return entry.name
    norms = {normalize_camera_id(ident) for ident in identifiers if ident}
    if not norms:
        return ""
    for key, entry in configured_cameras.items():
        if entry.name and normalize_camera_id(key) in norms:
            return entry.name
    return ""


def parse_protect_camera_names(
    cameras: Any,
    configured_cameras: Mapping[str, CameraContextConfig],
) -> tuple[dict[str, str], dict[str, str]]:
    """Map Protect camera IDs and MACs to display names, keeping configured aliases ahead."""
    if not isinstance(cameras, list):
        raise ValueError("Expected a list of Protect cameras")
    normalized: dict[str, str] = {}
    display: dict[str, str] = {}
    for camera in cameras:
        if not isinstance(camera, dict):
            continue
        raw_id = camera.get("id")
        camera_id = raw_id.strip() if isinstance(raw_id, str) else ""
        raw_mac = camera.get("mac")
        camera_mac = raw_mac.strip() if isinstance(raw_mac, str) else ""
        if not camera_id and not camera_mac:
            continue
        alias = _lookup_configured_camera_name(configured_cameras, camera_id, camera_mac)
        raw_name = alias or camera.get("name")
        if not isinstance(raw_name, str):
            continue
        clean_name = raw_name.strip()
        if not clean_name:
            continue
        if camera_mac:
            norm_mac = normalize_camera_id(camera_mac)
            normalized[norm_mac] = clean_name
            display[norm_mac] = clean_name
        if camera_id:
            normalized[normalize_camera_id(camera_id)] = clean_name
            display[camera_id] = clean_name
    return normalized, display


async def poll_protect_camera_names(
    config: Config,
    on_cameras: Callable[[Any], None],
) -> None:
    """Periodically refresh Protect camera names via the Integration API."""
    controller = config.controller
    host = controller.host.strip("[]")
    url = URL.build(
        scheme="https",
        host=host,
        port=PROTECT_API_PORT,
        path="/proxy/protect/integration/v1/cameras",
    )
    fingerprint = None
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        while True:
            try:
                if fingerprint is None:
                    digest, _ = await asyncio.to_thread(
                        load_or_pin_fingerprint,
                        config.state_dir,
                        "api",
                        host,
                        PROTECT_API_PORT,
                        configured_fingerprint=controller.api_fingerprint,
                        auto_pin=controller.auto_pin_tls,
                    )
                    fingerprint = aiohttp.Fingerprint(bytes.fromhex(digest))
                async with session.get(
                    url,
                    headers={"X-API-KEY": controller.api_key},
                    ssl=fingerprint,
                    allow_redirects=False,
                ) as response:
                    if response.status != 200:
                        LOG.warning("Protect camera name lookup returned HTTP %d", response.status)
                    else:
                        on_cameras(await response.json())
            except (OSError, ValueError, aiohttp.ClientError) as exc:
                LOG.warning("Protect camera name lookup failed (%s)", type(exc).__name__)
            await asyncio.sleep(CAMERA_NAME_REFRESH_SECONDS)


@dataclass
class PairedCameraState:
    device_id: str  # Paired camera uppercase MAC
    stream_url: str
    width: int = 1920
    height: int = 1080
    fps: int = 25
    audio: bool = True
    destination: str = ""
    stream_name: str = ""
    relay_channel: str = "video1"
    channels: dict[str, tuple[str, str]] = field(default_factory=dict)
    enabled_types: set[str] = field(default_factory=lambda: {"person", "vehicle", "animal"})
    zones: list[SmartZone] | None = None
    exclude_zones: list[SmartZone] = field(default_factory=list)
    lines: list[SmartLine] = field(default_factory=list)
    loiter_zones: list[SmartLoiterZone] = field(default_factory=list)
    relay: FlvStreamRelay | None = None
    analyzer_task: asyncio.Task[None] | None = None
    tracker: SmartDetectTracker | None = None
    latest_frame: bytes = b""
    latest_frame_at: float = 0.0  # monotonic seconds when the analyzer stored latest_frame
    snapshot_frames: AnalyzerSnapshotFrames | None = None  # running analyzer's snapshot_max_width output
    snapshot_tasks: set[asyncio.Task[bytes | None]] = field(default_factory=set)
    stopping_pipelines: bool = False
    events_emitted: int = 0
    frames_analyzed: int = 0
    analyzer_timeline_ms: float = 0.0
    analyzer_disconnected_at: float | None = None
    enabled_audio_types: set[str] = field(default_factory=set)  # Protect ChangeAudioEventsSettings
    audio_speak_enabled: bool = False  # Mirror of "alrmSpeak" in enabled_audio_types
    audio_vad_task: asyncio.Task[None] | None = None
    audio_tracker: AudioEventTracker | None = None
    audio_events_emitted: int = 0
    audio_events_by_type: dict[str, int] = field(default_factory=dict)
    last_face_scan: float = 0.0  # monotonic seconds of the last native face scan
    faces_detected: int = 0
    lpr_last_mono: float = 0.0
    plates_recognized: int = 0
    plate_votes: dict[int, PlateVoteTracker] = field(default_factory=dict)
    hwaccel_disabled: bool = False
    hwaccel_backend: str | None = None
    package_state: PackageCameraState | None = None
    packages_detected: int = 0
    # Protect's own restream (ip, port, uri) for a non-AI UniFi camera paired via UiStreamControl
    ui_source: dict[str, Any] | None = None


# Native Protect face scans run at most this often per camera while a person is visible.
FACE_SCAN_INTERVAL_S = 1.5
# A quality=max snapshot uses the analyzer's frames only while they are this recent.
LIVE_FRAME_MAX_AGE_S = 10.0
SOURCE_SNAPSHOT_TIMEOUT_S = 8.0
# The session has no read timeout and heartbeats start only after the upgrade, so bound the handshake.
WS_HANDSHAKE_TIMEOUT_S = 30.0
# AI Port LPR runs at most this often per camera while a vehicle is visible.
LPR_MIN_INTERVAL_S = 1.5
LPR_MOTION_INTERVAL_S = 2.5
SMART_DETECT_TYPES = frozenset({"person", "vehicle", "animal", "package"})
# Smart detect object types Protect may enable via ChangeSmartDetectSettings objectTypes.
SMART_DETECT_OBJECT_TYPES = frozenset({"person", "vehicle", "animal", "licensePlate", "package"})


def person_face_regions(
    dets: list[Any], *, limit: int = 4
) -> list[tuple[float, float, float, float]]:
    """Normalized head-and-shoulders search regions for the person detections in a frame."""
    regions: list[tuple[float, float, float, float]] = []
    persons = sorted(
        (d for d in dets if d.object_type == "person"), key=lambda d: -d.confidence
    )[:limit]
    for d in persons:
        x1, y1, x2, y2 = d.box_norm
        w, h = x2 - x1, y2 - y1
        region = (
            max(0.0, x1 - 0.2 * w),
            max(0.0, y1 - 0.1 * h),
            min(1.0, x2 + 0.2 * w),
            min(1.0, y1 + 0.6 * h),
        )
        if region[2] - region[0] > 0.01 and region[3] - region[1] > 0.01:
            regions.append(region)
    return regions


# Audio pipeline reads 8 Silero frames (256 ms of 16 kHz s16le mono) per batch.
AUDIO_VAD_BATCH_FRAMES = 8
AUDIO_VAD_BATCH_BYTES = AUDIO_VAD_BATCH_FRAMES * 512 * 2
AUDIO_VAD_FIRST_READ_TIMEOUT = 15.0  # No PCM at all within this -> treat the mic as silent
AUDIO_VAD_READ_TIMEOUT = 30.0
AUDIO_VAD_SILENT_BACKOFFS = (30.0, 60.0)


async def _stderr_tail(stream: asyncio.StreamReader) -> bytes:
    tail = bytearray()
    while chunk := await stream.read(4096):
        tail.extend(chunk)
        del tail[:-4096]
    return bytes(tail)


_NETWORK_FAILURE = re.compile(
    r"connection (?:refused|reset|timed out|closed|aborted)|timeout|timed out|end of file|"
    r"i/o error|input/output error|server returned [45]|(?:rtsp|http)[^\n]*\b[45]\d\d\b|"
    r"method \w+ failed: [45]\d\d|network is unreachable|no route to host|broken pipe|failed to resolve|"
    r"temporary failure in name resolution|network is down",
    re.IGNORECASE,
)
_HARDWARE_FAILURE = re.compile(
    r"va-?api|hwaccel|hwdownload|hwframe download|renderd|\bihd|libva|device creation failed|"
    r"videotoolbox|vtdecoder|cvpixelbuffer|scale_vt|hardware accelerator failed|"
    r"no such filter|impossible to convert between the formats",
    re.IGNORECASE,
)
_URI_CAMERA_SEGMENT_RE = re.compile(r"/camera/([^/]+)", re.IGNORECASE)
_URI_MAC_TOKEN_RE = re.compile(r"(?<![0-9A-F])[0-9A-F]{12}(?![0-9A-F])")
_LOCAL_FLV_INPUT = ("-f", "flv", "-analyzeduration", "500000", "-i", "pipe:0")


def _analyzer_scale(max_width: int, *, vaapi: bool) -> str:
    width = max(2, int(max_width))
    width -= width % 2
    if vaapi:
        return f"scale_vaapi=w='trunc(min(iw,{width})/2)*2':h=-2:format=nv12,hwdownload,format=nv12"
    return f"scale=w='trunc(min(iw,{width})/2)*2':h=-2"


def analyzer_video_filter(
    detect_fps: float,
    max_width: int,
    *,
    vaapi: bool = False,
    hwaccel: str | None = None,
    videotoolbox_format: str = "nv12",
    snapshot_max_width: int = 0,
) -> str:
    """ffmpeg -vf chain for the detector sampler: cap width at max_width, never upscale.

    Height is derived (-2 keeps aspect ratio and an even height). Detector boxes, zone tests and
    snapshot crops all work in normalized 0..1 / 0..1000 coordinates of whatever frame size this
    produces, so lowering the cap only reduces decode/scale/JPEG CPU (and snapshot resolution when
    there is no separate snapshot output).

    When ``vaapi=True`` (or ``hwaccel="vaapi"``), frames stay on GPU surfaces through ``fps`` and
    ``scale_vaapi`` so only the downscaled ``detect_fps`` frames are copied to system RAM. When
    ``hwaccel="videotoolbox"``, frames stay on VideoToolbox surfaces through ``fps`` before
    ``hwdownload`` and scaling; forcing ``videotoolbox_vld`` output also makes FFmpeg
    fail instead of silently falling back to software decode while Keystone reports VideoToolbox.

    With ``snapshot_max_width``, this is instead a -filter_complex graph that splits every sampled
    frame into ``[det]`` (``max_width``) and ``[snap]`` (``snapshot_max_width``) outputs, so the
    Nth snapshot frame is the Nth detector frame at higher resolution.
    """
    vaapi = vaapi or hwaccel == "vaapi"
    sample = f"fps={detect_fps}"
    if hwaccel == "videotoolbox":
        sample += f",hwdownload,format={videotoolbox_format}"
    detect = _analyzer_scale(max_width, vaapi=vaapi)
    if not snapshot_max_width:
        return f"{sample},{detect}"
    snapshot = _analyzer_scale(snapshot_max_width, vaapi=vaapi)
    return f"[0:v:0]{sample},split=2[d][s];[d]{detect}[det];[s]{snapshot}[snap]"


def build_analyzer_ffmpeg_args(
    *,
    ffmpeg_path: str,
    stream_url: str,
    detect_fps: float,
    analyze_max_width: int,
    vaapi_device: str | None = None,
    hwaccel_backend: str | None = None,
    videotoolbox_format: str = "nv12",
    snapshot_max_width: int = 0,
    snapshot_fd: int | None = None,
    stream_width: int = 1920,
    stream_height: int = 1080,
    stdin_flv: bool = False,
) -> list[str]:
    """Build the AI Port analyzer ffmpeg command (with optional hardware decode).

    With ``snapshot_fd``, ffmpeg also writes ``snapshot_max_width`` JPEGs of the same frames to
    that pipe (see ``analyzer_video_filter``); detector JPEGs stay on stdout as the last output.
    """
    # FFmpeg otherwise starts a thread per core for the decoder, the filter graph and each MJPEG
    # encoder, which costs hundreds of MB per camera on many-core hosts. The decoder still sees
    # every frame of the main stream, so software decode of streams above 1080p (1088 is the coded
    # H.264 height) keeps more threads to stay real time. Hardware decode gains nothing from them.
    hw_decode = hwaccel_backend == "videotoolbox" or bool(vaapi_device)
    decode_threads = 2 if hw_decode or stream_width * stream_height <= 1920 * 1088 else 4
    args = [
        ffmpeg_path,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        *([] if stdin_flv else ["-rtsp_transport", "tcp"]),
        "-threads",
        str(decode_threads),
        "-filter_threads",
        "1",
        "-filter_complex_threads",
        "1",
    ]
    filter_hwaccel: str | None = None
    if hwaccel_backend == "videotoolbox":
        filter_hwaccel = "videotoolbox"
        args.extend(
            [
                "-hwaccel",
                "videotoolbox",
                "-hwaccel_output_format",
                "videotoolbox_vld",
            ]
        )
    elif vaapi_device:
        filter_hwaccel = "vaapi"
        args.extend(
            [
                "-hwaccel",
                "vaapi",
                "-hwaccel_device",
                vaapi_device,
                "-hwaccel_output_format",
                "vaapi",
            ]
        )
    video_filter = analyzer_video_filter(
        detect_fps,
        analyze_max_width,
        hwaccel=filter_hwaccel,
        videotoolbox_format=videotoolbox_format,
        snapshot_max_width=snapshot_max_width if snapshot_fd is not None else 0,
    )
    jpeg_pipe = ["-threads", "1", "-f", "image2pipe", "-vcodec", "mjpeg"]
    args.extend(_LOCAL_FLV_INPUT if stdin_flv else ["-i", stream_url])
    if snapshot_fd is None:
        args.extend(["-an", "-vf", video_filter, "-q:v", "4", *jpeg_pipe, "pipe:1"])
    else:
        # CameraClock inserts its probe output before "-an" and its frame stats before the final
        # "pipe:1", so the detector output must stay last.
        args.extend([
            "-filter_complex", video_filter,
            "-map", "[snap]", "-q:v", "3", *jpeg_pipe, f"pipe:{snapshot_fd}",
            "-an", "-map", "[det]", "-q:v", "4", *jpeg_pipe, "pipe:1",
        ])
    return args


def iter_jpeg_frames(buf: bytearray) -> Iterator[bytes]:
    """Pop complete JPEGs off the front of an image2pipe buffer, leaving any partial frame."""
    while True:
        soi = buf.find(b"\xff\xd8")
        if soi == -1:
            if len(buf) > 2:
                del buf[:-2]
            return
        eoi = buf.find(b"\xff\xd9", soi + 2)
        if eoi == -1:
            if soi > 0:
                del buf[:soi]
            return
        frame = bytes(buf[soi : eoi + 2])
        del buf[: eoi + 2]
        yield frame


class AnalyzerSnapshotFrames:
    """Snapshot-resolution JPEGs from the analyzer's second ffmpeg output, paired by frame order.

    ffmpeg splits each sampled frame into both outputs, so the Nth JPEG here is the Nth detector
    frame. Frames stay until the analyzer moves past them (``advance``); ffmpeg blocks on the
    detector pipe, which bounds how many can pile up.
    """

    def __init__(self) -> None:
        read_fd, self.write_fd = os.pipe()
        self._read_file = os.fdopen(read_fd, "rb", buffering=0)
        self._frames: dict[int, bytes] = {}
        self.latest = b""  # newest complete JPEG, kept after advance() drops it
        self._count = 0
        self._next = 1  # oldest detector frame the analyzer may still ask for
        self._done = False
        self._arrived = asyncio.Event()
        self._transport: asyncio.ReadTransport | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start reading once ffmpeg holds its own copy of the write end."""
        self._close_writer()
        stream = asyncio.StreamReader()
        self._transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(stream), self._read_file
        )
        self._task = asyncio.create_task(self._read(stream))

    async def frame(self, index: int, timeout: float = 1.0) -> bytes | None:
        """The snapshot JPEG for 1-based detector frame ``index``, or None if it never arrives."""
        try:
            async with asyncio.timeout(timeout):
                while self._count < index and not self._done:
                    self._arrived.clear()
                    await self._arrived.wait()
        except TimeoutError:
            return None
        return self._frames.get(index)

    def advance(self, index: int) -> None:
        """Drop frames before 1-based detector frame ``index``; the analyzer never looks back."""
        while self._next < index:
            self._frames.pop(self._next, None)
            self._next += 1

    def close(self) -> None:
        self._close_writer()
        if self._task is not None:
            self._task.cancel()
        if self._transport is not None:
            self._transport.close()
        else:
            self._read_file.close()

    async def _read(self, stream: asyncio.StreamReader) -> None:
        buf = bytearray()
        try:
            while chunk := await stream.read(262144):
                buf.extend(chunk)
                for frame in iter_jpeg_frames(buf):
                    self._count += 1
                    self.latest = frame
                    if self._count >= self._next:
                        self._frames[self._count] = frame
                    self._arrived.set()
        finally:
            self._done = True
            self._arrived.set()

    def _close_writer(self) -> None:
        if self.write_fd >= 0:
            os.close(self.write_fd)
            self.write_fd = -1


class AiPortService:
    """Emulates a native UniFi UP AI PORT X (0xa5f5) supporting up to 10x 1080p ONVIF cameras."""

    def __init__(
        self,
        config: Config,
        *,
        expected_fingerprint: str,
        detector: YoloxDetector | CoralDetector | None = None,
        audio_vad: SileroVadDetector | None = None,
        audio_classifier: YamnetAudioClassifier | None = None,
        face_recognizer: FaceRecognizer | None = None,
        lpr: LicensePlateRecognizer | None = None,
        embedder: Embedder | None = None,
        package_detector: DFinePackageDetector | None = None,
        history: HistoryStore | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.history = history
        self.on_reset = on_reset
        # Shared with the AI Key worker (no duplicate model weights in RAM).
        self.face_recognizer = face_recognizer
        self.lpr = lpr
        self.embedder = embedder
        self.animal_verifier = AnimalVerifier(config.aiport, embedder)
        self.expected_fingerprint = expected_fingerprint
        self.state_dir = config.state_dir / "aiport"
        self.store = DeviceStateStore(self.state_dir, config.aiport.mac)
        if not self.store.state.get("device_id"):
            self.store.state["device_id"] = str(uuid.uuid4())
            self.store.save()

        yolox = detector or YoloxDetector(
            model_dir=Path(config.aiport.detector_model_dir or (config.state_dir / "models" / "yolox")),
            variant=config.aiport.detector_variant,
            auto_download=config.aiport.detector_auto_download,
            threads=config.aiport.detector_threads,
            confidence_threshold=config.aiport.confidence_threshold,
            acceleration=config.acceleration,
        )
        self.detector: YoloxDetector | CoralDetector = yolox
        if detector is None and config.aiport.detector_backend == "coral":
            self.detector = CoralDetector(
                model_dir=Path(config.aiport.coral_model_dir),
                auto_download=config.aiport.detector_auto_download,
                confidence_threshold=config.aiport.confidence_threshold,
                device=config.aiport.coral_device,
                fallback=yolox,
            )
        self.snapshots = SnapshotRingBuffer(max_items=256)
        # Lazy: each audio model is only fetched/loaded when a camera actually enables it.
        self.audio_vad = audio_vad or SileroVadDetector(
            model_dir=Path(
                config.aiport.audio_vad_model_dir or (config.state_dir / "models" / "silero-vad")
            ),
            auto_download=config.aiport.audio_vad_auto_download,
            threads=config.aiport.audio_vad_threads,
            min_dbfs=config.aiport.audio_vad_min_dbfs,
        )
        self.audio_classifier = audio_classifier or YamnetAudioClassifier(
            model_dir=Path(
                config.aiport.audio_alarms_model_dir or (config.state_dir / "models" / "yamnet")
            ),
            auto_download=config.aiport.audio_alarms_auto_download,
            threads=config.aiport.audio_alarms_threads,
            min_dbfs=config.aiport.audio_alarms_min_dbfs,
        )
        # Lazy: D-FINE is only fetched/loaded when >=1 paired camera has "package" enabled.
        self.package_detector = package_detector or DFinePackageDetector(
            model_dir=Path(
                config.aiport.package_model_dir or (config.state_dir / "models" / "dfine-package")
            ),
            quantization=config.aiport.package_quantization,
            auto_download=config.aiport.package_auto_download,
            threads=config.aiport.package_threads,
            confidence_threshold=config.aiport.package_confidence_threshold,
            clip_verify=config.aiport.package_clip_verify,
            clip_min_margin=config.aiport.package_clip_min_margin,
            embedder=embedder,
        )

        self._started_at = time.monotonic()
        self._lock = asyncio.Lock()
        self._cameras_lock = asyncio.Lock()
        self._active_detections = 0
        self._detection_idle = asyncio.Event()
        self._detection_idle.set()
        self._wake = asyncio.Event()
        self._auth_limiter = AuthRateLimiter()
        self._msg_id = 1
        self._clock_offset_ms = 0
        self._pending_time_sync: dict[int, int] = {}
        self._sessions: dict[str, float] = {}

        self._client_ssl: ssl.SSLContext | None = None
        self._server_ssl: ssl.SSLContext | None = None
        self._mgmt_runner: web.AppRunner | None = None
        self._session: aiohttp.ClientSession | None = None
        self._upload_session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._task: asyncio.Task[None] | None = None
        self._camera_names_task: asyncio.Task[None] | None = None
        self._protect_camera_names: dict[str, str] = {}
        self._protect_camera_display_names: dict[str, str] = {}
        self._state_epoch = 0
        self._adoption_generation = 0
        self._resetting = False
        self._stopping = False
        self._cameras: dict[str, PairedCameraState] = {}
        # Keyed by id(cam) so a fresh pairing may reuse the same device ID while the
        # previous camera object is still being stopped.
        self._retiring_cameras: dict[int, PairedCameraState] = {}
        self._retiring_tasks: dict[int, asyncio.Task[None]] = {}

        self.connected = False
        self.authenticated = False
        self.connections = 0
        self.last_error: str | None = None
        self.command_counts: dict[str, int] = {}
        self.total_smart_events = 0
        self.total_audio_events = 0
        self.total_audio_events_by_type: dict[str, int] = {}
        self._audio_event_seq: dict[str, int] = {}
        self.total_faces = 0
        self.total_packages = 0
        self._package_retry_after = 0.0
        self.total_plates = 0
        self.recent_activity: deque[dict[str, Any]] = deque(maxlen=ACTIVITY_MAX_ITEMS)

    def _camera_name(self, device_id: str) -> str:
        return (
            _lookup_configured_camera_name(self.config.cameras, device_id)
            or self.lookup_protect_camera_name(device_id)
        )

    def lookup_protect_camera_name(self, camera_id: str) -> str:
        return self._protect_camera_names.get(normalize_camera_id(camera_id), "")

    @property
    def protect_camera_names(self) -> dict[str, str]:
        return dict(self._protect_camera_display_names)

    @property
    def paired_protect_camera_names(self) -> dict[str, str]:
        paired = {normalize_camera_id(cid) for cid in self._cameras}
        return {
            cid: name
            for cid, name in self._protect_camera_display_names.items()
            if normalize_camera_id(cid) in paired
        }

    def _update_camera_names(self, cameras: Any) -> None:
        self._protect_camera_names, self._protect_camera_display_names = (
            parse_protect_camera_names(cameras, self.config.cameras)
        )

    @property
    def native_faces_enabled(self) -> bool:
        """Advertise/emit Protect "face" smart detections (shared FaceRecognizer attached)."""
        return bool(
            self.face_recognizer is not None
            and self.config.faces.enabled
            and self.config.faces.native_protect
        )
    @property
    def bind_host(self) -> str:
        return self.config.effective_aiport_bind_host or "0.0.0.0"

    @property
    def advertise_ip(self) -> str:
        return self.config.effective_aiport_advertise_ip

    @property
    def mac(self) -> str:
        return self.store.mac

    @property
    def adopted(self) -> bool:
        return self.store.adopted

    @property
    def device_id(self) -> str:
        return str(self.store.state["device_id"])

    def _next_msg_id(self) -> int:
        mid = self._msg_id
        self._msg_id += 1
        return mid

    def _credential_snapshot(self) -> tuple[dict[str, Any] | None, bool]:
        cred = self.store.state.get("credential")
        return (dict(cred) if isinstance(cred, dict) else None), self.store.adopted

    def _password_matches(self, username: str | None, password: str | None) -> bool:
        stored_cred, adopted = self._credential_snapshot()
        return verify_credential_sync(
            username,
            password,
            stored_cred=stored_cred,
            adopted=adopted,
            config_username=self.config.aiport.username,
            config_password=self.config.aiport.password,
        )

    def _set_password(self, username: str, new_password: str) -> None:
        self.store.state["credential"] = hash_password_sync(username, new_password)
        self.store.save()

    def get_discovery_info(self) -> dict[str, Any]:
        return {
            "type": self.config.aiport.model,
            "sysid": self.config.aiport.sysid,
            "version": self.config.aiport.firmware_version,
            "mac": self.mac,
            "uptime": int(time.monotonic() - self._started_at),
        }

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "model": self.config.aiport.model,
            "sysid": self.config.aiport.sysid,
            "mac": self.mac,
            "adopted": self.adopted,
            "connected": self.connected,
            "authenticated": self.authenticated,
            "connections": self.connections,
            "lastError": self.last_error,
            "totalSmartEvents": self.total_smart_events,
            "detectorProvider": getattr(self.detector, "active_provider", "unknown"),
            "animalVerification": self.animal_verifier.status(),
            "analyzeMaxWidth": self.config.aiport.analyze_max_width,
            "audioVadEnabled": bool(self.config.aiport.audio_vad_enabled),
            "audioVad": self.audio_vad.status(),
            "audioAlarmsEnabled": bool(self.config.aiport.audio_alarms_enabled),
            "audioClassifier": self.audio_classifier.status(),
            "totalAudioEvents": self.total_audio_events,
            "audioEventsByType": dict(self.total_audio_events_by_type),
            "nativeFaces": self.native_faces_enabled,
            "totalFaces": self.total_faces,
            "licensePlateRecognition": self.lpr_advertised,
            "totalPlates": self.total_plates,
            "packageDetection": {
                "enabled": self.package_advertised,
                **self.package_detector.status(),
                "totalPackages": self.total_packages,
            },
            "pairedCameras": [
                {
                    "deviceId": cam.device_id,
                    "name": self._camera_name(cam.device_id),
                    "width": cam.width,
                    "height": cam.height,
                    "fps": cam.fps,
                    "streamName": cam.stream_name,
                    "relayRunning": bool(cam.relay and cam.relay.running),
                    "channels": cam.relay.channel_status() if cam.relay else {},
                    "bytesSent": cam.relay.bytes_sent if cam.relay else 0,
                    "framesAnalyzed": cam.frames_analyzed,
                    "eventsEmitted": cam.events_emitted,
                    "enabledTypes": sorted(cam.enabled_types),
                    "audioSpeakEnabled": cam.audio_speak_enabled,
                    "enabledAudioTypes": sorted(cam.enabled_audio_types),
                    "audioVadRunning": bool(
                        cam.audio_vad_task is not None and not cam.audio_vad_task.done()
                    ),
                    "audioEventsEmitted": cam.audio_events_emitted,
                    "audioEventsByType": dict(cam.audio_events_by_type),
                    "facesDetected": cam.faces_detected,
                    "licensePlateEnabled": "licensePlate" in cam.enabled_types,
                    "platesRecognized": cam.plates_recognized,
                    "vaapiActive": cam.hwaccel_backend == "vaapi",
                    "hwaccelBackend": cam.hwaccel_backend,
                    "packageEnabled": self.package_advertised and ("package" in cam.enabled_types),
                    "packagesDetected": cam.packages_detected,
                }
                for cam in self._cameras.values()
            ],
        }

    @property
    def lpr_advertised(self) -> bool:
        """Native AI Port LPR: a shared recognizer is attached and lpr.native_protect is on."""
        return bool(
            self.lpr is not None and self.config.lpr.enabled and self.config.lpr.native_protect
        )

    @property
    def package_advertised(self) -> bool:
        """Native AI Port package detection (Protect ``package`` + ``packageMaincam``)."""
        return bool(self.config.aiport.package_enabled)

    def _tracker_types(self, cam: PairedCameraState) -> set[str]:
        types = set(cam.enabled_types)
        if "licensePlate" in types and self.lpr_advertised:
            types.add("vehicle")  # Plates are read off tracked vehicles
        return types

    @property
    def supported_audio_types(self) -> tuple[str, ...]:
        """Protect ``AUDIO_TYPES`` advertised for audio-capable paired cameras."""
        ap = self.config.aiport
        return tuple(
            t
            for t in ALL_PROTECT_AUDIO_TYPES
            if (t == SPEAK_TYPE and ap.audio_vad_enabled)
            or (t != SPEAK_TYPE and ap.audio_alarms_enabled)
        )

    def _features_payload(self, *, has_audio: bool = True) -> dict[str, Any]:
        smart_detect = ["person", "vehicle", "animal", "lineCrossing", "lineCrossingCounting"]
        if self.package_advertised:
            # Protect 7.4 uses "package" for smartDetectTypes and "packageMaincam" for
            # hasPackageZoneSupportForPrimaryLens (package zones on the primary camera lens).
            smart_detect.extend(["package", "packageMaincam"])
        if self.lpr_advertised:
            # Protect excludes AI-Port-paired cameras from AI Key Legacy Camera Enhancement and
            # expects the AI Port itself to emit license plates in EventSmartDetect.
            smart_detect.append("licensePlate")
        if has_audio and self.supported_audio_types:
            # Protect derives featureFlags.smartDetectAudioTypes from this list (AUDIO_TYPES),
            # unlocking speech detection (+ Speech-to-Text) and Smart Audio alarms per camera.
            smart_detect.extend(self.supported_audio_types)
        if self.native_faces_enabled:
            # Protect excludes AI-Port-paired cameras from AI Key Legacy Camera Enhancement and
            # instead expects "face" tracks in this device's own EventSmartDetect stream.
            smart_detect.append("face")
        return {
            "smartDetect": smart_detect,
            "motionDetect": ["enhanced", "stable"],
            "smartDetectZones": True,
            "smartDetectLines": True,
            "smartDetectLoiterZones": True,
            "excludeZone": {"maxZones": 16, "rectangleOnly": False},
            "squareEventThumbnail": True,
            "fullHdSnapshot": True,
            "supportAccessLPOnly": True,
            "audio": ["aac"] if has_audio else [],
            "audioCodecs": ["aac"] if has_audio else [],
            "audioStyle": ["nature"],
            "videoCodecs": ["h264"],
            "videoMode": ["default"],
            "videoModeMaxFps": [30],
            "mic": bool(has_audio),
            "speaker": False,
            "ledIR": False,
            "truedaynight": False,
            "streamEncryptable": False,
            "edgeRecording": False,
            "packageCamera": False,
            "privacyMasks": {"maxMasks": 0},
        }

    @staticmethod
    def _video_channel_payload(
        *,
        name: str,
        width: int,
        height: int,
        fps: int,
        max_bitrate: int,
        min_bitrate: int = 32000,
        stream_id: int = 1,
        stream_ordinal: int = 0,
        destination: str = "",
        stream_name: str = "",
    ) -> dict[str, Any]:
        return {
            "avSerializer": {
                "type": "extendedFlv",
                "destinations": [destination] if destination else [],
                "parameters": {"streamName": stream_name},
            },
            "autoBitrate": True,
            "autoFps": True,
            "bitRateCbrAvg": max_bitrate,
            "bitRateVbrMax": max_bitrate,
            "bitRateVbrMin": min_bitrate,
            "currentVbrBitrate": max_bitrate,
            "enabled": True,
            "fps": fps,
            "gopModel": 0,
            "height": height,
            "horizontalFlip": False,
            "idrInterval": 5,
            "isCbr": False,
            "maxFps": max(30, fps),
            "minClientAdaptiveBitRate": 0,
            "minMotionAdaptiveBitRate": 0,
            "name": name,
            "sourceId": 0,
            "streamId": stream_id,
            "streamOrdinal": stream_ordinal,
            "type": "h264",
            "validBitrateRangeMax": max_bitrate,
            "validBitrateRangeMin": min_bitrate,
            "validFpsValues": [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 30],
            "verticalFlip": False,
            "width": width,
        }

    @staticmethod
    def _audio_settings_payload(*, enabled: bool = True) -> dict[str, Any]:
        return {
            "bitRate": 64000,
            "channels": 1,
            "description": "audio",
            "enableTemporalNoiseShaping": False,
            "enabled": enabled,
            "mode": "aac",
            "quality": 0,
            "sampleRate": 48000,
            "type": "aac",
            "volume": 100 if enabled else 0,
        }

    def create_mgmt_app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024)
        for ver in ("1.1", "1.2"):
            app.router.add_post(f"/api/{ver}/login", self._http_login)
            app.router.add_post(f"/api/{ver}/manage", self._http_manage)
            app.router.add_get(f"/api/{ver}/status", self._http_status)
            app.router.add_get(f"/api/{ver}/info", self._http_status)
            app.router.add_post(f"/api/{ver}/info", self._http_status)
        app.router.add_get("/api/info", self._http_status)
        return app

    def _session_valid(self, request: web.Request) -> bool:
        sid = request.cookies.get("AIROS_SESSIONID")
        if not sid:
            return False
        now = time.monotonic()
        # Prune expired sessions
        expired = [k for k, exp in self._sessions.items() if exp <= now]
        for k in expired:
            self._sessions.pop(k, None)
        for existing, exp in self._sessions.items():
            if hmac.compare_digest(sid, existing) and exp > now:
                return True
        return False

    async def _http_login(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "Invalid JSON"}, status=422)
        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object required"}, status=422)
        async with self._lock:
            stored_cred, adopted = self._credential_snapshot()
            epoch = self._state_epoch
        matched, retry_after = await self._auth_limiter.verify_password(
            request.remote,
            body.get("username"),
            body.get("password"),
            stored_cred=stored_cred,
            adopted=adopted,
            config_username=self.config.aiport.username,
            config_password=self.config.aiport.password,
        )
        if retry_after > 0:
            return web.json_response(
                {"error": "Too many authentication attempts"},
                status=429,
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )
        if not matched:
            return web.json_response({"error": "Invalid credentials"}, status=401)
        async with self._lock:
            if self._resetting:
                return web.json_response({"error": "Device reset in progress"}, status=409)
            if epoch != self._state_epoch:
                return web.json_response({"error": "Device reset"}, status=409)
            sid = secrets.token_hex(16)
            if len(self._sessions) >= 64:
                oldest = min(self._sessions, key=self._sessions.__getitem__)
                self._sessions.pop(oldest, None)
            self._sessions[sid] = time.monotonic() + 3600.0
        resp = web.json_response({"status": "ok"})
        resp.set_cookie("AIROS_SESSIONID", sid, httponly=True, path="/")
        return resp

    async def _http_status(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "name": self.config.aiport.hostname,
                "mac": self.mac,
                "model": self.config.aiport.model,
                "sysid": self.config.aiport.sysid,
                "firmwareVersion": self.config.aiport.firmware_version,
                "uptime": int(time.monotonic() - self._started_at),
                "adopted": self.adopted,
            }
        )

    async def _http_manage(self, request: web.Request) -> web.Response:
        controller = self.config.controller
        controller_ips = await asyncio.to_thread(resolve_controller_ips, controller.host)
        if not is_controller_peer(
            request.remote, controller.host, controller.trusted_peers, controller_ips=controller_ips
        ):
            LOG.warning(
                "Rejected AI Port %s from unauthorized peer %s (controller %s, trusted peers %s)",
                request.path,
                request.remote,
                controller.host,
                controller.trusted_peers,
            )
            return web.json_response({"error": "Controller host not allowed"}, status=403)

        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "Invalid JSON"}, status=422)
        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object required"}, status=422)

        mgmt = body.get("mgmt") if isinstance(body.get("mgmt"), dict) else body
        token = mgmt.get("token")
        hosts = mgmt.get("hosts")
        if not isinstance(token, str) or not token:
            return web.json_response({"error": "Missing adoption token"}, status=400)
        if not isinstance(hosts, list) or not hosts:
            return web.json_response({"error": "Missing controller hosts"}, status=400)

        async with self._lock:
            epoch = self._state_epoch
        if "username" in body or "password" in body:
            async with self._lock:
                stored_cred, adopted = self._credential_snapshot()
            matched_pw, retry_after = await self._auth_limiter.verify_password(
                request.remote,
                body.get("username"),
                body.get("password"),
                stored_cred=stored_cred,
                adopted=adopted,
                config_username=self.config.aiport.username,
                config_password=self.config.aiport.password,
            )
            if retry_after > 0:
                return web.json_response(
                    {"error": "Too many authentication attempts"},
                    status=429,
                    headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
                )
            if not matched_pw:
                LOG.warning("Rejected AI Port /api/1.2/manage from %s: invalid credentials", request.remote)
                return web.json_response({"error": "Invalid credentials"}, status=401)
            session_checked = True
        else:
            session_checked = False

        async with self._lock:
            if self._resetting:
                return web.json_response({"error": "Device reset in progress"}, status=409)
            if epoch != self._state_epoch:
                return web.json_response({"error": "Device reset"}, status=409)
            if not session_checked and not self._session_valid(request):
                LOG.warning("Rejected AI Port /api/1.2/manage from %s: unauthenticated", request.remote)
                return web.json_response({"error": "Authentication required"}, status=401)

            if self.store.adopted:
                return web.json_response({"error": "Already adopted"}, status=409)

            if not matches_controller_hosts(
                hosts,
                controller.host,
                controller.control_port,
                controller_ips=controller_ips,
            ):
                LOG.warning("Rejected AI Port /api/1.2/manage: host mismatch (%r)", hosts)
                return web.json_response({"error": "Controller host mismatch"}, status=400)

            self.store.state["management"] = {
                "token": token,
                "hosts": [f"{self.config.controller.host}:{self.config.controller.control_port}"],
                "protocol": "wss",
            }
            self.store.save()
            self._adoption_generation += 1
            self._wake.set()
            ws = self._ws
        if ws is not None and not ws.closed:
            await ws.close()
        LOG.info("Accepted Protect AI Port adoption from %s; connecting avclient WSS", request.remote)
        return web.json_response({"status": "ok"})

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping = False
        cert_path, key_path = ensure_device_certificate(
            self.state_dir, self.mac, self.advertise_ip
        )
        self._client_ssl = build_client_ssl_context(cert_path, key_path)
        self._server_ssl = (
            build_server_ssl_context(cert_path, key_path)
            if self.config.aiport.mgmt_use_tls
            else None
        )

        # Warm YOLOX detector upfront so pairing a camera emits smart events immediately
        await self.detector.prepare()

        # Scrub any legacy persisted paired_cameras (Protect re-sends fresh RTSP URLs via runAllStreams)
        if "paired_cameras" in self.store.state:
            self.store.state.pop("paired_cameras", None)
            self.store.save()

        # Start HTTPS /api/1.2/* management server
        mgmt_app = self.create_mgmt_app()
        self._mgmt_runner = web.AppRunner(mgmt_app, access_log=None)
        await self._mgmt_runner.setup()
        sockets = []
        port = self.config.aiport.mgmt_port
        if port not in (0, 443):
            LOG.warning(
                "AI Port mgmt_port is %d, but UniFi Protect hardcodes TCP 443 for AI Port adoption; "
                "adoption will fail unless port 443 is redirected to %d.",
                port,
                port,
            )
        try:
            if port == 443:
                sockets = activated_sockets(AIPORT_SOCKET)
            if sockets:
                for sock in sockets:
                    await web.SockSite(self._mgmt_runner, sock, ssl_context=self._server_ssl).start()
            else:
                await web.TCPSite(
                    self._mgmt_runner,
                    host=self.bind_host,
                    port=port,
                    ssl_context=self._server_ssl,
                ).start()
        except BaseException as exc:
            await self._mgmt_runner.cleanup()
            for sock in sockets:
                sock.close()
            if isinstance(exc, PermissionError) and sys.platform == "darwin" and port == 443:
                if self.config.device.enabled:
                    hint = "Run 'sudo keystone macos install-daemons', or use the README's pf redirect."
                else:
                    hint = "Use a dedicated launchd plist with socket activation, or use the README's pf redirect."
                raise PermissionError(f"AI Port TCP 443 requires launchd socket activation. {hint}") from exc
            if isinstance(exc, OSError) and exc.errno == errno.EADDRINUSE:
                if port == 443:
                    msg = (
                        f"AI Port failed to bind {self.bind_host}:443 (address already in use). "
                        "Another service on this host (such as a NAS web UI or reverse proxy) owns TCP 443. "
                        "UniFi Protect hardcodes port 443 for AI Port adoption, so changing aiport.mgmt_port "
                        "alone will fail adoption. Move the conflicting service off port 443, give the AI Port "
                        "its own LAN IP (aiport.bind_host + aiport.advertise_ip or Docker macvlan), or set "
                        "aiport.enabled: false."
                    )
                else:
                    msg = f"AI Port failed to bind {self.bind_host}:{port} (address already in use)."
                LOG.error("%s", msg)
                raise OSError(exc.errno, msg) from exc
            raise
        LOG.info(
            "AI Port management %s listening on %s:%d (MAC=%s, IP=%s, model=%s)",
            "HTTPS" if self._server_ssl else "HTTP",
            self.bind_host,
            self.config.aiport.mgmt_port,
            self.mac,
            self.advertise_ip,
            self.config.aiport.model,
        )

        connector = PinnedTCPConnector(
            ssl_context=self._client_ssl,
            expected_fingerprint=self.expected_fingerprint,
        )
        self._session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
        )
        upload_connector = PinnedTCPConnector(
            ssl_context=self._client_ssl,
            expected_fingerprint=self.expected_fingerprint,
        )
        self._upload_session = aiohttp.ClientSession(
            connector=upload_connector,
            timeout=aiohttp.ClientTimeout(total=20, sock_connect=10),
        )
        self._task = asyncio.create_task(self._run_loop(), name="keystone-aiport")
        if self.config.controller.api_key:
            self._camera_names_task = asyncio.create_task(
                poll_protect_camera_names(self.config, self._update_camera_names),
                name="keystone-aiport-camera-names",
            )

    async def stop(self) -> bool:
        first_ok = True
        # Invalidate in-flight RPC mutations before awaiting optional helpers or cameras.
        self._stopping = True
        async with self._lock:
            self._state_epoch += 1
        if self._camera_names_task is not None:
            self._camera_names_task.cancel()
            await join_cancelled_task(self._camera_names_task)
            self._camera_names_task = None
        # Flush active audio events while the avclient socket is still writable.
        try:
            first_ok = bool(await self._clear_camera_pipelines())
        except Exception:
            LOG.exception("AI Port camera cleanup failed during shutdown; retained for retry")
            first_ok = False
        if self._task is not None:
            self._task.cancel()
            await join_cancelled_task(self._task)
            self._task = None
        # Catch cameras a late handler paired before cancellation. The second pass decides
        # the final outcome: a successful retry means no work remains.
        try:
            cleanup_ok = bool(await self._clear_camera_pipelines())
        except Exception:
            LOG.exception("AI Port late camera cleanup failed during shutdown; retained for retry")
            cleanup_ok = False
        if not first_ok and cleanup_ok:
            LOG.warning("AI Port camera cleanup failed on the first pass but completed on retry")
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        self._ws = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        if self._upload_session is not None and not self._upload_session.closed:
            await self._upload_session.close()
        self._upload_session = None
        await self.animal_verifier.close()
        if self._mgmt_runner is not None:
            await self._mgmt_runner.cleanup()
            self._mgmt_runner = None
        self.connected = False
        self.authenticated = False
        return cleanup_ok

    def _ws_url_and_headers(self) -> tuple[str, dict[str, str]]:
        host = self.config.controller.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        token = (self.store.state.get("management") or {}).get("token")
        url = f"wss://{host}:{self.config.controller.control_port}/camera/1.0/ws"
        if token and not self.adopted:
            url += f"?token={token}"
        headers = {
            "camera-mac": self.mac,
            "camera-model": self.config.aiport.sysid,
            "camera-ip": self.advertise_ip,
            "camera-firmware": self.config.aiport.firmware_version,
            "adopted": "true" if self.adopted else "false",
            "device-id": self.device_id,
        }
        return url, headers

    async def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stopping:
            self._wake.clear()
            has_token = bool((self.store.state.get("management") or {}).get("token"))
            if not self.adopted and not has_token:
                # Wait until Protect calls POST /api/1.2/manage
                await self._wake.wait()
                continue
            try:
                await self._connect_once()
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                self.authenticated = False
                self.last_error = redact_credentials(f"{type(exc).__name__}: {exc}")
                LOG.warning("AI Port avclient WSS disconnected (%s); retrying in %.0fs", self.last_error, backoff)
                backoff = min(30.0, backoff * 2)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=backoff)

    async def _send_msg(
        self,
        function_name: str,
        payload: dict[str, Any] | None = None,
        *,
        response_expected: bool = False,
        in_response_to: int = 0,
    ) -> int:
        ws = self._ws
        if ws is None or ws.closed:
            return 0
        mid = self._next_msg_id()
        wall_s = (int(time.time() * 1000) + self._clock_offset_ms) / 1000.0
        ts_iso = datetime.fromtimestamp(wall_s, tz=UTC).isoformat(timespec="milliseconds").replace(
            "+00:00", "Z"
        )
        frame = {
            "from": "ubnt_avclient",
            "to": "UniFiVideo",
            "responseExpected": response_expected,
            "functionName": function_name,
            "payload": payload if payload is not None else {},
            "messageId": mid,
            "inResponseTo": in_response_to,
            "timeStamp": ts_iso,
        }
        try:
            await ws.send_str(json.dumps(frame, separators=(",", ":")))
        except (aiohttp.ClientError, ConnectionError, RuntimeError) as exc:
            LOG.debug("Skipping avclient send %s on closing transport: %s", function_name, exc)
            return 0
        return mid

    async def _connect_once(self) -> None:
        assert self._session is not None
        async with self._lock:
            epoch = self._state_epoch
            generation = self._adoption_generation
        url, headers = self._ws_url_and_headers()
        handlers: set[asyncio.Task[None]] = set()
        time_sync_task: asyncio.Task[None] | None = None

        async with asyncio.timeout(WS_HANDSHAKE_TIMEOUT_S):
            ws = await self._session.ws_connect(
                url,
                protocols=("secure_transfer",),
                headers=headers,
                heartbeat=20,
                autoclose=True,
                autoping=True,
            )
        # aiohttp < 3.11 responses lack __aenter__; the old context manager only closed the socket.
        async with contextlib.AsyncExitStack() as stack:
            stack.push_async_callback(ws.close)
            async with self._lock:
                superseded = generation != self._adoption_generation
                if not superseded:
                    self._ws = ws
                    self.connected = True
                    self.authenticated = False
                    self.last_error = None
                    self.connections += 1
            if superseded:
                await ws.close()
                return
            LOG.info(
                "Connected AI Port avclient WSS to %s (MAC=%s, adopted=%s, protocol=%s)",
                url.split("?")[0],
                self.mac,
                self.adopted,
                ws.protocol,
            )

            # 1. Send ubnt_avclient_hello immediately
            uptime = max(1, int(time.monotonic() - self._started_at))
            await self._send_msg(
                "ubnt_avclient_hello",
                {
                    "adoptionCode": None,
                    "connectionHost": self.config.controller.host,
                    "connectionSecurePort": self.config.controller.control_port,
                    "fwVersion": self.config.aiport.firmware_version,
                    "hwrev": 1,
                    "idleTime": 0,
                    "ip": self.advertise_ip,
                    "mac": self.mac,
                    "model": self.config.aiport.model,
                    "name": self.config.aiport.hostname,
                    "protocolVersion": 67,
                    "rebootTimeoutSec": 30,
                    "semver": self.config.aiport.firmware_version,
                    "totalLoad": 0.1,
                    "upgradeTimeoutSec": 150,
                    "uptime": uptime,
                    "upSince": int(time.time() * 1000) - uptime * 1000,
                    "features": self._features_payload(),
                },
                response_expected=True,
            )

            time_sync_task = asyncio.create_task(self._time_sync_loop(), name="keystone-aiport-ts")

            try:
                async for msg in ws:
                    raw_text: str | None = None
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        raw_text = msg.data
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        raw_bytes = msg.data
                        if raw_bytes[:1] == b"\x78":
                            with contextlib.suppress(zlib.error):
                                raw_bytes = zlib.decompress(raw_bytes)
                        raw_text = raw_bytes.decode("utf-8", errors="replace")
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        raise ConnectionError(f"AI Port WSS error (close_code={ws.close_code})")
                    if raw_text is None:
                        continue
                    parsed = self._parse_msg(raw_text)
                    if parsed is None:
                        continue
                    if (
                        str(parsed.get("functionName") or "") == "factoryReset"
                        and not int(parsed.get("inResponseTo") or 0)
                    ):
                        # Commit the reset inline: a following CLOSE must not cancel the
                        # handler before it persists the unadopted state. A failed or
                        # superseded reset leaves the connection alive.
                        if await self._handle_msg(parsed, epoch, generation):
                            break
                        continue
                    task = asyncio.create_task(
                        self._handle_msg(parsed, epoch, generation)
                    )
                    handlers.add(task)
                    task.add_done_callback(handlers.discard)
            finally:
                owned: list[asyncio.Task[None]] = []
                if time_sync_task is not None:
                    time_sync_task.cancel()
                    owned.append(time_sync_task)
                for task in handlers:
                    task.cancel()
                owned.extend(handlers)
                try:
                    if owned:
                        await asyncio.gather(*owned, return_exceptions=True)
                finally:
                    self._ws = None
                    self.connected = False
                    self.authenticated = False

    async def _time_sync_loop(self) -> None:
        while True:
            await asyncio.sleep(30.0)
            if self._ws is None or self._ws.closed:
                return
            t0 = int(time.time() * 1000)
            mid = await self._send_msg("ubnt_avclient_timeSync", {}, response_expected=True)
            if mid:
                self._pending_time_sync[mid] = t0

    def _parse_msg(self, raw: str) -> dict[str, Any] | None:
        try:
            msg = json.loads(raw)
        except ValueError:
            LOG.warning("Invalid JSON from Protect avclient: %r", raw[:120])
            return None
        return msg if isinstance(msg, dict) else None

    async def _handle_msg(
        self, msg: dict[str, Any], epoch: int, generation: int
    ) -> bool:
        fn = str(msg.get("functionName") or "")
        msg_id = int(msg.get("messageId") or 0)
        in_resp = int(msg.get("inResponseTo") or 0)
        resp_expected = bool(msg.get("responseExpected", False))
        payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}

        if in_resp:
            if fn == "ubnt_avclient_timeSync" and in_resp in self._pending_time_sync:
                t0 = self._pending_time_sync.pop(in_resp)
                t3 = int(time.time() * 1000)
                t1 = int(payload.get("t1") or 0)
                t2 = int(payload.get("t2") or 0)
                if t1 and t2:
                    self._clock_offset_ms = ((t1 - t0) + (t2 - t3)) // 2
            elif fn == "ubnt_avclient_hello":
                LOG.info(
                    "AI Port hello acknowledged by Protect (%s %s)",
                    payload.get("controllerName", "?"),
                    payload.get("controllerVersion", "?"),
                )
            return False

        self.command_counts[fn] = self.command_counts.get(fn, 0) + 1
        LOG.debug("AI Port RPC: %s (id=%d, resp=%s)", fn, msg_id, resp_expected)

        reset_committed = False
        try:
            try:
                reply = await self._dispatch_rpc(fn, payload, epoch, generation)
                reset_committed = fn == "factoryReset" and bool(
                    reply.pop("_resetCommitted", False)
                )
            except Exception as exc:
                LOG.exception("AI Port RPC %s failed: %s", fn, exc)
                reply = {"status": "error", "description": str(exc)}

            if resp_expected:
                await self._send_msg(fn, reply, response_expected=False, in_response_to=msg_id)
        finally:
            if fn == "factoryReset":
                # Hold the enrollment barrier through the reply attempt; a failed or
                # superseded reset never reaches this commit flag.
                self._resetting = False
            if reset_committed:
                # The owning reader breaks out after this inline reset and closes its own
                # socket; waking the loop is the only signal it needs.
                self._wake.set()
                if self.on_reset is not None:
                    try:
                        self.on_reset()
                    except Exception:
                        LOG.exception("AI Port reset callback failed")
        return reset_committed

    def _is_current(self, epoch: int) -> bool:
        """A connection that predates an adoption reset must not mutate state."""
        return epoch == self._state_epoch

    async def _dispatch_rpc(
        self,
        fn: str,
        payload: dict[str, Any],
        epoch: int | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        if epoch is None:
            epoch = self._state_epoch
        if generation is None:
            generation = self._adoption_generation
        if fn == "ubnt_avclient_paramAgreement":
            async with self._lock:
                if generation != self._adoption_generation:
                    return {"status": "error", "description": "connection superseded"}
                if not self._is_current(epoch):
                    return {"status": "error", "description": "device reset"}
                if not self.store.adopted:
                    self.store.state["adopted"] = True
                    mgmt = self.store.state.get("management")
                    if isinstance(mgmt, dict):
                        mgmt.pop("token", None)
                    self.store.save()
                    LOG.info("AI Port adoption confirmed by Protect paramAgreement!")
                self.authenticated = True
            return {
                "authToken": secrets.token_hex(16),
                "features": self._features_payload(),
            }

        if fn == "GetStreamList":
            return {
                "list": [
                    {
                        "deviceID": cam.device_id,
                        "points": 3,
                        "streamUrl": cam.stream_url,
                        "type": "ui" if cam.ui_source else "onvif",
                        **(cam.ui_source or {}),
                    }
                    for cam in self._cameras.values()
                ]
            }

        if fn == "ResetAIPortStreams":
            result = await self._clear_camera_pipelines(epoch)
            if result is None:
                return {"status": "error", "description": "device reset"}
            if not result:
                return {"status": "error", "description": "camera teardown failed"}
            LOG.info("ResetAIPortStreams cleared all active AI Port camera pipelines")
            return {"status": "ok"}

        if fn == "factoryReset":
            committed, cleanup_ok = await self._factory_reset(generation)
            if not committed:
                return {"status": "error", "description": "connection superseded"}
            if not cleanup_ok:
                return {
                    "status": "error",
                    "description": "camera teardown failed",
                    "_resetCommitted": True,
                }
            return {"status": "ok", "_resetCommitted": True}

        if fn in {"OnvifStreamControl", "UiStreamControl"} and not bool(
            payload.get("streaming", False)
        ):
            dev_id = str(payload.get("deviceID") or "").strip().upper()
            if not dev_id:
                return {"status": "error", "description": "missing deviceID"}
            result = await self._retire_camera(dev_id, epoch)
            if result is None:
                return {"status": "error", "description": "device reset"}
            if not result:
                return {"status": "error", "description": "camera teardown failed"}
            used_points = len(self._cameras) * 3
            LOG.info("AI Port unpaired/stopped ONVIF camera %s (usedPoints=%d)", dev_id, used_points)
            return {"status": "stopped", "usedPoints": used_points}

        if fn == "OnvifStreamControl":
            async with self._cameras_lock:
                if not self._is_current(epoch):
                    return {"status": "error", "description": "device reset"}
                return await self._handle_onvif_stream_control(payload)

        if fn == "UiStreamControl":
            async with self._cameras_lock:
                if not self._is_current(epoch):
                    return {"status": "error", "description": "device reset"}
                return await self._handle_ui_stream_control(payload)

        if fn == "ChangeVideoSettings":
            async with self._cameras_lock:
                if not self._is_current(epoch):
                    return {"status": "error", "description": "device reset"}
                return await self._handle_change_video_settings(payload)

        if fn == "ChangeAudioEventsSettings":
            async with self._cameras_lock:
                if not self._is_current(epoch):
                    return {"status": "error", "description": "device reset"}
                return await self._handle_change_audio_events_settings(payload)

        if fn == "GetRequest":
            return await self._handle_get_request(payload)

        if fn in {"UpdateSmartDetectSettings", "ChangeSmartDetectSettings"}:
            if not self._is_current(epoch):
                return {"status": "error", "description": "device reset"}
            return self._handle_smart_detect_settings(payload)

        if fn == "UpdateFaceDBRequest":
            # Protect pushes Known Faces DB changes to face-capable devices. Matching/naming lives
            # in Protect's ubnt_ai_daemon (we only publish embeddings), so just acknowledge it.
            LOG.debug("AI Port acknowledged UpdateFaceDBRequest")
            return {"status": "ok"}

        if fn == "UpdateUsernamePassword":
            user = payload.get("username")
            pw = payload.get("password")
            hashed_pw = payload.get("hashedPassword")
            if isinstance(user, str) and user:
                if isinstance(pw, str) and pw:
                    cred = await asyncio.to_thread(hash_password_sync, user, pw)
                    async with self._lock:
                        if not self._is_current(epoch):
                            return {"status": "error", "description": "device reset"}
                        self.store.state["credential"] = cred
                        self.store.save()
                    LOG.info("Rotated AI Port management password for user %s", user)
                elif isinstance(hashed_pw, str) and hashed_pw.startswith("$6$"):
                    async with self._lock:
                        if not self._is_current(epoch):
                            return {"status": "error", "description": "device reset"}
                        self.store.state["credential"] = {
                            "username": user,
                            "scheme": "sha512-crypt",
                            "crypt_hash": hashed_pw,
                        }
                        self.store.save()
                    LOG.info("Rotated AI Port management credential (sha512-crypt) for user %s", user)
            return {}

        if fn == "GetSystemStats":
            uptime = max(1, int(time.monotonic() - self._started_at))
            return {
                "cpu": {"averageLoad": 0.15},
                "memory": {"used": 256 * 1024 * 1024, "total": 4 * 1024 * 1024 * 1024},
                "uptime": uptime,
            }

        if fn == "ChangeIspSettings":
            return {
                "aeMode": "auto",
                "brightness": 50,
                "contrast": 50,
                "denoise": 50,
                "hue": 50,
                "irLedLevel": 255,
                "irLedMode": "auto",
                "saturation": 50,
                "sharpness": 50,
                "wdr": 1,
                "flip": 0,
                "mirror": 0,
                "mountPosition": "wall",
                **payload,
            }

        if fn in {
            "ChangeOsdSettings",
            "ChangeSoundLedSettings",
            "ChangeAnalyticsSettings",
            "ChangeEnhancedMotionSettings",
            "ChangeTalkbackSettings",
            "AudioAgentChangeTuning",
            "AnalyticsTest",
            "SmartMotionTest",
            "ManageRecording",
            "NetworkStatus",
            "EnableLogging",
            "StopLogging",
            "SetTimezone",
            "ResetIspSettings",
        }:
            return payload

        LOG.debug("AI Port acknowledging unhandled RPC %s", fn)
        return payload

    async def _factory_reset(self, generation: int | None = None) -> tuple[bool, bool]:
        """Forget the controller link and pairings so Protect can adopt the AI Port again.

        Protect sends ``factoryReset`` when the operator forgets the AI Port. A real
        device wipes its adoption state and reboots; Keystone clears the controller
        link, rotated credential and camera pipelines in place, then waits for a fresh
        ``/api/1.2/manage`` adoption. The MAC is kept so re-adoption reuses the same
        identity instead of leaving a stale controller record behind.
        """
        try:
            async with self._lock:
                if generation is not None and generation != self._adoption_generation:
                    return False, False
                self._resetting = True
                # Publish only after the synchronous save succeeds. A failed write keeps the
                # existing epoch/connection valid so the reader can continue on this socket.
                self.store.clear_adoption()
                self._state_epoch += 1
                self._sessions.clear()
                self.authenticated = False
                self._started_at = time.monotonic()
        except BaseException:
            self._resetting = False
            raise
        cleanup_ok = True
        try:
            cleanup_ok = bool(await self._clear_camera_pipelines())
        except Exception:
            LOG.exception("Post-reset camera cleanup failed; retained for shutdown")
            cleanup_ok = False
        except BaseException:
            self._resetting = False
            raise
        LOG.info("Factory reset requested by Protect: cleared AI Port adoption state and pairings")
        return True, cleanup_ok

    async def _retire_camera_task(self, cam: PairedCameraState) -> None:
        """Stop one camera and unregister it on success; failures stay for retry."""
        key = id(cam)
        await self._stop_camera_pipelines(cam)
        async with self._cameras_lock:
            if self._retiring_cameras.get(key) is cam:
                self._retiring_cameras.pop(key, None)
            if self._retiring_tasks.get(key) is asyncio.current_task():
                self._retiring_tasks.pop(key, None)

    def _ensure_retirement_task_locked(self, cam: PairedCameraState) -> asyncio.Task[None]:
        """Return the one teardown task for this camera; caller holds ``_cameras_lock``."""
        key = id(cam)
        self._retiring_cameras[key] = cam
        task = self._retiring_tasks.get(key)
        if task is None or task.done():
            task = asyncio.create_task(
                self._retire_camera_task(cam),
                name=f"keystone-aiport-retire-{key}",
            )
            self._retiring_tasks[key] = task
        return task

    async def _retire_camera(self, device_id: str, epoch: int | None = None) -> bool | None:
        """Atomically remove a camera and join all of its pending retirements."""
        async with self._cameras_lock:
            if epoch is not None and not self._is_current(epoch):
                return None
            cams: list[PairedCameraState] = []
            active = self._cameras.pop(device_id, None)
            if active is not None:
                cams.append(active)
            for cam in self._retiring_cameras.values():
                if cam.device_id == device_id:
                    cams.append(cam)
            if not cams:
                return True
            tasks = [self._ensure_retirement_task_locked(cam) for cam in cams]
        results = await asyncio.gather(
            *(asyncio.shield(task) for task in tasks), return_exceptions=True
        )
        ok = True
        for result in results:
            if isinstance(result, BaseException):
                ok = False
                if not isinstance(result, asyncio.CancelledError):
                    LOG.error("AI Port camera retirement failed: %s", result)
        return ok

    async def _clear_camera_pipelines(self, epoch: int | None = None) -> bool | None:
        """Stop every paired-camera pipeline; None means the epoch is stale."""
        async with self._cameras_lock:
            if epoch is not None and not self._is_current(epoch):
                return None
            for cam in self._cameras.values():
                self._retiring_cameras[id(cam)] = cam
            self._cameras.clear()
            pending = [
                self._ensure_retirement_task_locked(cam)
                for cam in self._retiring_cameras.values()
            ]
        # Join every teardown task. Shield keeps a canceled waiter from canceling the
        # shared task; gather ensures one failed camera does not skip the others.
        results = await asyncio.gather(
            *(asyncio.shield(task) for task in pending), return_exceptions=True
        )
        ok = True
        for result in results:
            if isinstance(result, BaseException):
                ok = False
                if not isinstance(result, asyncio.CancelledError):
                    LOG.error("AI Port camera retirement failed: %s", result)
        return ok

    async def _handle_ui_stream_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Pair a UniFi camera without on-camera AI (Protect's ``UiStreamControl``).

        Instead of a ``streamUrl``, Protect sends its own RTSP restream of the camera as
        ``ip``, ``port`` (7447) and ``uri`` (the stream token); otherwise it is the ONVIF path.
        With ``aiport.restream_tls`` the same token is pulled from Protect's RTSPS restream
        on 7441, so the camera video is encrypted between Protect and Keystone.
        """
        keys = ("ip", "port", "uri")
        source = {k: payload[k] for k in keys} if all(payload.get(k) for k in keys) else None
        if source and not payload.get("streamUrl"):
            host = str(source["ip"])
            if ":" in host:
                host = f"[{host}]"
            if self.config.aiport.restream_tls:
                scheme, port = "rtsps", PROTECT_RTSPS_PORT
            else:
                scheme, port = "rtsp", source["port"]
            payload = {**payload, "streamUrl": f"{scheme}://{host}:{port}/{source['uri']}"}
        reply = await self._handle_onvif_stream_control(payload)
        cam = self._cameras.get(str(payload.get("deviceID") or "").strip().upper())
        if cam is not None and source:
            cam.ui_source = source
        return reply

    async def _handle_onvif_stream_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        dev_id = str(payload.get("deviceID") or "").strip().upper()
        if not dev_id:
            return {"status": "error", "description": "missing deviceID"}

        stream_url = str(payload.get("streamUrl") or "")
        if not stream_url:
            return {"status": "error", "description": "missing streamUrl"}

        audio = bool(payload.get("audio", True))
        cam = self._cameras.get(dev_id)
        if cam is None:
            cam = PairedCameraState(device_id=dev_id, stream_url=stream_url)
            self._cameras[dev_id] = cam
        elif (
            cam.stream_url != stream_url
            or cam.audio != audio
            or getattr(cam.relay, "avc_incompatible", False)
        ):
            await self._stop_camera_pipelines(cam)
            cam.stream_url = stream_url
            cam.hwaccel_disabled = False
            cam.latest_frame = b""
            cam.latest_frame_at = 0.0
            cam.stopping_pipelines = False

        cam.width = int(payload.get("width") or cam.width or 1920)
        cam.height = int(payload.get("height") or cam.height or 1080)
        cam.fps = int(payload.get("fps") or cam.fps or 25)
        cam.audio = audio

        if cam.relay is None:
            cam.relay = self._create_camera_relay(cam)
        cam.relay.start()
        self._ensure_analyzer(cam)
        await self._sync_audio_vad(cam)
        used_points = len(self._cameras) * 3
        LOG.info(
            "AI Port paired camera %s (%dx%d@%dfps, audio=%s, usedPoints=%d)",
            dev_id,
            cam.width,
            cam.height,
            cam.fps,
            cam.audio,
            used_points,
        )

        # Schedule EventFeatureFlagsUpdated + EventAIPortStatus after OnvifStreamControl reply
        asyncio.create_task(self._emit_camera_ready(cam))
        return {"status": "started", "usedPoints": used_points}

    def _uses_camera_clock(self, cam: PairedCameraState) -> bool:
        target = str(self.config.aiport.camera_clock or "").strip().upper()
        return target in {"ALL", cam.device_id}

    def _create_camera_relay(self, cam: PairedCameraState) -> FlvStreamRelay:
        def local_consumers_wanted() -> bool:
            # Keep the upstream alive across a decoder restart, even without Protect channels.
            return any(task is not None and not task.done() for task in (cam.analyzer_task, cam.audio_vad_task))

        relay = FlvStreamRelay(
            ffmpeg_path=self.config.ffmpeg_path,
            device_id=cam.device_id,
            rtsp_url=cam.stream_url,
            include_audio=cam.audio,
            audio_header_timeout=self.config.aiport.flv_audio_header_timeout,
            client_ssl_context=self._client_ssl,
            expected_fingerprint=self.expected_fingerprint,
            clock_offset_ms=lambda: self._clock_offset_ms,
            camera_clock=self._uses_camera_clock(cam),
            local_consumers_wanted=local_consumers_wanted,
            transcode_vaapi_device=self._relay_transcode_device(),
        )
        for channel, (destination, stream_name) in cam.channels.items():
            relay.set_channel(channel, destination, stream_name)
        return relay

    def _relay_transcode_device(self) -> str:
        accel = self.config.acceleration
        if accel.enabled and accel.ffmpeg_hwaccel in {"auto", "vaapi"} and probe_vaapi_device(accel.ffmpeg_device):
            return accel.ffmpeg_device
        return ""

    @staticmethod
    def _local_flv_relay(cam: PairedCameraState) -> FlvStreamRelay | None:
        relay = cam.relay
        if isinstance(relay, FlvStreamRelay) and not relay.avc_incompatible:
            return relay
        return None

    async def _emit_camera_ready(self, cam: PairedCameraState) -> None:
        dev_id = cam.device_id
        await asyncio.sleep(0.25)
        if self._cameras.get(dev_id) is not cam:
            return
        await self._send_msg(
            "EventFeatureFlagsUpdated",
            {
                "deviceID": dev_id,
                **self._features_payload(has_audio=cam.audio),
            },
        )
        await asyncio.sleep(0.25)
        if self._cameras.get(dev_id) is not cam:
            return
        await self._send_msg(
            "EventAIPortStatus",
            {
                "deviceID": dev_id,
                "isStreaming": True,
                "isSmartDetectReady": True,
                "isAudioEventReady": bool(cam.audio and self.supported_audio_types),
            },
        )
        LOG.info("Emitted EventFeatureFlagsUpdated + EventAIPortStatus ready for %s", dev_id)
        # Re-emit feature flags once after pairing settles in case isPairedWithAiPort toggled after start
        await asyncio.sleep(2.5)
        if self._cameras.get(dev_id) is cam and self.connected:
            await self._send_msg(
                "EventFeatureFlagsUpdated",
                {
                    "deviceID": dev_id,
                    **self._features_payload(has_audio=cam.audio),
                },
            )

    async def _handle_change_video_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        dev_id = str(payload.get("deviceID") or "").strip().upper()
        video = payload.get("video") if isinstance(payload.get("video"), dict) else {}
        cam = self._cameras.get(dev_id) if dev_id else None

        if cam is not None:
            # Protect opens video1 (High/recording), video2 (Medium/live grid) and video3 (Low)
            # via separate ChangeVideoSettings RPCs. Maintain all active channel sinks concurrently
            # on one shared RTSP -> FLV fan-out relay so live view and recording never kill each
            # other.
            for ch_key in ("video1", "video2", "video3"):
                ch_cfg = video.get(ch_key)
                if not isinstance(ch_cfg, dict):
                    continue
                avs = ch_cfg.get("avSerializer") if isinstance(ch_cfg.get("avSerializer"), dict) else {}
                dests = avs.get("destinations") if isinstance(avs.get("destinations"), list) else []
                params = avs.get("parameters") if isinstance(avs.get("parameters"), dict) else {}
                if not dests:
                    continue
                dest = str(dests[0])
                ordinal = {"video1": 0, "video2": 1, "video3": 2}[ch_key]
                prev_stream = cam.channels[ch_key][1] if ch_key in cam.channels else f"{dev_id}_{ordinal}"
                stream_name = str(params.get("streamName") or prev_stream)

                if dest.startswith("file:///dev/null"):
                    cam.channels.pop(ch_key, None)
                    if cam.relay is not None:
                        cam.relay.remove_channel(ch_key)
                else:
                    cam.channels[ch_key] = (dest, stream_name)
                    if cam.relay is None or cam.relay.rtsp_url != cam.stream_url:
                        if cam.relay is not None:
                            await cam.relay.stop()
                        cam.relay = self._create_camera_relay(cam)
                        cam.relay.start()
                    else:
                        cam.relay.set_channel(ch_key, dest, stream_name)
                        cam.relay.start()

            if not cam.channels and cam.relay is not None and not cam.relay.has_local_consumers:
                await cam.relay.stop()
                cam.relay = None

            # Keep legacy primary fields aligned with video1 (or first active channel) for status()
            primary_key = "video1" if "video1" in cam.channels else next(iter(cam.channels), "")
            if primary_key:
                cam.relay_channel = primary_key
                cam.destination, cam.stream_name = cam.channels[primary_key]
            else:
                cam.destination = ""
                cam.stream_name = ""

            v1_dest, v1_stream = cam.channels.get("video1", ("", f"{dev_id}_0"))
            v2_dest, v2_stream = cam.channels.get("video2", ("", f"{dev_id}_1"))
            v3_dest, v3_stream = cam.channels.get("video3", ("", f"{dev_id}_2"))
            return {
                "audio": self._audio_settings_payload(enabled=cam.audio),
                "video": {
                    "video1": self._video_channel_payload(
                        name="video1",
                        width=cam.width,
                        height=cam.height,
                        fps=cam.fps,
                        max_bitrate=6000000,
                        stream_id=1,
                        stream_ordinal=0,
                        destination=v1_dest,
                        stream_name=v1_stream,
                    ),
                    "video2": self._video_channel_payload(
                        name="video2",
                        width=min(1280, cam.width),
                        height=min(720, cam.height),
                        fps=cam.fps,
                        max_bitrate=2500000,
                        stream_id=2,
                        stream_ordinal=1,
                        destination=v2_dest,
                        stream_name=v2_stream,
                    ),
                    "video3": self._video_channel_payload(
                        name="video3",
                        width=min(640, cam.width),
                        height=min(360, cam.height),
                        fps=cam.fps,
                        max_bitrate=1000000,
                        stream_id=3,
                        stream_ordinal=2,
                        destination=v3_dest,
                        stream_name=v3_stream,
                    ),
                },
                "deviceID": dev_id,
            }

        # Provisioning response when Protect queries default video settings on the AI Port itself
        return {
            "audio": self._audio_settings_payload(enabled=True),
            "video": {
                "video1": self._video_channel_payload(
                    name="video1",
                    width=1920,
                    height=1080,
                    fps=25,
                    max_bitrate=6000000,
                    stream_id=1,
                    stream_ordinal=0,
                ),
                "video2": self._video_channel_payload(
                    name="video2",
                    width=1280,
                    height=720,
                    fps=25,
                    max_bitrate=2500000,
                    stream_id=2,
                    stream_ordinal=1,
                ),
                "video3": self._video_channel_payload(
                    name="video3",
                    width=640,
                    height=360,
                    fps=25,
                    max_bitrate=1000000,
                    stream_id=3,
                    stream_ordinal=2,
                ),
            },
        }

    def _handle_smart_detect_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        dev_id = str(payload.get("deviceID") or "").strip().upper()
        cam = self._cameras.get(dev_id)
        if cam is not None:
            obj_types = payload.get("objectTypes")
            if obj_types is None:
                obj_types = payload.get("enableSmartDetect")
            if isinstance(obj_types, list):
                supported = (
                    SMART_DETECT_OBJECT_TYPES | {"face"}
                    if self.native_faces_enabled
                    else SMART_DETECT_OBJECT_TYPES
                )
                allowed = {str(t) for t in obj_types if str(t) in supported}
                cam.enabled_types = allowed
                if "package" not in allowed and cam.package_state is not None:
                    cam.package_state.reset()
                if cam.tracker is not None:
                    cam.tracker.allowed_types = self._tracker_types(cam)
            if "zones" in payload and isinstance(payload.get("zones"), dict):
                cam.zones = parse_protect_zones(payload["zones"])
                if cam.tracker is not None:
                    cam.tracker.zones = list(cam.zones)
            if "excludeZones" in payload and isinstance(payload.get("excludeZones"), dict):
                cam.exclude_zones = parse_protect_zones(payload["excludeZones"])
                if cam.tracker is not None:
                    cam.tracker.exclude_zones = list(cam.exclude_zones)
            # Protect sends {} (or []) when every line / loiter zone is removed -> clear them
            if "lines" in payload and isinstance(payload.get("lines"), (dict, list)):
                cam.lines = parse_protect_lines(payload["lines"])
                if cam.tracker is not None:
                    cam.tracker.set_lines(list(cam.lines))
            if "loiterZones" in payload and isinstance(payload.get("loiterZones"), (dict, list)):
                cam.loiter_zones = parse_protect_loiter_zones(payload["loiterZones"])
                if cam.tracker is not None:
                    cam.tracker.set_loiter_zones(list(cam.loiter_zones))
        return payload

    def _resolve_uri_camera(self, uri: str) -> tuple[PairedCameraState | None, bool]:
        """Resolve a camera referenced in ``uri``; returns ``(camera, uri_had_camera_hint)``.

        When the URI explicitly targets a camera (via ``/camera/<id>``, camera/device query
        params, or a 12-hex MAC token) that is no longer paired, ``uri_had_camera_hint`` is
        True and ``camera`` is None so callers return 404 instead of serving another camera.
        """
        parsed = urlsplit(uri)
        qs = parse_qs(parsed.query)
        for key, vals in qs.items():
            if key.lower() in {"cameraid", "deviceid", "mac"} and vals:
                hint = vals[0].strip().upper()
                if hint:
                    return self._cameras.get(hint), True
        seg = _URI_CAMERA_SEGMENT_RE.search(parsed.path)
        if seg:
            hint = seg.group(1).strip().upper()
            if hint:
                return self._cameras.get(hint), True
        target = f"{parsed.path}?{parsed.query}".upper()
        for cid, cam in self._cameras.items():
            key = cid.upper()
            if key and re.search(rf"(?<![A-Z0-9]){re.escape(key)}(?![A-Z0-9])", target):
                return cam, True
        if _URI_MAC_TOKEN_RE.search(parsed.path.upper()):
            return None, True
        return None, False

    async def _handle_get_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        what = str(payload.get("what") or "")
        uri = str(payload.get("uri") or "")
        filename = str(payload.get("filename") or "")
        dev_id = str(payload.get("deviceID") or "").strip().upper()

        if not uri:
            return {"status": "error", "statusCode": 400}

        quality = str(payload.get("quality") or "")
        jpeg_bytes: bytes | None = None
        if filename:
            jpeg_bytes = self.snapshots.get(filename)
        else:
            if dev_id:
                cam = self._cameras.get(dev_id)
            else:
                cam, uri_scoped = self._resolve_uri_camera(uri)
                if cam is None and not uri_scoped:
                    if what == "snapshot":
                        cam = next((c for c in self._cameras.values() if c.latest_frame), None)
                    elif what == "smartDetectZoneSnapshot" and len(self._cameras) == 1:
                        cam = next(iter(self._cameras.values()))
            if cam is not None:
                if what == "snapshot" and quality == "max":
                    jpeg_bytes = await self._max_snapshot(cam)
                else:
                    jpeg_bytes = cam.latest_frame

        if not jpeg_bytes:
            LOG.warning(
                "GetRequest miss (what=%s quality=%s filename=%s deviceID=%s)",
                what, quality, filename, dev_id,
            )
            return {"status": "error", "statusCode": 404}

        await self._upload_snapshot(uri, jpeg_bytes, filename or "snapshot.jpg")
        return {"status": "ok", "statusCode": 200}

    async def _max_snapshot(self, cam: PairedCameraState) -> bytes | None:
        """Source-resolution JPEG for a ``quality=max`` snapshot, from the running analyzer if possible.

        A second RTSP session fails on cameras that cap concurrent sessions or reach a keyframe
        slower than the capture timeout, so it is only opened when the analyzer's snapshot output
        is narrower than the camera.
        """
        full, _ = self._live_analyzer_frames(cam)
        if full and cam.width <= self.config.aiport.snapshot_max_width:
            return full
        if jpeg := await self._source_snapshot(cam):
            return jpeg
        # A smaller live frame beats a 404; a stalled analyzer's last frame would show an old scene.
        full, detector = self._live_analyzer_frames(cam)
        return full or detector or None

    @staticmethod
    def _live_analyzer_frames(cam: PairedCameraState) -> tuple[bytes, bytes]:
        """The analyzer's newest (snapshot-size, detector-size) JPEGs; empty once it has stalled."""
        if time.monotonic() - cam.latest_frame_at > LIVE_FRAME_MAX_AGE_S:
            return b"", b""
        return (cam.snapshot_frames.latest if cam.snapshot_frames else b""), cam.latest_frame

    async def _source_snapshot(self, cam: PairedCameraState) -> bytes | None:
        """Decode one unscaled JPEG, preferring a keyframe from the shared reader."""
        if cam.stopping_pipelines:
            return None
        task = asyncio.create_task(self._capture_source_snapshot(cam))
        cam.snapshot_tasks.add(task)
        try:
            return await task
        except asyncio.CancelledError:
            # Camera teardown can cancel a capture without cancelling the RPC handler.
            waiter = asyncio.current_task()
            if waiter is not None and waiter.cancelling():
                raise
            return None
        finally:
            cam.snapshot_tasks.discard(task)

    async def _capture_source_snapshot(self, cam: PairedCameraState) -> bytes | None:
        proc = None
        try:
            relay = self._local_flv_relay(cam)
            keyframe = (
                await relay.snapshot_keyframe_flv(max_age=LIVE_FRAME_MAX_AGE_S)
                if relay is not None
                else None
            )
            input_args = (
                ["-f", "flv", "-i", "pipe:0"] if keyframe is not None
                else ["-rtsp_transport", "tcp", "-i", cam.stream_url]
            )
            proc = await asyncio.create_subprocess_exec(
                self.config.ffmpeg_path, "-nostdin", "-loglevel", "error",
                *input_args, "-map", "0:v:0", "-frames:v", "1", "-q:v", "2",
                "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
                stdin=asyncio.subprocess.PIPE if keyframe is not None else None,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            async with asyncio.timeout(SOURCE_SNAPSHOT_TIMEOUT_S):
                data, err = await proc.communicate(keyframe)
            if proc.returncode == 0 and data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                return data
            tail = " | ".join(err.decode(errors="replace").strip().splitlines()[-3:])
            failure = f"ffmpeg exit {proc.returncode}: {tail or 'no JPEG'}"
        except TimeoutError:
            failure = f"no frame within {SOURCE_SNAPSHOT_TIMEOUT_S:g}s"
        except OSError as exc:
            failure = str(exc)
        finally:
            await terminate_process(proc)
        LOG.warning(
            "AI Port on-demand snapshot for %s failed (%s)",
            cam.device_id, redact_stream_urls(failure, stream_url=cam.stream_url),
        )
        return None

    async def _upload_snapshot(self, uri: str, jpeg_bytes: bytes, filename: str) -> None:
        assert self._upload_session is not None
        parsed = urlsplit(uri)
        if parsed.hostname and parsed.hostname.lower() != self.config.controller.host.lower():
            raise ValueError(f"Refusing non-controller upload host: {parsed.hostname}")
        form = aiohttp.FormData()
        form.add_field("payload", jpeg_bytes, filename=filename, content_type="image/jpeg")
        async with self._upload_session.post(uri, data=form, allow_redirects=False) as resp:
            if not 200 <= resp.status < 300:
                text = (await resp.text())[:200]
                raise RuntimeError(f"Snapshot upload HTTP {resp.status}: {text}")
        LOG.debug("Uploaded snapshot %s (%d bytes) -> %s", filename, len(jpeg_bytes), parsed.path)

    def _ensure_analyzer(self, cam: PairedCameraState) -> None:
        if cam.tracker is None:
            cam.tracker = SmartDetectTracker(
                device_id=cam.device_id,
                snapshots=self.snapshots,
                allowed_types=self._tracker_types(cam),
                zones=list(cam.zones) if cam.zones is not None else None,
                exclude_zones=list(cam.exclude_zones),
                lines=list(cam.lines),
                loiter_zones=list(cam.loiter_zones),
                leave_grace_ms=int(self.config.aiport.leave_grace_seconds * 1000),
                stationary_timeout_ms=int(self.config.aiport.stationary_timeout_seconds * 1000),
                reentry_ms=int(self.config.aiport.reentry_seconds * 1000),
                frame_aspect=cam.width / cam.height,
            )
        if cam.analyzer_task is None or cam.analyzer_task.done():
            cam.analyzer_task = asyncio.create_task(
                self._analyze_camera_loop(cam),
                name=f"keystone-detect-{cam.device_id}",
            )

    async def _handle_change_audio_events_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        dev_id = str(payload.get("deviceID") or "").strip().upper()
        cam = self._cameras.get(dev_id) if dev_id else None
        if cam is None:
            LOG.debug("ChangeAudioEventsSettings for unknown camera %r", dev_id)
            return payload
        new_enabled = parse_audio_events_settings(payload)
        prev_enabled = set(cam.enabled_audio_types)
        if new_enabled != prev_enabled:
            LOG.info(
                "Protect audio detection settings updated for %s: %s",
                dev_id,
                ", ".join(sorted(new_enabled)) if new_enabled else "none",
            )
        cam.enabled_audio_types = new_enabled
        cam.audio_speak_enabled = SPEAK_TYPE in new_enabled
        removed = prev_enabled - new_enabled
        if removed and cam.audio_tracker is not None:
            leave = cam.audio_tracker.flush_leave(*self._audio_clocks(cam), alarm_types=removed)
            if leave is not None:
                await self._emit_audio_event(cam, leave)
        await self._sync_audio_vad(cam)
        return payload

    def _camera_active(self, cam: PairedCameraState) -> bool:
        """True while this exact pairing is still the active camera for its device ID."""
        return self._cameras.get(cam.device_id) is cam

    def _effective_audio_types(self, cam: PairedCameraState) -> set[str]:
        """Protect-enabled audio types that are also enabled in Keystone config."""
        if not cam.audio or not self._camera_active(cam):
            return set()
        allowed = set(self.supported_audio_types)
        return cam.enabled_audio_types & allowed

    def _audio_vad_wanted(self, cam: PairedCameraState) -> bool:
        return bool(self._effective_audio_types(cam))

    def _new_audio_tracker(self, cam: PairedCameraState) -> AudioEventTracker:
        ap = self.config.aiport
        tracker = AudioEventTracker(
            cam.device_id,
            speak_threshold=ap.audio_vad_threshold,
            speak_min_speech_ms=ap.audio_vad_min_speech_ms,
            speak_hangover_ms=ap.audio_vad_hangover_ms,
            speak_max_event_seconds=ap.audio_vad_max_event_seconds,
            speak_min_dbfs=ap.audio_vad_min_dbfs,
            alarm_threshold=ap.audio_alarms_threshold,
            alarm_hop_ms=ap.audio_alarms_hop_ms,
            alarm_hangover_ms=ap.audio_alarms_hangover_ms,
            alarm_cooldown_ms=ap.audio_alarms_cooldown_ms,
            alarm_max_event_seconds=ap.audio_alarms_max_event_seconds,
            alarm_min_dbfs=ap.audio_alarms_min_dbfs,
        )
        # A replacement pairing must not reuse event IDs that an older pairing for the
        # same device may still emit a final "leave" for.
        base = self._audio_event_seq.get(cam.device_id, 0)
        for retiring in self._retiring_cameras.values():
            if retiring.device_id == cam.device_id and retiring.audio_tracker is not None:
                base = max(base, retiring.audio_tracker.event_id)
        tracker.event_id = base
        return tracker

    async def _sync_audio_vad(self, cam: PairedCameraState) -> None:
        """Start or stop the camera's audio detection loop to match config, SDP audio and Protect."""
        if self._audio_vad_wanted(cam):
            if cam.audio_vad_task is None or cam.audio_vad_task.done():
                if cam.audio_tracker is None:
                    cam.audio_tracker = self._new_audio_tracker(cam)
                cam.audio_vad_task = asyncio.create_task(
                    self._audio_vad_camera_loop(cam), name=f"keystone-audio-{cam.device_id}"
                )
        else:
            await self._stop_audio_vad(cam)

    async def _stop_audio_vad(self, cam: PairedCameraState) -> None:
        task = cam.audio_vad_task
        cam.audio_vad_task = None
        if task is not None and not task.done():
            task.cancel()
            await join_cancelled_task(task)
        await self._flush_audio_leave(cam)

    def _camera_clocks(self, cam: PairedCameraState, now_mono: float) -> tuple[int, int]:
        if cam.relay is not None and not getattr(cam.relay, "avc_incompatible", False):
            return cam.relay.current_clocks()
        wall_ms = int(time.time() * 1000) + self._clock_offset_ms
        stream_ms = int((now_mono - self._started_at) * 1000)
        return wall_ms, stream_ms

    def _audio_clocks(self, cam: PairedCameraState) -> tuple[int, int, int]:
        now_mono = time.monotonic()
        wall_ms, stream_ms = self._camera_clocks(cam, now_mono)
        return wall_ms, stream_ms, int(now_mono * 1000)

    async def _emit_audio_event(
        self,
        cam: PairedCameraState,
        payload: dict[str, Any],
        *,
        detail: str = "",
        alarm_scores: dict[str, float] | None = None,
    ) -> None:
        if not await self._send_msg("EventSmartAudio", payload):
            return
        event_id = payload.get("eventId")
        if isinstance(event_id, int):
            self._audio_event_seq[cam.device_id] = max(
                self._audio_event_seq.get(cam.device_id, 0), event_id
            )
        activities = []
        cam.audio_events_emitted += 1
        self.total_audio_events += 1
        transitions: list[str] = []
        entered: list[str] = []
        for audio_type in ALL_PROTECT_AUDIO_TYPES:
            state = payload.get(audio_type)
            if state == "enter":
                entered.append(audio_type)
                cam.audio_events_by_type[audio_type] = cam.audio_events_by_type.get(audio_type, 0) + 1
                self.total_audio_events_by_type[audio_type] = (
                    self.total_audio_events_by_type.get(audio_type, 0) + 1
                )
            if state in {"enter", "leave"}:
                transitions.append(f"{audio_type}={state}")
        if transitions:
            score_parts = [
                f"{audio_type}={alarm_scores[audio_type]:.2f}"
                for audio_type in entered
                if alarm_scores and audio_type in alarm_scores
            ]
            diag_parts = [p for p in (" ".join(score_parts), detail if entered else "") if p]
            diag_suffix = f" ({' '.join(diag_parts)})" if diag_parts else ""
            LOG.info(
                "AI Port EventSmartAudio %s cam=%s eventId=%s level=%.1fdB%s",
                " ".join(transitions),
                cam.device_id,
                payload.get("eventId"),
                payload.get("leveldB", 0.0),
                diag_suffix,
            )
            if entered:
                cam_name = self._camera_name(cam.device_id) or cam.device_id
                level_db = payload.get("leveldB")
                level_suffix = (
                    f" ({level_db:.1f} dB)" if isinstance(level_db, (int, float)) else ""
                )
                for audio_type in entered:
                    desc = (
                        f"Speech detected via Silero VAD{level_suffix}"
                        if audio_type == "alrmSpeak"
                        else f"Smart audio {audio_type} detected via YAMNet{level_suffix}"
                    )
                    item = append_activity(
                        self.recent_activity,
                        {
                            "kind": "audio",
                            "source": "aiport",
                            "cameraId": cam.device_id,
                            "cameraName": cam_name,
                            "eventId": str(payload.get("eventId") or ""),
                            "audioType": audio_type,
                            "leveldB": round(float(level_db), 1)
                            if isinstance(level_db, (int, float))
                            else None,
                            "description": desc,
                        },
                    )
                    activities.append(dict(item))
        if self.history is not None:
            await self.history.record_async(*activities, emitted_by=cam.device_id)

    async def _flush_audio_leave(self, cam: PairedCameraState) -> None:
        tracker = cam.audio_tracker
        if tracker is None:
            return
        payload = tracker.flush_leave(*self._audio_clocks(cam))
        if payload is not None:
            await self._emit_audio_event(cam, payload)

    async def _audio_vad_camera_loop(self, cam: PairedCameraState) -> None:
        """Decode one 16 kHz mono PCM stream per camera; feed Silero VAD + YAMNet lazily."""
        backoff = 2.0
        silent_strikes = 0
        vad_prepared = False
        yamnet_prepared = False
        vad_retry_mono = 0.0
        yamnet_retry_mono = 0.0
        if cam.audio_tracker is None:
            cam.audio_tracker = self._new_audio_tracker(cam)
        tracker = cam.audio_tracker

        async def _ensure_yamnet(purpose: str) -> bool:
            nonlocal yamnet_prepared, yamnet_retry_mono
            if yamnet_prepared:
                return True
            if time.monotonic() < yamnet_retry_mono:
                return False
            try:
                await self.audio_classifier.prepare()
                yamnet_prepared = True
                return True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                yamnet_retry_mono = time.monotonic() + 60.0
                LOG.warning("YAMNet classifier unavailable (%s); %s retries in 60s", exc, purpose)
                return False

        async def _ensure_models(effective: set[str]) -> tuple[bool, bool]:
            nonlocal vad_prepared, vad_retry_mono
            want_speak = SPEAK_TYPE in effective
            want_yamnet = bool(effective - {SPEAK_TYPE})

            if want_speak and not vad_prepared and time.monotonic() >= vad_retry_mono:
                try:
                    await self.audio_vad.prepare()
                    vad_prepared = True
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    vad_retry_mono = time.monotonic() + 60.0
                    LOG.warning("Silero VAD unavailable (%s); speech detection retries in 60s", exc)

            yamnet_ready = await _ensure_yamnet("audio alarms") if want_yamnet else False
            return (want_speak and vad_prepared), yamnet_ready

        async def _verify_speech_candidate(
            window: Any, *, frame_wall: int, frame_stream: int, frame_mono: int
        ) -> bool:
            """Verify a deferred Silero speech candidate via YAMNet; returns False if camera retired."""
            nonlocal yamnet_prepared, yamnet_retry_mono
            threshold = self.config.aiport.audio_vad_yamnet_threshold
            verify_ok = True
            verify_score: float | None = None
            verify_diag = ""
            if await _ensure_yamnet("speech verification"):
                if not self._camera_active(cam):
                    return False
                try:
                    verify_ok, verify_score, verify_diag = (
                        await self.audio_classifier.verify_speech(window, threshold=threshold)
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    yamnet_prepared = False
                    yamnet_retry_mono = time.monotonic() + 60.0
                    LOG.warning(
                        "YAMNet speech verification failed (%s); failing open and retrying in 60s",
                        exc,
                    )
            if not self._camera_active(cam):
                return False
            if SPEAK_TYPE not in self._effective_audio_types(cam):
                tracker.reject_speech_enter()
                return True
            if verify_ok:
                payload = tracker.confirm_speech_enter(
                    wall_ms=frame_wall, stream_ms=frame_stream, mono_ms=frame_mono
                )
                if payload is not None:
                    scores_arg = {SPEAK_TYPE: verify_score} if verify_score is not None else None
                    await self._emit_audio_event(
                        cam, payload, detail=verify_diag, alarm_scores=scores_arg
                    )
            else:
                tracker.reject_speech_enter()
                LOG.debug(
                    "AI Port rejected alrmSpeak candidate cam=%s (yamnet=%.2f < %.2f %s)",
                    cam.device_id,
                    verify_score or 0.0,
                    threshold,
                    verify_diag,
                )
            return True

        while self._audio_vad_wanted(cam):
            run_speak, run_yamnet = await _ensure_models(self._effective_audio_types(cam))
            if not self._camera_active(cam):
                return
            if not run_speak and not run_yamnet:
                await asyncio.sleep(60.0)
                continue

            proc: asyncio.subprocess.Process | None = None
            relay = self._local_flv_relay(cam)
            if relay is not None and not relay.audio_active:
                relay = None
            local = relay.subscribe_local(video=False, audio=True) if relay is not None else None
            feeder = None
            got_audio = False
            try:
                input_args = (
                    _LOCAL_FLV_INPUT if local is not None
                    else ["-rtsp_transport", "tcp", "-i", cam.stream_url]
                )
                args = [
                    self.config.ffmpeg_path,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    *input_args,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    "-f",
                    "s16le",
                    "pipe:1",
                ]
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdin=asyncio.subprocess.PIPE if local is not None else None,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                if local is not None:
                    assert proc.stdin is not None
                    feeder = asyncio.create_task(local.feed(proc.stdin))
                assert proc.stdout is not None
                vad_stream = SileroVadStreamState()
                speech_ring = TrailingAudioBuffer()
                hop_samples = int(round(SAMPLE_RATE * self.config.aiport.audio_alarms_hop_ms / 1000.0))
                yamnet_stream = YamnetStreamState(hop_samples=hop_samples)

                while self._audio_vad_wanted(cam):
                    timeout = AUDIO_VAD_READ_TIMEOUT if got_audio else AUDIO_VAD_FIRST_READ_TIMEOUT
                    try:
                        chunk = await asyncio.wait_for(
                            proc.stdout.readexactly(AUDIO_VAD_BATCH_BYTES), timeout=timeout
                        )
                        eof = False
                    except asyncio.IncompleteReadError as exc:
                        chunk, eof = exc.partial, True
                    except TimeoutError:
                        if not got_audio:
                            break  # silent mic: handled below with a long backoff
                        raise
                    if chunk:
                        if not got_audio:
                            got_audio = True
                            silent_strikes = 0
                            backoff = 2.0
                            LOG.info("AI Port smart audio receiving audio for %s", cam.device_id)

                        effective = self._effective_audio_types(cam)
                        run_speak, run_yamnet = await _ensure_models(effective)
                        if not run_speak and not run_yamnet:
                            break

                        samples = pcm_s16le_to_float32(chunk)
                        wall_ms, stream_ms, mono_ms = self._audio_clocks(cam)

                        if run_speak:
                            ap_cfg = self.config.aiport
                            verify_enabled = bool(
                                ap_cfg.audio_vad_yamnet_verify and ap_cfg.audio_alarms_enabled
                            )
                            if verify_enabled:
                                speech_ring.append(samples)
                            else:
                                speech_ring.reset()
                            probs, rms = await self.audio_vad.process(vad_stream, samples)
                            if not self._camera_active(cam):
                                return
                            n = len(probs)
                            pending_samples = len(vad_stream.pending)
                            batch_now = time.monotonic()
                            for i in range(n):
                                if not self._camera_active(cam):
                                    return
                                if SPEAK_TYPE not in self._effective_audio_types(cam):
                                    vad_stream.reset()
                                    speech_ring.reset()
                                    break
                                back = (n - 1 - i) * FRAME_MS
                                frame_wall = wall_ms - back
                                frame_stream = stream_ms - back
                                frame_mono = mono_ms - back
                                defer_enter = verify_enabled and (
                                    yamnet_prepared or batch_now >= yamnet_retry_mono
                                )
                                for payload in tracker.update_speech(
                                    float(probs[i]),
                                    float(rms[i]),
                                    wall_ms=frame_wall,
                                    stream_ms=frame_stream,
                                    mono_ms=frame_mono,
                                    defer_enter=defer_enter,
                                ):
                                    await self._emit_audio_event(cam, payload)
                                if tracker.speech_candidate_ready:
                                    trailing_samples = (
                                        (n - 1 - i) * WINDOW_SAMPLES + pending_samples
                                    )
                                    window = speech_ring.window_ending_before(trailing_samples)
                                    if not await _verify_speech_candidate(
                                        window,
                                        frame_wall=frame_wall,
                                        frame_stream=frame_stream,
                                        frame_mono=frame_mono,
                                    ):
                                        return
                            if verify_enabled:
                                speech_ring.trim()
                        else:
                            vad_stream.reset()
                            speech_ring.reset()

                        yamnet_types = effective - {SPEAK_TYPE}
                        if run_yamnet and yamnet_types:
                            results = await self.audio_classifier.process(yamnet_stream, samples)
                            if not self._camera_active(cam):
                                return
                            diags = yamnet_stream.last_diagnostics
                            for idx, (alarm_scores, win_rms, trailing_ms) in enumerate(results):
                                if not self._camera_active(cam):
                                    return
                                filtered = {
                                    k: alarm_scores[k] for k in yamnet_types if k in alarm_scores
                                }
                                diag = diags[idx] if idx < len(diags) else ""
                                for payload in tracker.update_alarms(
                                    filtered,
                                    win_rms,
                                    wall_ms=wall_ms - trailing_ms,
                                    stream_ms=stream_ms - trailing_ms,
                                    mono_ms=mono_ms - trailing_ms,
                                    hop_ms=self.config.aiport.audio_alarms_hop_ms,
                                ):
                                    await self._emit_audio_event(
                                        cam, payload, detail=diag, alarm_scores=filtered
                                    )
                        else:
                            yamnet_stream.reset()
                    if eof:
                        break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning(
                    "AI Port smart audio for %s interrupted (%s); retrying in %.0fs",
                    cam.device_id,
                    redact_credentials(str(exc)),
                    backoff,
                )
            finally:
                if local is not None:
                    local.close()
                await terminate_process(proc)
                if feeder is not None:
                    await feeder
                with contextlib.suppress(Exception):
                    await self._flush_audio_leave(cam)

            if not self._audio_vad_wanted(cam):
                break
            if local is not None and relay is not None and relay.avc_incompatible:
                continue
            if got_audio:
                delay = backoff
                backoff = min(15.0, backoff * 2)
            else:
                delay = AUDIO_VAD_SILENT_BACKOFFS[min(silent_strikes, len(AUDIO_VAD_SILENT_BACKOFFS) - 1)]
                level = logging.INFO if silent_strikes == 0 else logging.DEBUG
                LOG.log(
                    level,
                    "AI Port smart audio: no audio from %s (muted mic?); retrying in %.0fs",
                    cam.device_id,
                    delay,
                )
                silent_strikes += 1
            await asyncio.sleep(delay)

    async def _stop_camera_pipelines(self, cam: PairedCameraState) -> None:
        cam.stopping_pipelines = True
        await self._stop_audio_vad(cam)
        task = cam.analyzer_task
        cam.analyzer_task = None
        if task is not None:
            task.cancel()
            await join_cancelled_task(task)
        snapshots = tuple(cam.snapshot_tasks)
        for snapshot in snapshots:
            snapshot.cancel()
        await asyncio.gather(*snapshots, return_exceptions=True)
        if cam.relay is not None:
            await cam.relay.stop()
            cam.relay = None

    async def _maybe_scan_faces(
        self, cam: PairedCameraState, dets: list[Any], frame: bytes, now_mono: float
    ) -> list[DetectedFace] | None:
        """Throttled native face extraction while a person is visible (shared FaceRecognizer)."""
        recognizer = self.face_recognizer
        if (
            recognizer is None
            or not self.native_faces_enabled
            or not recognizer.ready
            or "face" not in cam.enabled_types
            or cam.tracker is None
        ):
            return None
        regions = person_face_regions(dets)
        if not regions:
            return None
        if now_mono - cam.last_face_scan < FACE_SCAN_INTERVAL_S:
            return None
        if not cam.tracker.needs_face_scan():
            return None  # every visible person already has a sharp frontal face this event
        cam.last_face_scan = now_mono
        try:
            faces = await asyncio.to_thread(recognizer.detect_faces_in_frame, frame, regions)
        except Exception as exc:
            LOG.debug("AI Port face scan failed for %s: %s", cam.device_id, exc)
            return None
        if faces:
            cam.faces_detected += len(faces)
            self.total_faces += len(faces)
            cam_name = self._camera_name(cam.device_id) or cam.device_id
            matched_ids = [
                {"name": f.match.name, "source": "face", "similarity": round(f.match.similarity, 4)}
                for f in faces
                if f.match is not None
            ]
            thumb_bytes: bytes | None = None
            try:
                thumb_bytes = faces[0].crop_jpeg(max_side=128)
            except Exception:
                thumb_bytes = None
            names = ", ".join(m["name"] for m in matched_ids)
            desc = (
                f"AI Port face matched: {names}"
                if names
                else f"AI Port detected {len(faces)} quality face(s) for Protect"
            )
            await self._record_activity(
                {
                    "kind": "face",
                    "source": "aiport",
                    "cameraId": cam.device_id,
                    "cameraName": cam_name,
                    "identities": matched_ids,
                    "faces": {
                        "framesScanned": 1,
                        "detections": len(faces),
                        "qualityFaces": len(faces),
                        "matches": [f.match.to_dict() for f in faces if f.match is not None],
                    },
                    "description": desc,
                },
                thumb_jpeg=thumb_bytes,
            )
        return faces

    def _lpr_ready_for(self, cam: PairedCameraState) -> bool:
        return bool(
            self.lpr_advertised
            and self.lpr is not None
            and self.lpr.ready
            and "licensePlate" in cam.enabled_types
            and cam.tracker is not None
        )

    async def _run_lpr(self, cam: PairedCameraState, frame: bytes, wall_ms: int) -> None:
        """Read plates on this frame's moving vehicle tracks that have no locked plate yet."""
        assert self.lpr is not None and cam.tracker is not None
        candidates = cam.tracker.lpr_candidates(wall_ms, lock_conf=LPR_LOCK_CONFIDENCE)
        if not candidates:
            return
        for tid, _box in candidates:
            cam.tracker.note_lpr_attempt(tid)
        active_tids = {tid for tid, _box in candidates}
        for stale_tid in [tid for tid in cam.plate_votes if tid not in active_tids]:
            cam.plate_votes.pop(stale_tid, None)
        plates = await self._scan_plates(cam, frame, wall_ms, candidates)
        for plate in plates:
            tid = plate.vehicle_tracker_id
            if tid is None:
                continue
            voter = cam.plate_votes.setdefault(tid, PlateVoteTracker())
            voter.add(plate)
            chosen = voter.consensus() or plate
            if cam.tracker.set_plate(tid, chosen.text, chosen.confidence, chosen.candidates):
                await self._record_plate(cam, chosen)

    async def _scan_plates(
        self, cam: PairedCameraState, frame: bytes, wall_ms: int,
        candidates: list[tuple[int, tuple[float, float, float, float]]],
    ) -> list[PlateDetection]:
        assert self.lpr is not None
        cam.lpr_last_mono = time.monotonic()
        try:
            return await self.lpr.detect_plates_in_frame(
                frame, [box for _, box in candidates] or None, timestamp_ms=wall_ms,
                vehicle_tracker_ids=[tid for tid, _ in candidates] or None,
            )
        except Exception as exc:
            self.lpr.last_error = f"{type(exc).__name__}: {exc}"
            LOG.debug("AI Port LPR failed for %s: %s", cam.device_id, exc)
            return []

    async def _record_activity(self, entry: dict[str, Any], *, thumb_jpeg: bytes | None = None) -> None:
        item = append_activity(self.recent_activity, entry, thumb_jpeg=thumb_jpeg)
        if self.history is not None:
            await self.history.record_async(dict(item))

    async def _record_plate(self, cam: PairedCameraState, plate: PlateDetection) -> None:
        cam.plates_recognized += 1
        self.total_plates += 1
        cam_name = self._camera_name(cam.device_id) or cam.device_id
        vehicle_label = self.config.vehicles.get(plate.text) or plate.text
        await self._record_activity(
            {
                "kind": "lpr",
                "source": "aiport",
                "cameraId": cam.device_id,
                "cameraName": cam_name,
                "identities": [
                    {
                        "name": vehicle_label,
                        "source": "lpr",
                        "kind": "vehicle",
                        "plate": plate.text,
                        "similarity": round(plate.confidence, 4),
                    }
                ],
                "plates": {"plates": [plate.to_dict()]},
                "description": f"AI Port read plate {plate.text} ({round(plate.confidence * 100)}%)",
            },
            thumb_jpeg=plate.crop_jpeg or None,
        )
        LOG.info(
            "AI Port LPR cam=%s vehicle=%s plate=%s conf=%.2f",
            cam.device_id,
            plate.vehicle_tracker_id,
            plate.text,
            plate.confidence,
        )

    async def _analyzer_hwaccel(self, cam: PairedCameraState) -> tuple[str | None, str | None]:
        accel = self.config.acceleration
        if not accel.enabled or cam.hwaccel_disabled:
            return None, None
        return await asyncio.to_thread(
            probe_video_decode, self.config.ffmpeg_path, accel.ffmpeg_hwaccel, accel.ffmpeg_device
        )

    def _package_enabled_for(self, cam: PairedCameraState) -> bool:
        return bool(
            self.package_advertised
            and "package" in cam.enabled_types
            and cam.tracker is not None
        )

    def _get_package_state(self, cam: PairedCameraState) -> PackageCameraState:
        if cam.package_state is None:
            cam.package_state = PackageCameraState(
                scan_interval_seconds=self.config.aiport.package_scan_interval_seconds,
            )
        return cam.package_state

    def _package_followup_due(self, cam: PairedCameraState, now_mono: float) -> bool:
        if not self._package_enabled_for(cam) or cam.package_state is None:
            return False
        return cam.package_state.followup_due(now_mono)

    def _update_package_person_state(
        self, cam: PairedCameraState, dets: list[Any], now_mono: float
    ) -> None:
        if not self._package_enabled_for(cam):
            return
        person_active = any(d.object_type == "person" for d in dets) or (
            cam.tracker is not None and cam.tracker.has_active_person()
        )
        self._get_package_state(cam).note_person_state(person_active, now_mono)

    async def _maybe_scan_packages(
        self,
        cam: PairedCameraState,
        dets: list[Any],
        frame: bytes,
        now_mono: float,
        *,
        has_motion: bool = True,
    ) -> list[Any]:
        """Throttled lazy D-FINE + optional CLIP package scan with arrival-only suppression."""
        if not self._package_enabled_for(cam):
            return []
        if now_mono < self._package_retry_after:
            return []
        assert cam.tracker is not None
        pkg_state = self._get_package_state(cam)
        has_person_or_vehicle = any(d.object_type in {"person", "vehicle"} for d in dets)
        if not pkg_state.should_scan(
            now_mono,
            has_motion=has_motion,
            has_person_or_vehicle=has_person_or_vehicle,
        ):
            return []

        pkg_state.mark_scanned(now_mono)
        try:
            verified = await self.package_detector.detect(
                frame, filter_fn=cam.tracker.matches_zone
            )
        except Exception as exc:
            if not self.package_detector.ready:
                self._package_retry_after = now_mono + 60.0
                LOG.warning(
                    "AI Port package detector unavailable (%s); retrying in 60s", exc
                )
            else:
                LOG.debug("AI Port package scan failed for %s: %s", cam.device_id, exc)
            return []

        arrivals = pkg_state.filter_arrivals(verified, now_mono)
        if arrivals:
            cam.packages_detected += len(arrivals)
            self.total_packages += len(arrivals)
            best_conf = max(d.confidence for d in arrivals)
            cam_name = self._camera_name(cam.device_id) or cam.device_id
            await self._record_activity(
                {
                    "kind": "package",
                    "source": "aiport",
                    "cameraId": cam.device_id,
                    "cameraName": cam_name,
                    "count": len(arrivals),
                    "confidence": round(best_conf, 3),
                    "description": (
                        f"D-FINE detected {len(arrivals)} package(s) ({round(best_conf * 100)}%)"
                    ),
                },
            )
            LOG.info(
                "AI Port package arrival cam=%s count=%d bestConf=%.2f",
                cam.device_id,
                len(arrivals),
                best_conf,
            )
        return arrivals

    async def _emit_smart_event(self, cam: PairedCameraState, payload: dict[str, Any]) -> None:
        if not await self._send_msg("EventSmartDetect", payload):
            return
        cam.events_emitted += 1
        self.total_smart_events += 1
        activities = []
        edge = payload.get("edgeType")
        if edge in {"enter", "leave"}:
            types = sorted({d["objectType"] for d in payload.get("descriptors") or []})
            LOG.info(
                "AI Port EventSmartDetect %s cam=%s objects=%s snaps=%d",
                edge, cam.device_id, types, len(payload.get("smartDetectSnapshots") or []),
            )
            # The package detector already records its own arrival activity with confidence.
            detected = [t for t in types if t != "package"]
            if edge == "enter" and detected:
                item = append_activity(self.recent_activity, {
                    "kind": "detection",
                    "source": "aiport",
                    "cameraId": cam.device_id,
                    "cameraName": self._camera_name(cam.device_id) or cam.device_id,
                    "tags": detected,
                    "description": f"Detected {', '.join(detected)}",
                })
                activities.append(dict(item))
        if self.history is not None:
            await self.history.record_async(*activities, emitted_by=cam.device_id)

    @contextlib.contextmanager
    def _live_detection(self) -> Iterator[None]:
        self._active_detections += 1
        self._detection_idle.clear()
        try:
            yield
        finally:
            self._active_detections -= 1
            if self._active_detections == 0:
                self._detection_idle.set()

    async def wait_for_detection_idle(self) -> None:
        while self._active_detections:
            await self._detection_idle.wait()

    async def _detect_objects(
        self, cam: PairedCameraState, frame: bytes, now_mono: float, animal_decisions: list[AnimalDecision],
    ) -> list[Detection]:
        detections = await self.detector.detect(frame)
        if "animal" in cam.enabled_types and cam.tracker is not None:
            return await self.animal_verifier.filter(
                frame, detections, animal_decisions, now_mono, filter_fn=cam.tracker.tracks_detection,
            )
        return detections

    async def _analyze_camera_loop(self, cam: PairedCameraState) -> None:
        """Sample low-FPS frames from RTSP, motion-gate YOLOX, and emit EventSmartDetect."""
        backoff = 1.0
        motion_gate = MotionGate(threshold=self.config.aiport.motion_threshold)
        zero_frame_failures = 0
        baseline_seeded = False
        # A late verification must only update the cache of the stream that submitted it.
        animal_decisions: list[AnimalDecision] = []
        videotoolbox_format = "nv12"
        retrying_videotoolbox_format = False
        assert cam.tracker is not None
        use_camera_clock = self._uses_camera_clock(cam)
        camera_clock_retry_at = 0.0
        camera_clock_backoff = 1.0
        read_clock_epoch = object()
        read_clock_offset_ms = None
        detect_fps = self.config.aiport.detect_fps
        analyze_width = self.config.aiport.analyze_max_width
        snapshot_width = self.config.aiport.snapshot_max_width
        if snapshot_width <= analyze_width:
            snapshot_width = 0

        while self._cameras.get(cam.device_id) is cam:
            proc: asyncio.subprocess.Process | None = None
            snapshot_frames: AnalyzerSnapshotFrames | None = None
            hwaccel, vaapi_device = await self._analyzer_hwaccel(cam)
            relay = self._local_flv_relay(cam)
            local = relay.subscribe_local() if relay is not None else None
            feeder = None
            frames_this_run = 0
            stderr_task = None
            probe_task = None
            probe_transport = None
            camera_clock = None
            probe_fds: tuple[int, ...] = ()
            probe_read = None
            failure = ""
            network_timeout = False
            rc = None
            read_started_at = None
            try:
                if snapshot_width:
                    snapshot_frames = cam.snapshot_frames = AnalyzerSnapshotFrames()
                args = build_analyzer_ffmpeg_args(
                    ffmpeg_path=self.config.ffmpeg_path,
                    stream_url=cam.stream_url,
                    detect_fps=detect_fps,
                    analyze_max_width=analyze_width,
                    vaapi_device=vaapi_device,
                    hwaccel_backend=hwaccel,
                    videotoolbox_format=videotoolbox_format,
                    snapshot_max_width=snapshot_width,
                    snapshot_fd=snapshot_frames.write_fd if snapshot_frames else None,
                    stream_width=cam.width,
                    stream_height=cam.height,
                    stdin_flv=local is not None,
                )
                if use_camera_clock and time.monotonic() >= camera_clock_retry_at:
                    camera_clock = CameraClock()
                    if local is not None:
                        # The FPS filter starts at the first input PTS, including a mid-stream
                        # GOP. Keep those absolute media timestamps for the upstream probe.
                        args.insert(1, "-copyts")
                        args = camera_clock.frame_stats_args(args)
                    else:
                        read_fd, write_fd = os.pipe()
                        probe_read = os.fdopen(read_fd, "rb", buffering=0)
                        probe_fds = (write_fd,)
                        args = camera_clock.ffmpeg_args(args, write_fd)
                pass_fds = probe_fds + ((snapshot_frames.write_fd,) if snapshot_frames else ())
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdin=asyncio.subprocess.PIPE if local is not None else None,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **({"pass_fds": pass_fds} if pass_fds else {}),
                )
                if local is not None:
                    assert proc.stdin is not None
                    feeder = asyncio.create_task(local.feed(proc.stdin))
                if probe_fds:
                    os.close(probe_fds[0])
                    probe_fds = ()
                if snapshot_frames is not None:
                    await snapshot_frames.start()
                if probe_read is not None and camera_clock is not None:
                    probe_stream = asyncio.StreamReader()
                    probe_transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                        lambda stream=probe_stream: asyncio.StreamReaderProtocol(stream), probe_read
                    )
                    probe_task = asyncio.create_task(camera_clock.read_probe(probe_stream, cam.device_id))
                assert proc.stdout is not None
                if (stderr := getattr(proc, "stderr", None)) is not None:
                    read_stderr = camera_clock.read_stderr if camera_clock else _stderr_tail
                    stderr_task = asyncio.create_task(read_stderr(stderr))
                buf = bytearray()
                last_forced_infer = 0.0
                read_wait_ms = 0.0
                run_timeline_start_ms = cam.analyzer_timeline_ms

                while self._cameras.get(cam.device_id) is cam:
                    read_started_at = time.monotonic()
                    chunk = await asyncio.wait_for(proc.stdout.read(65536), timeout=30.0)
                    if not chunk:
                        rc = await asyncio.wait_for(proc.wait(), timeout=2.0)
                        break
                    read_wait_ms += (time.monotonic() - read_started_at) * 1000
                    read_started_at = None
                    buf.extend(chunk)
                    for frame in iter_jpeg_frames(buf):
                        if frames_this_run == 0:
                            cam.hwaccel_backend = hwaccel
                            retrying_videotoolbox_format = False
                            if camera_clock is not None and camera_clock_retry_at:
                                LOG.info("AI Port camera clock startup recovered camSuffix=%s", cam.device_id[-4:])
                                camera_clock_retry_at = 0.0
                                camera_clock_backoff = 1.0
                        frames_this_run += 1
                        if snapshot_frames is not None:
                            snapshot_frames.advance(frames_this_run)
                        backoff = 1.0
                        now_mono = time.monotonic()
                        cam.latest_frame = frame
                        cam.latest_frame_at = now_mono
                        cam.frames_analyzed += 1

                        if frames_this_run == 1:
                            if cam.analyzer_disconnected_at is not None:
                                run_timeline_start_ms += (now_mono - cam.analyzer_disconnected_at) * 1000
                                cam.analyzer_disconnected_at = None
                            read_wait_ms = 0.0
                        # A queued burst can cover the same interval as a read stall.
                        # Compare cumulative times so the two clocks do not add up.
                        sampled_ms = (frames_this_run - 1) * 1000 / detect_fps
                        cam.analyzer_timeline_ms = run_timeline_start_ms + max(sampled_ms, read_wait_ms)
                        # Stamp this frame before inference can advance the relay clock.
                        wall_ms, stream_ms = self._camera_clocks(cam, now_mono)
                        read_wall_ms = wall_ms
                        clock_epoch = None
                        media_clock = camera_clock
                        if camera_clock is not None:
                            if local is not None and local.camera_clock is not None:
                                media_clock = local.camera_clock
                                wall_ms, clock_epoch = await media_clock.frame_timestamp(
                                    wall_ms, int(now_mono * 1000), pts_source=camera_clock,
                                )
                            else:
                                wall_ms, clock_epoch = await camera_clock.frame_timestamp(
                                    wall_ms, int(now_mono * 1000),
                                )
                            stream_ms = max(0, stream_ms + wall_ms - read_wall_ms)
                            if frames_this_run == 10:
                                LOG.info(
                                    "AI Port camera clock cam=%s samples=%d valid=%s correctionMs=%d originMonoMs=%s",
                                    cam.device_id, media_clock.samples,
                                    media_clock.calibrated and not camera_clock.failed,
                                    read_wall_ms - wall_ms, media_clock.origin_mono_ms,
                                )
                        if clock_epoch is None:
                            wall_offset_ms = read_wall_ms - int(now_mono * 1000)
                            if read_clock_offset_ms is None:
                                read_clock_offset_ms = wall_offset_ms
                            elif abs(wall_offset_ms - read_clock_offset_ms) > CLOCK_STEP_TOLERANCE_MS:
                                read_clock_epoch = object()
                                read_clock_offset_ms = wall_offset_ms
                            clock_epoch = read_clock_epoch
                        has_motion = motion_gate.has_motion(frame)
                        if not baseline_seeded:
                            baseline_seeded = True
                            last_forced_infer = now_mono
                            with self._live_detection():
                                dets = await self._detect_objects(cam, frame, now_mono, animal_decisions)
                            cam.tracker.seed_baseline(dets, wall_ms=wall_ms)
                            continue

                        package_followup_due = self._package_followup_due(cam, now_mono)
                        tracking = cam.tracker.needs_inference
                        # Treat an unusable imaging transition as a missed sample for live tracks.
                        should_infer = not motion_gate.scene_transition and (
                            tracking
                            or has_motion
                            or package_followup_due
                            or (now_mono - last_forced_infer >= 60.0)
                        )
                        if not (should_infer or tracking or cam.tracker.hold_due(wall_ms, stream_ms, clock_epoch)):
                            continue

                        with self._live_detection() if should_infer else contextlib.nullcontext():
                            all_dets = []
                            faces = None
                            has_vehicle = False
                            snapshot_frame = frame
                            if should_infer:
                                last_forced_infer = now_mono
                                dets = await self._detect_objects(cam, frame, now_mono, animal_decisions)
                                faces = await self._maybe_scan_faces(cam, dets, frame, now_mono)
                                pkg_dets = await self._maybe_scan_packages(
                                    cam,
                                    dets,
                                    frame,
                                    now_mono,
                                    has_motion=has_motion,
                                )
                                all_dets = dets + pkg_dets

                                has_vehicle = any(d.object_type == "vehicle" for d in dets)
                                if (
                                    not has_vehicle
                                    and has_motion
                                    and self._lpr_ready_for(cam)
                                    and now_mono - cam.lpr_last_mono >= LPR_MOTION_INTERVAL_S
                                ):
                                    for plate in await self._scan_plates(cam, frame, wall_ms, []):
                                        det = Detection(
                                            "licensePlate", plate.det_score, plate.box_1000,
                                            plate.box_norm, plate=plate,
                                        )
                                        if cam.tracker.matches_zone(det):
                                            all_dets.append(det)
                                            await self._record_plate(cam, plate)

                                # Tracks keep their best frame for snapshots; crop those from more pixels.
                                if snapshot_frames is not None and all_dets:
                                    snapshot_frame = await snapshot_frames.frame(frames_this_run) or frame
                            events = cam.tracker.update(
                                all_dets,
                                snapshot_frame,
                                wall_ms=wall_ms,
                                stream_ms=stream_ms,
                                clock_epoch=clock_epoch,
                                frame_timeline_ms=round(cam.analyzer_timeline_ms),
                                box_motion_fn=motion_gate.box_has_motion,
                                box_foreground_fn=motion_gate.box_has_foreground,
                                faces=faces,
                            )
                            if should_infer:
                                self._update_package_person_state(cam, dets, now_mono)
                            for ev_payload in events:
                                if media_clock is not None and ev_payload.get("edgeType") in {"enter", "leave"}:
                                    LOG.info(
                                        "AI Port camera clock event cam=%s edge=%s readWallMs=%d "
                                        "eventWallMs=%d correctionMs=%d samples=%d valid=%s",
                                        cam.device_id, ev_payload["edgeType"], read_wall_ms, ev_payload["clockWall"],
                                        read_wall_ms - ev_payload["clockWall"], media_clock.samples,
                                        media_clock.calibrated and not (camera_clock is not None and camera_clock.failed),
                                    )
                                await self._emit_smart_event(cam, ev_payload)
                            if (
                                now_mono - cam.lpr_last_mono >= LPR_MIN_INTERVAL_S
                                and has_vehicle
                                and self._lpr_ready_for(cam)
                            ):
                                tracked_wall_ms = cam.tracker.last_frame_wall_ms
                                assert tracked_wall_ms is not None
                                await self._run_lpr(cam, frame, tracked_wall_ms)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failure = str(exc)
                network_timeout = isinstance(exc, (TimeoutError, ConnectionError))
                if camera_clock is not None and frames_this_run == 0:
                    details = type(exc).__name__
                else:
                    details = redact_credentials(failure)
                LOG.warning(
                    "AI Port analyzer for %s interrupted (%s)", cam.device_id, details
                )
            finally:
                if frames_this_run:
                    cam.analyzer_disconnected_at = (
                        read_started_at if read_started_at is not None else time.monotonic()
                    )
                cam.hwaccel_backend = None
                if local is not None:
                    local.close()
                for fd in probe_fds:
                    os.close(fd)
                await terminate_process(proc)
                if feeder is not None:
                    await feeder
                if snapshot_frames is not None:
                    snapshot_frames.close()
                    cam.snapshot_frames = None
                if probe_task is not None:
                    await probe_task
                if probe_transport is not None:
                    probe_transport.close()
                elif probe_read is not None:
                    probe_read.close()
                if stderr_task is not None:
                    tail = await stderr_task
                    failure += " " + tail.decode(errors="replace")

            if self._cameras.get(cam.device_id) is not cam:
                break
            if local is not None and local.source_ended:
                # An upstream restart or queue overflow ends this decoder's input.
                # Neither implies a fault with hardware decode or the local clock sampler.
                zero_frame_failures = 0
                continue
            # A stream URL (including a camera name or credentials) is not diagnostic text.
            diagnostic = re.sub(r"\w+://\S+", "", failure).strip()
            ffmpeg_failed = proc is None or rc not in (None, 0)
            network_error = _NETWORK_FAILURE.search(diagnostic)
            local_error = ffmpeg_failed and diagnostic and not network_timeout
            hardware_failure = hwaccel and _HARDWARE_FAILURE.search(diagnostic)
            if (
                camera_clock is not None and frames_this_run == 0
                and local_error and not network_error and not hardware_failure
            ):
                camera_clock_retry_at = time.monotonic() + camera_clock_backoff
                LOG.warning(
                    "AI Port camera clock startup failed camSuffix=%s rc=%s; using frame read times "
                    "and retrying on reconnect after %.0fs",
                    cam.device_id[-4:], rc, camera_clock_backoff,
                )
                camera_clock_backoff = min(15.0, camera_clock_backoff * 2)
                continue
            # VideoToolbox may log errors without exiting, leaving stdout stalled.
            stalled_hardware = hwaccel == "videotoolbox" and network_timeout and hardware_failure
            if hwaccel and not network_error and (local_error or stalled_hardware):
                # FFmpeg cannot negotiate a download format from the VideoToolbox surface.
                # Try the other bit depth once before giving up on hardware decode.
                if (
                    hwaccel == "videotoolbox"
                    and not retrying_videotoolbox_format
                    and f"invalid output format {videotoolbox_format} for hwframe download"
                    in diagnostic.lower()
                ):
                    videotoolbox_format = "p010le" if videotoolbox_format == "nv12" else "nv12"
                    retrying_videotoolbox_format = True
                    continue
                zero_frame_failures = zero_frame_failures + 1 if frames_this_run == 0 else 0
                if hardware_failure or zero_frame_failures >= 3:
                    cam.hwaccel_disabled = True
                    camera_clock_retry_at = 0.0
                    camera_clock_backoff = 1.0
                    LOG.warning(
                        "AI Port analyzer disabling %s for %s after ffmpeg failure (rc=%s)",
                        "VA-API" if hwaccel == "vaapi" else "VideoToolbox",
                        cam.device_id,
                        rc,
                    )
                    continue
            else:
                zero_frame_failures = 0
            await asyncio.sleep(backoff)
            if frames_this_run == 0:
                backoff = min(15.0, backoff * 2)
