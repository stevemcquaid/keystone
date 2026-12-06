"""Read-only hardware inventory and FFmpeg decode readiness probes."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_VAAPI_DEVICE = "/dev/dri/renderD128"
KFD_DEVICE = Path("/dev/kfd")
_DRI = Path("/dev/dri")
_DRM_SYSFS = Path("/sys/class/drm")
_NVIDIA = Path("/dev/nvidia0")
_VENDORS = {"0x8086": "Intel", "0x1002": "AMD", "0x10de": "NVIDIA"}
_VAAPI_LOCK = threading.Lock()
_VAAPI_FAILURE_TTL_S = 60.0
_VAAPI_CACHE: dict[tuple[str, str], tuple[bool, float]] = {}


@dataclass(frozen=True)
class DeviceAccess:
    accessible: bool
    gid: int


@dataclass(frozen=True)
class RenderNode:
    path: str
    accessible: bool
    gid: int
    vendor_id: str | None
    device_id: str | None

    @property
    def vendor(self) -> str | None:
        return _VENDORS.get(self.vendor_id or "")


def _read_pci_id(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip().lower() or None
    except (OSError, UnicodeError):
        return None


def probe_device_access(path: Path) -> DeviceAccess | None:
    """Inspect read/write access and the numeric owning group of a device."""
    try:
        gid = path.stat().st_gid
    except OSError:
        return None
    return DeviceAccess(accessible=os.access(path, os.R_OK | os.W_OK), gid=gid)


def permissions_allow_rw(path: str | Path) -> bool:
    """Return True if the file's mode bits give this process read/write access."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    if os.getuid() == 0:
        return True
    if st.st_uid == os.getuid():
        bits = 0o600
    elif st.st_gid == os.getgid() or st.st_gid in os.getgroups():
        bits = 0o060
    else:
        bits = 0o006
    return st.st_mode & bits == bits


@lru_cache(maxsize=1)
def probe_render_nodes() -> tuple[RenderNode, ...]:
    if sys.platform != "linux":
        return ()
    try:
        paths = sorted(_DRI.glob("renderD*"))
    except OSError:
        return ()
    nodes = []
    for path in paths:
        access = probe_device_access(path)
        if access is None:
            continue
        pci = _DRM_SYSFS / path.name / "device"
        nodes.append(RenderNode(
            str(path), access.accessible, access.gid,
            _read_pci_id(pci / "vendor"), _read_pci_id(pci / "device"),
        ))
    return tuple(nodes)


# Coral Edge TPU USB IDs: before and after the runtime loads its firmware.
_CORAL_USB_IDS = frozenset({("1a6e", "089a"), ("18d1", "9302")})
_USB_SYSFS = Path("/sys/bus/usb/devices")


def probe_coral_devices() -> tuple[str, ...]:
    """Edge TPUs visible to this host: ``usb`` entries from sysfs and PCIe ``/dev/apex_*`` nodes."""
    if sys.platform != "linux":
        return ()
    found = []
    try:
        for dev in sorted(_USB_SYSFS.glob("*")):
            ids = (_read_pci_id(dev / "idVendor"), _read_pci_id(dev / "idProduct"))
            if ids in _CORAL_USB_IDS:
                found.append(f"usb:{dev.name}")
        found.extend(str(path) for path in sorted(Path("/dev").glob("apex_*")))
    except OSError:
        pass
    return tuple(found)


def probe_gpu_device_files() -> tuple[str, ...]:
    if sys.platform != "linux":
        return ()
    return tuple(str(path) for path in (KFD_DEVICE, _NVIDIA) if os.path.exists(path))


def probe_vaapi_device(device: str) -> bool:
    """Check read/write access to the configured VA-API render node."""
    return bool(device) and os.path.exists(device) and os.access(device, os.R_OK | os.W_OK)


def _probe_vaapi_ffmpeg(ffmpeg_path: str, device: str) -> bool:
    if not probe_vaapi_device(device):
        return False
    key = (ffmpeg_path, device)
    now = time.monotonic()
    cached = _VAAPI_CACHE.get(key)
    if cached is not None:
        ok, expires_at = cached
        if ok or now < expires_at:
            return ok
    try:
        subprocess.run(
            [
                ffmpeg_path, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-init_hw_device", f"vaapi=va:{device}",
                "-f", "lavfi", "-i", "nullsrc=s=16x16", "-frames:v", "1", "-f", "null", "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        if len(_VAAPI_CACHE) >= 16:
            _VAAPI_CACHE.clear()
        _VAAPI_CACHE[key] = (False, time.monotonic() + _VAAPI_FAILURE_TTL_S)
        return False
    if len(_VAAPI_CACHE) >= 16:
        _VAAPI_CACHE.clear()
    _VAAPI_CACHE[key] = (True, float("inf"))
    return True


def _clear_vaapi_cache() -> None:
    with _VAAPI_LOCK:
        _VAAPI_CACHE.clear()


_probe_vaapi_ffmpeg.cache_clear = _clear_vaapi_cache  # type: ignore[attr-defined]


def probe_vaapi_ffmpeg(ffmpeg_path: str, device: str) -> bool:
    # Lock serializes concurrent misses when cameras start together.
    with _VAAPI_LOCK:
        return _probe_vaapi_ffmpeg(ffmpeg_path, device)


@lru_cache(maxsize=8)
def probe_videotoolbox(ffmpeg_path: str) -> bool:
    """Check whether the configured macOS FFmpeg advertises VideoToolbox decode."""
    if sys.platform != "darwin":
        return False
    try:
        result = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "videotoolbox" in result.stdout.splitlines()


def vaapi_candidates(mode: str, device: str) -> tuple[str, ...]:
    if sys.platform != "linux" or mode not in {"auto", "vaapi"}:
        return ()
    if mode == "auto" and device == DEFAULT_VAAPI_DEVICE and not os.path.exists(device):
        return tuple(node.path for node in probe_render_nodes() if node.accessible)
    return (device,)


def probe_video_decode(ffmpeg_path: str, mode: str, device: str) -> tuple[str | None, str | None]:
    """Return the available backend and its selected device, if required."""
    if sys.platform == "darwin" and mode in {"auto", "videotoolbox"}:
        if probe_videotoolbox(ffmpeg_path):
            return "videotoolbox", None
    for path in vaapi_candidates(mode, device):
        if probe_vaapi_ffmpeg(ffmpeg_path, path):
            return "vaapi", path
    return None, None
