"""Async AI job worker: FFmpeg frame extraction, CLIP indexing, VLM captions, Protect callbacks.

Portions adapted from Olli0103/unifi-protect-local-ai (Apache-2.0); modified for Keystone.
"""

from __future__ import annotations

import asyncio
import base64
import heapq
import itertools
import json
import logging
import math
import re
import ssl
import sys
import tempfile
import time
import unicodedata
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

import aiohttp
from PIL import Image, ImageColor

from .config import Config, normalize_camera_id
from .control import CommandError, DeviceStateStore
from .embedder import CLIP_DIM, Embedder
from .enhancer import FaceEnhancer
from .face import FaceEventResult, FaceRecognizer, Identity, extract_native_identities
from .history import MAX_THUMB_ITEMS, HistoryStore
from .lpr import (
    PROTECT_VEHICLE_TYPES,
    LicensePlateRecognizer,
    PlateEventResult,
    build_lpr_inference_payload,
    vehicle_attrs_from_vlm,
)
from .native_face import build_face_inference_payload, deduplicate_event_faces
from .notifier import EventNotifier
from .ram_tags import RamTagVocabulary
from .reid import REID_MODEL, project_to_reid_1024
from .stt import (
    Transcriber,
    build_stt_payload,
    event_stt_segments,
    export_start_ms,
    extract_audio,
)
from .taxonomy import (
    DELIVERY_TOKENS,
    EXTENDED_CARRIER_BRANDS,
    OBJECT_FILTER_WORDS,
    VEHICLE_TYPE_WORDS,
    WILDLIFE_SPECIES,
    singular_candidates,
)
from .text_utils import (
    compile_names_pattern,
    contains_token_sequence,
    name_mentioned,
    redact_names,
    tokenize_words,
)
from .tls import PinnedTCPConnector
from .vlm import SUBJECT_TYPES, VisionClient, VisionResult
from .wildlife import (
    EMPTY_SCENE_PHRASES,
    WildlifeClassifier,
    WildlifeResult,
    consolidate_wildlife_crops,
    reconcile_wildlife_with_vlm,
)

if TYPE_CHECKING:
    from .aiport_coral import CoralDetector
    from .aiport_detector import YoloxDetector

LOG = logging.getLogger(__name__)

_CAMERA_SUMMARY_DISABLED = "AI Summary is turned off for this camera in Keystone."
_SNAPSHOT_TYPES = frozenset({"person", "vehicle", "animal", "package"})
_INDEX_META_SOURCES = ("thumbnailMeta", "roiMeta", "personMeta", "vehicleMeta")
_DEFAULT_META_KINDS = {"personMeta": "person", "vehicleMeta": "vehicle"}
_THUMBNAIL_EVENT_TOLERANCE_MS = 1000
_INDEX_EXPORT_TS_SPAN_MS = 2000
_INDEX_EXPORT_MARGIN_MS = 500
_INDEX_EXPORT_FETCH_TIMEOUT_S = 5.0
_INDEX_EXPORT_TOTAL_TIMEOUT_S = 10.0
_INDEX_EXPORT_HEADROOM_S = 20.0
_INDEX_FRAME_MAX_LATE_S = 0.1
_CLASS_ATTR_KEYS: dict[str, frozenset[str]] = {
    "vehicle": frozenset({"vehicle_color", "vehicle_make", "vehicle_type", "carrier"}),
    "person": frozenset({"clothing", "accessories", "carrier"}),
    "animal": frozenset(),
    "package": frozenset({"carrier"}),
}
_MIN_CONTEXT_CROP_SIDE = 0.035
_MIN_CONTEXT_CROP_AREA = 0.003
_MAX_SIGHTING_EMBEDDINGS = 4
_PASSING_VERBS = frozenset(
    {
        "walk",
        "walks",
        "walked",
        "walking",
        "run",
        "runs",
        "running",
        "jog",
        "jogs",
        "jogging",
        "pass",
        "passes",
        "passed",
        "passing",
        "stroll",
        "strolls",
        "strolling",
        "cycle",
        "cycles",
        "cycling",
        "bike",
        "bikes",
        "biking",
    }
)
_PASSING_PREPS = frozenset({"past", "by", "near", "alongside"})
_OCCUPANCY_TOKENS = frozenset(
    {
        "sit",
        "sits",
        "sitting",
        "sat",
        "drive",
        "drives",
        "driving",
        "drove",
        "driver",
        "enter",
        "enters",
        "entering",
        "entered",
        "inside",
    }
)
_OCCUPANCY_PHRASES: tuple[tuple[str, ...], ...] = (
    ("get", "in"),
    ("gets", "in"),
    ("getting", "in"),
    ("get", "into"),
    ("gets", "into"),
    ("getting", "into"),
    ("step", "in"),
    ("steps", "in"),
    ("stepping", "in"),
    ("step", "into"),
    ("steps", "into"),
    ("stepping", "into"),
    ("behind", "the", "wheel"),
)
_EMPTY_SCENE_PHRASES: tuple[tuple[str, ...], ...] = tuple(
    tuple(phrase.split())
    for phrase in (
        "no people or vehicles",
        "no person or vehicle",
        *EMPTY_SCENE_PHRASES,
    )
)
_FALLBACK_VEHICLE_TYPES = VEHICLE_TYPE_WORDS | {"coupe", "hatchback", "wagon", "crossover", "camper", "rv"}
_HINT_VEHICLE_TYPES = _FALLBACK_VEHICLE_TYPES | PROTECT_VEHICLE_TYPES.keys()
_FALLBACK_CLASS_TOKENS: dict[str, frozenset[str]] = {
    "vehicle": OBJECT_FILTER_WORDS["vehicle"] | _FALLBACK_VEHICLE_TYPES | {"chevy", "vw", "volvo", "gmc", "ram", "dodge"},
    "person": OBJECT_FILTER_WORDS["person"]
    | frozenset(
        {
            "someone",
            "individual",
            "figure",
            "cyclist",
            "mailman",
            "shirt",
            "jacket",
            "coat",
            "hoodie",
            "sweater",
            "shorts",
            "pants",
            "jeans",
            "dress",
            "hat",
            "cap",
            "backpack",
        }
    ),
    "animal": OBJECT_FILTER_WORDS["animal"] | frozenset({"fawn", "possum"}),
    "package": OBJECT_FILTER_WORDS["package"] | frozenset({"cardboard", "mailer"}),
}


def _add_wildlife_tags(tags: list[dict[str, Any]], result: WildlifeResult) -> None:
    existing = {entry["tag"] for entry in tags}
    for tag in result.ram_tags:
        if tag not in existing:
            tags.append({"tag": tag, "confScore": round(result.confidence, 4)})


def _is_usable_context_region(region: tuple[float, float, float, float]) -> bool:
    """Reject tiny distant bounding boxes whose low-res CLIP crops match spuriously."""
    w = max(0.0, region[2] - region[0])
    h = max(0.0, region[3] - region[1])
    return w >= _MIN_CONTEXT_CROP_SIDE and h >= _MIN_CONTEXT_CROP_SIDE and (w * h) >= _MIN_CONTEXT_CROP_AREA


def _is_empty_description(description: str, *, subjects: Sequence[str] | None = None) -> bool:
    if subjects is not None:
        return len(subjects) == 0
    tokens = tokenize_words(description)
    return any(contains_token_sequence(tokens, phrase) for phrase in _EMPTY_SCENE_PHRASES)


def _description_mentions_class(
    description: str,
    tags: list[str] | None,
    attributes: dict[str, Any] | None,
    object_class: str,
    *,
    subjects: Sequence[str] | None = None,
) -> bool:
    cls = object_class.lower()
    if subjects is not None:
        if cls not in subjects:
            return False
        if len(subjects) == 1:
            return True
    if attributes:
        if cls == "vehicle" and any(
            attributes.get(k) for k in ("vehicle_color", "vehicle_make", "vehicle_type")
        ):
            return True
        if cls == "person" and any(attributes.get(k) for k in ("clothing", "accessories")):
            return True
    vocab_words = _FALLBACK_CLASS_TOKENS.get(cls)
    if vocab_words is None:
        return True
    haystack = f"{description} {' '.join(tags)}" if tags else description
    return any(
        cand in vocab_words
        for tok in tokenize_words(haystack)
        for cand in singular_candidates(tok)
    )


def _filter_attributes_for_object(
    attributes: dict[str, Any] | None, object_class: str | None
) -> dict[str, Any]:
    """Keep only VLM attributes that belong to the given tracked object class."""
    if not attributes:
        return {}
    if not object_class:
        return dict(attributes)
    allowed = _CLASS_ATTR_KEYS.get(object_class.lower())
    if allowed is None:
        return dict(attributes)
    return {k: v for k, v in attributes.items() if k in allowed}
_VERIFY_PROMPTS = {
    "person": "a photo of a person",
    "vehicle": "a photo of a car, truck or other vehicle",
    "animal": "a photo of an animal such as a cat, dog or bird",
    "package": "a photo of a parcel or cardboard package",
    "background": "a photo of an empty scene with no person, vehicle or animal",
}
# Execution budget for one retroactive event, measured from dequeue (not admission) so a
# backlog behind live work never silently expires without the callback Protect waits for.
_RETRO_EXEC_BUDGET_S = 300.0
# Concurrent thumbnail downloads per retroactive event.
_RETRO_FETCH_CONCURRENCY = 4
# Bound each historical inference on macOS, where the CPU and GPU share memory bandwidth.
_MACOS_RETRO_EMBED_BATCH = 2
_MACOS_RETRO_FOREGROUND_WAIT_S = 0.25
# Protect smart-detect attribute keys worth turning into RAM tags (color, vehicle type, ...).
_RETRO_ATTR_KEY_RE = re.compile(
    r"colou?r|type|make|brand|model|carrier|clothing|accessor", re.IGNORECASE
)
_RETRO_ATTR_VALUE_KEYS = ("val", "value", "name", "label")


class MediaFetchError(RuntimeError):
    """Non-200 response from Protect's media/callback host, carrying the HTTP status."""

    def __init__(self, path: str, status: int) -> None:
        super().__init__(f"Protect media GET {path} returned HTTP {status}")
        self.path = path
        self.status = status


def _attr_value(raw: Any) -> str | None:
    """Pull a string label from a Protect attribute value ("red" or {"val": "red", ...})."""
    if isinstance(raw, str):
        return raw.strip() or None
    if isinstance(raw, dict):
        conf = raw.get("confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            # Protect reports 0-100; tolerate 0-1 floats too. Drop low-confidence guesses.
            pct = conf * 100.0 if conf <= 1.0 else float(conf)
            if pct < 50.0:
                return None
        for key in _RETRO_ATTR_VALUE_KEYS:
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def protect_attributes_to_tag_inputs(attributes: Any) -> dict[str, Any]:
    """Flatten Protect thumbnail attributes into the {key: str | [str]} shape map_event_tags reads.

    Only color / type / make style keys are kept; identifiers, plates, zones and confidences
    are dropped so they can never leak into RAM tags.
    """
    if not isinstance(attributes, dict):
        return {}
    out: dict[str, Any] = {}
    for key, raw in attributes.items():
        if not isinstance(key, str) or not _RETRO_ATTR_KEY_RE.search(key):
            continue
        if isinstance(raw, list):
            vals = [v for v in (_attr_value(item) for item in raw) if v]
            if vals:
                out[key] = vals
        else:
            val = _attr_value(raw)
            if val:
                out[key] = val
    return out


def _as_tracker_id(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw


_PRIORITY_ORDER = {
    "on_demand": 0,
    "segment": 0,
    "reverify": 1,
    "describeImage": 2,
    "recognizeKeyFrames": 2,
    "enhanceImage": 2,
    "speechToText": 3,  # Ahead of retroactive indexing, behind live captions
    "indexImages": 4,
}
ENHANCE_RES_PATH = "/internal/aiprocessors/image/enhanced"
_PROTECT_CAPTION_BUDGET_S = 120.0
_LOCAL_CAPTION_BUDGET_S = 600.0
_LATE_CALLBACK_GRACE_S = 15.0
_ENHANCE_BUDGET_SECONDS = 90.0
_STT_BUDGET_SECONDS = 120.0
_STT_REQUIRED_FIELDS = ("camera", "event", "reqUrl")

ACTIVITY_MAX_ITEMS = 60
ACTIVITY_MAX_THUMB_ITEMS = MAX_THUMB_ITEMS
ACTIVITY_MAX_THUMB_BYTES = 12 * 1024  # Strict 12 KB cap per thumbnail (20 * 12 KB <= 240 KB)


def encode_activity_thumbnail(
    image_bytes: bytes | None,
    *,
    max_side: int = 96,
    max_bytes: int = ACTIVITY_MAX_THUMB_BYTES,
) -> str | None:
    """Re-encode an image crop to a tiny JPEG data URI capped at ``max_bytes``."""
    if not image_bytes or max_bytes <= 64:
        return None
    try:
        src = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return None
    sides = [s for s in (max_side, 64, 48) if s <= max_side] or [max_side]
    for side in sides:
        thumb = src.copy()
        thumb.thumbnail((side, side))
        for quality in (72, 58, 44, 30):
            buf = BytesIO()
            try:
                thumb.save(buf, format="JPEG", quality=quality, optimize=True)
            except Exception:
                buf = BytesIO()
                thumb.save(buf, format="JPEG", quality=quality)
            raw = buf.getvalue()
            if len(raw) > max_bytes:
                continue
            data_uri = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
            if len(data_uri.encode("ascii")) <= max_bytes:
                return data_uri
    return None


def append_activity(
    ring: deque[dict[str, Any]],
    entry: dict[str, Any],
    *,
    thumb_jpeg: bytes | None = None,
    max_thumb_items: int = ACTIVITY_MAX_THUMB_ITEMS,
    max_thumb_bytes: int = ACTIVITY_MAX_THUMB_BYTES,
) -> dict[str, Any]:
    """Prepend a diagnostic activity item to ``ring``, enforcing strict thumbnail bounds."""
    item = dict(entry)
    item.setdefault("timestamp", int(time.time() * 1000))
    if thumb_jpeg is not None:
        encoded = encode_activity_thumbnail(thumb_jpeg, max_bytes=max_thumb_bytes)
        if encoded:
            item["thumbnail"] = encoded
        else:
            item.pop("thumbnail", None)
    elif "thumbnail" in item:
        raw_thumb = item["thumbnail"]
        if (
            not isinstance(raw_thumb, str)
            or not raw_thumb.startswith(("data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,"))
            or len(raw_thumb.encode("utf-8")) > max_thumb_bytes
        ):
            item.pop("thumbnail", None)
    ring.appendleft(item)
    for idx, existing in enumerate(ring):
        if idx >= max_thumb_items and "thumbnail" in existing:
            existing.pop("thumbnail", None)
    return item


_EVENT_CAPTIONS = frozenset({"recognizeKeyFrames", "describeImage"})
#: Worker operations that produce a vision caption (the dashboard's "Vision captions").
_CAPTION_OPERATIONS = _EVENT_CAPTIONS | {"on_demand"}


def _job_category(operation: str) -> str:
    """Protect getTaskQueueInfo bucket for a worker operation."""
    return "stt" if operation == "speechToText" else "ram"


@dataclass(order=True)
class _QueuedJob:
    priority: int
    seq: int
    operation: str = field(compare=False)
    payload: dict[str, Any] = field(compare=False)
    res_url: str = field(compare=False)
    admitted_at: float = field(compare=False)
    deadline: float = field(compare=False)
    timings: dict[str, float] = field(default_factory=dict, compare=False)
    caption_skipped: bool = field(default=False, compare=False)
    active_phase: tuple[str, float] | None = field(default=None, compare=False)

    def set_phase(self, phase: str | None) -> float:
        now = time.monotonic()
        if self.active_phase is not None:
            previous, started = self.active_phase
            self.timings[previous] = now - started
        self.active_phase = (phase, now) if phase is not None else None
        return now

    def timing_summary(self, now: float) -> str:
        parts = [f"timeout={self.deadline - self.admitted_at:.1f}s"]
        for phase in ("queued", "media", "vlm_wait", "inference", "callback"):
            if phase in self.timings:
                parts.append(f"{phase}={self.timings[phase]:.1f}s")
            elif self.active_phase is not None and phase == self.active_phase[0]:
                parts.append(f"{phase}={now - self.active_phase[1]:.1f}s+ (in progress)")
            else:
                parts.append(f"{phase}=skipped")
        return " ".join(parts)


class _LiveJobQueue(asyncio.PriorityQueue[_QueuedJob]):
    """Bounded live queue with nonblocking admission and dispatch."""

    def get_runnable(self, *, allow_captions: bool) -> _QueuedJob | None:
        if self.empty():
            return None
        if allow_captions or self._queue[0].operation not in _EVENT_CAPTIONS:
            return self.get_nowait()

        # Only scan the heap when its head is waiting on caption capacity.
        job = min((j for j in self._queue if j.operation not in _EVENT_CAPTIONS), default=None)
        if job is not None:
            self._queue.remove(job)
            heapq.heapify(self._queue)
        return job


@dataclass(eq=False)
class _CaptionVlmSlot:
    camera: str
    event: str
    active: bool = True
    resume: asyncio.Event | None = None


class _VlmGate:
    """Lend a held caption permit to a summary until its VLM work finishes."""

    def __init__(self, slots: int) -> None:
        self._sem = asyncio.Semaphore(max(1, slots))
        self._changed = asyncio.Event()
        self._summary_turn = asyncio.Lock()
        self._describing: dict[_CaptionVlmSlot, asyncio.Task[VisionResult]] = {}

    def _release(self) -> None:
        self._sem.release()
        self._changed.set()

    @asynccontextmanager
    async def caption(self, camera: str, event: str) -> AsyncIterator[_CaptionVlmSlot]:
        await self._sem.acquire()
        slot = _CaptionVlmSlot(camera, event)
        try:
            yield slot
        finally:
            slot.active = False
            # If the summary still owns the permit, its exit will release it.
            if slot.resume is None or slot.resume.is_set():
                self._release()

    async def describe_caption(
        self, slot: _CaptionVlmSlot, describe: Callable[[], Coroutine[Any, Any, VisionResult]]
    ) -> VisionResult:
        while True:
            task = asyncio.create_task(describe())
            self._describing[slot] = task
            self._changed.set()
            try:
                result = await task
            except asyncio.CancelledError:
                # A worker timeout or shutdown still cancels the whole caption.
                owner = asyncio.current_task()
                if slot.resume is None or (owner is not None and owner.cancelling()):
                    raise
            else:
                if slot.resume is None:
                    return result
            finally:
                del self._describing[slot]
            await slot.resume.wait()
            slot.resume = None

    @asynccontextmanager
    async def summary(self, event: str) -> AsyncIterator[None]:
        borrowed = None
        acquired = False
        try:
            # Only acquisition is serialized. Summaries can use separate permits.
            async with self._summary_turn:
                while self._sem.locked():
                    candidate = next((
                        (slot, task) for slot, task in reversed(self._describing.items())
                        if slot.resume is None and not task.done() and not task.cancelling()
                    ), None)
                    if candidate is not None:
                        borrowed, task = candidate
                        borrowed.resume = asyncio.Event()
                        task.cancel()
                        LOG.info(
                            "Paused caption event=%s cam=%s for on-demand summary event=%s; retrying after it",
                            borrowed.event, borrowed.camera, event,
                        )
                        # Wait for request cleanup without forwarding summary cancellation.
                        await asyncio.wait((task,))
                        break
                    # Registrations and permit releases both wake a waiting summary.
                    self._changed.clear()
                    await self._changed.wait()
                else:
                    await self._sem.acquire()
                    acquired = True
            yield
        finally:
            if borrowed is not None:
                assert borrowed.resume is not None
                borrowed.resume.set()
                if not borrowed.active:
                    self._release()
            elif acquired:
                self._release()


@dataclass(slots=True)
class _LinkedIdentity:
    identity: Identity
    origin_ms: int = 0
    origin_recorded_at: float = 0.0
    direct: bool = False

    @property
    def name(self) -> str:
        return self.identity.name

    @property
    def kind(self) -> str:
        return self.identity.kind


@dataclass(slots=True)
class _RecentSighting:
    recorded_at: float
    start_ms: int
    end_ms: int
    camera_id: str
    camera_label: str
    object_class: str | None
    description: str
    embedding: list[float]
    identities: tuple[str, ...] = ()  # Directly recognized names (face / Protect), never propagated
    extra_embeddings: tuple[list[float], ...] = ()
    event_id: str = ""
    episode_id: int = 0
    event_classes: frozenset[str] = frozenset()
    tags: tuple[str, ...] = ()
    attributes: dict[str, str] = field(default_factory=dict)
    linked_identities: tuple[_LinkedIdentity, ...] = ()
    person_count: int = 0
    class_tracker_count: int = 0
    animal_species: str = ""
    full_frame_subject: str | None = None

    def all_embeddings(self) -> tuple[list[float], ...]:
        if not self.embedding:
            return self.extra_embeddings
        if not self.extra_embeddings:
            return (self.embedding,)
        return (self.embedding, *self.extra_embeddings)


@dataclass(slots=True)
class _MatchedSighting:
    sighting: _RecentSighting
    similarity: float
    tier: str  # "strong" | "episode" | "cross_view" | "bridge" | "temporal"
    matched_class: str | None
    delta_s: int


def _fold_accents(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", value) if not unicodedata.combining(c))


def _hint_attribute(key: str, raw: str, vocab: RamTagVocabulary, carrier: str, description: str) -> str:
    value = " ".join(raw.lower().split())
    if not value or not raw.isprintable():
        return ""
    # Fold accents for vocabulary lookup only. Preserve the source spelling in the hint.
    label = _fold_accents(value)
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", label):
        return ""
    if EXTENDED_CARRIER_BRANDS.intersection(tokenize_words(label)) or name_mentioned(label, _fold_accents(carrier)):
        return ""

    if key == "vehicle_color":
        colors = label.split()
        named = label.replace(" ", "") in ImageColor.colormap
        two_colors = len(colors) == 2 and all(word in ImageColor.colormap for word in colors)
        return value if named or two_colors else ""
    if key == "vehicle_type":
        if label in _HINT_VEHICLE_TYPES:
            return value
        head = label.rsplit(" ", 1)[-1]
        return value if head in _HINT_VEHICLE_TYPES and vocab.recognizes_label(label) else ""
    if key == "vehicle_make":
        if label in _HINT_VEHICLE_TYPES:
            return ""
        if label in _FALLBACK_CLASS_TOKENS["vehicle"]:
            return value
        # For unfamiliar makes require a visual label corroborated by the source.
        # A flat RAM tag alone could just as easily name a place or an action.
        parts = label.split("-")
        if all(part in vocab.colorable_labels or part in OBJECT_FILTER_WORDS["vehicle"] for part in parts):
            return value if name_mentioned(description, value) else ""
        return ""

    # A color-qualified object is evidence of appearance. For other accessories
    # use the source's wearing/carrying phrase to distinguish them from scene tags.
    words = label.split()
    while len(words) > 1 and words[0] in ImageColor.colormap:
        words.pop(0)
    noun = " ".join(words)
    if noun in _FALLBACK_CLASS_TOKENS["vehicle"] or any(noun in terms for terms in OBJECT_FILTER_WORDS.values()):
        return ""
    if any(singular in vocab.colorable_labels for singular in singular_candidates(noun)):
        return value
    if vocab.recognizes_label(noun) and (
        noun in _FALLBACK_CLASS_TOKENS["person"]
        or re.search(rf"\b(?:wearing|carrying|holding) (?:an? |the )?{re.escape(value)}(?!\w)", description, re.IGNORECASE)
    ):
        return value
    return ""


def _sighting_hint_details(sighting: _RecentSighting, vocab: RamTagVocabulary) -> str:
    object_class = sighting.object_class or sighting.full_frame_subject
    if object_class not in _CLASS_ATTR_KEYS:
        return "unclassified subject"
    if sighting.class_tracker_count > 1:
        # The event-wide appearance cannot distinguish individual trackers.
        return object_class
    # Carrier names belong to the current frames; stored carrier metadata still supports matching.
    carrier = sighting.attributes.get("carrier", "")
    details = []
    for key in sorted(_CLASS_ATTR_KEYS[object_class] - {"carrier"}):
        raw = sighting.attributes.get(key, "")
        items = raw.split(",") if object_class == "person" else [raw]
        values = []
        remaining = 64
        for item in items:
            item = item.strip()
            if len(item) > remaining:
                continue
            value = _hint_attribute(key, item, vocab, carrier, sighting.description)
            if value:
                values.append(value)
                remaining -= len(value) + len(", ")
        if values:
            details.append(f"{key.replace('_', ' ')}={', '.join(values)}")
    if object_class == "animal" and sighting.animal_species:
        details.append(f"species={sighting.animal_species}")
    return f"{object_class} ({', '.join(details)})" if details else object_class


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na * nb)
    return (dot / denom) if denom > 0.0 else 0.0


def _max_embedding_similarity(
    q_vecs: Sequence[list[float]], s_vecs: Sequence[list[float]]
) -> float:
    """Best pairwise cosine similarity between two multi-view embedding lists (-1.0 when empty)."""
    best = -1.0
    for q in q_vecs:
        if not q:
            continue
        for s in s_vecs:
            if not s or len(q) != len(s):
                continue
            sim = _cosine_similarity(q, s)
            if sim > best:
                best = sim
    return best


def _select_diverse_embeddings(
    vectors: Sequence[list[float]], max_count: int = _MAX_SIGHTING_EMBEDDINGS
) -> list[list[float]]:
    """Keep up to ``max_count`` temporally spread, non-duplicate embeddings (first..last)."""
    usable = [list(v) for v in vectors if v]
    if len(usable) <= 1 or max_count <= 1:
        return usable[:max_count]
    deduped: list[list[float]] = [usable[0]]
    for vec in usable[1:-1]:
        if _cosine_similarity(vec, deduped[-1]) <= 0.985:
            deduped.append(vec)
    last = usable[-1]
    if _cosine_similarity(last, deduped[-1]) <= 0.985 or len(deduped) == 1:
        if _cosine_similarity(last, deduped[-1]) <= 0.999:
            deduped.append(last)
    if len(deduped) <= max_count:
        return deduped
    indices: list[int] = []
    span = len(deduped) - 1
    for i in range(max_count):
        idx = round(i * span / (max_count - 1))
        if not indices or idx != indices[-1]:
            indices.append(idx)
    return [deduped[i] for i in indices]


def _sighting_is_delivery(
    description: str,
    tags: Sequence[str] | None = None,
    attributes: dict[str, Any] | None = None,
) -> bool:
    if attributes and str(attributes.get("carrier") or "").strip():
        return True
    haystack = f"{description} {' '.join(tags)}" if tags else description
    tokens = tokenize_words(haystack)
    if any(tok in DELIVERY_TOKENS for tok in tokens):
        return True
    return contains_token_sequence(tokens, ("mail", "truck"))


def _is_plausible_vehicle_person_link(
    description: str,
    *,
    face_inside_vehicle: bool,
    vehicle_interaction: str | None = None,
) -> bool:
    """True when evidence indicates the person occupies/enters/drives the vehicle, not passing or standing beside it."""
    if face_inside_vehicle:
        return True
    if vehicle_interaction is not None:
        return vehicle_interaction == "occupant"
    if not description:
        return False
    tokens = tokenize_words(description)
    for i in range(len(tokens) - 1):
        if tokens[i] in _PASSING_VERBS and tokens[i + 1] in _PASSING_PREPS:
            return False
    if any(tok in _OCCUPANCY_TOKENS for tok in tokens):
        return True
    return any(contains_token_sequence(tokens, phrase) for phrase in _OCCUPANCY_PHRASES)


def _face_inside_vehicle_boxes(
    face_result: FaceEventResult | None,
    body: dict[str, Any],
    clip_start: int,
    clip_end: int,
) -> bool:
    if face_result is None or not face_result.matches:
        return False
    veh_by_ts = collect_vehicle_regions(body, clip_start, clip_end)
    if not veh_by_ts:
        return False
    for match in face_result.matches:
        fx1, fy1, fx2, fy2 = match.detection.bbox_norm()
        cx = (fx1 + fx2) / 2.0
        cy = (fy1 + fy2) / 2.0
        candidate_ts = (
            [vt for vt in veh_by_ts if abs(vt - match.frame_ts) <= _FACE_REGION_MAX_DT_MS]
            if match.frame_ts is not None
            else list(veh_by_ts)
        )
        for vt in candidate_ts:
            for _tr, (vx1, vy1, vx2, vy2), _conf in veh_by_ts[vt]:
                if (vx1 - 0.02) <= cx <= (vx2 + 0.02) and (vy1 - 0.02) <= cy <= (vy2 + 0.02):
                    return True
    return False


def _format_rel_time(delta_s: int) -> str:
    if abs(delta_s) <= 2:
        return "around the same time"
    if delta_s > 0:
        return f"{delta_s}s earlier"
    return f"{abs(delta_s)}s later"


def _sighting_gap_and_delta(
    sighting: _RecentSighting,
    *,
    start_ms: int,
    end_ms: int,
    now: float,
    window_s: int,
) -> tuple[int, int] | None:
    """Return ``(gap_ms, delta_s)`` if ``sighting`` falls within ``window_s``, else ``None``."""
    window_ms = window_s * 1000
    if (
        start_ms > 0
        and end_ms >= start_ms
        and sighting.start_ms > 0
        and sighting.end_ms >= sighting.start_ms
    ):
        gap_ms = max(0, max(start_ms, sighting.start_ms) - min(end_ms, sighting.end_ms))
        if gap_ms > window_ms:
            return None
        cur_mid = (start_ms + end_ms) // 2
        other_mid = (sighting.start_ms + sighting.end_ms) // 2
        delta_s = round((cur_mid - other_mid) / 1000.0)
        return gap_ms, delta_s
    age_s = now - sighting.recorded_at
    if age_s > window_s:
        return None
    return round(max(0.0, age_s) * 1000), round(age_s)


def _pad_xywh_1000(coord: list[float], margin: float = 0.1) -> tuple[float, float, float, float]:
    """Convert Protect 0-1000 [x, y, w, h] box to padded normalized [x1, y1, x2, y2]."""
    x, y, w, h = coord
    x1 = x / 1000.0
    y1 = y / 1000.0
    x2 = min(1.0, (x + w) / 1000.0)
    y2 = min(1.0, (y + h) / 1000.0)
    dx = (x2 - x1) * margin
    dy = (y2 - y1) * margin
    return (
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(1.0, x2 + dx),
        min(1.0, y2 + dy),
    )


def _clip_meta_coord(coord: Any) -> list[float] | None:
    if (
        not isinstance(coord, list)
        or len(coord) != 4
        or any(type(v) not in (int, float) for v in coord)
    ):
        return None
    x, y, w, h = coord
    # Allow one normalized unit of rounding at the image boundary.
    if not (-1 <= x < 1000 and -1 <= y < 1000 and 0 < w <= 1001 and 0 < h <= 1001):
        return None
    left, top = max(0.0, x), max(0.0, y)
    width = min(1000.0 - left, w + min(0.0, x))
    height = min(1000.0 - top, h + min(0.0, y))
    if width <= 0 or height <= 0:
        return None
    return [float(left), float(top), float(width), float(height)]


def extract_meta_regions(
    meta: Any, *, malformed: Counter[str] | None = None
) -> list[tuple[int, int, list[float], str | None, float]]:
    """Flatten Protect thumbnailMeta/roiMeta/personMeta/vehicleMeta into (tracker, ts, xywh, kind, conf)."""
    if not isinstance(meta, list):
        if meta is not None and malformed is not None:
            malformed["source"] += 1
        return []
    regions: list[tuple[int, int, list[float], str | None, float]] = []
    for item in meta[:256]:
        if not isinstance(item, dict):
            if malformed is not None:
                malformed["entry"] += 1
            continue
        ts = item.get("ts")
        rois = item.get("roi")
        roi_list = rois if isinstance(rois, list) else [rois]
        if type(ts) is not int:
            if malformed is not None:
                malformed["timestamp"] += min(len(roi_list), 64)
            continue
        for roi in roi_list[:64]:
            if not isinstance(roi, dict):
                if malformed is not None:
                    malformed["roi"] += 1
                continue
            raw_tracker = roi.get("trackerId", roi.get("trackerID"))
            tracker = _as_tracker_id(raw_tracker)
            if isinstance(raw_tracker, str) and re.fullmatch(r"[0-9]{1,20}", raw_tracker):
                tracker = int(raw_tracker)
            coord = _clip_meta_coord(roi.get("coord"))
            if tracker is None or coord is None:
                if malformed is not None:
                    malformed["tracker_or_coord"] += 1
                continue
            attrs = roi.get("attributes") if isinstance(roi.get("attributes"), dict) else {}
            kind = next(
                (
                    v
                    for v in (roi.get("objectType"), attrs.get("objectType"), roi.get("name"))
                    if isinstance(v, str) and v
                ),
                None,
            )
            conf = roi.get("confidence", 0.0)
            conf_f = float(conf) if type(conf) in (int, float) and math.isfinite(conf) else 0.0
            regions.append((tracker, ts, coord, kind, conf_f))
    return regions


def _meta_object_kind(source: str, kind: str | None) -> str:
    return (kind or "").strip().lower() or _DEFAULT_META_KINDS.get(source, "")


def _log_index_metadata(
    job: _QueuedJob, start_ms: int, end_ms: int, window: tuple[int, int] | None = None
) -> None:
    body = job.payload
    counts: dict[str, int] = {}
    skipped: dict[str, dict[str, int]] = {}
    thumbnails = []
    for source in _INDEX_META_SOURCES:
        malformed: Counter[str] = Counter()
        regions = extract_meta_regions(body.get(source), malformed=malformed)
        counts[source] = len(regions)
        if malformed:
            skipped[source] = dict(malformed)
        if source == "thumbnailMeta":
            thumbnails = [(tracker, ts, kind) for tracker, ts, _, kind, _ in regions[:32]]
    moments = body.get("keyMoments")
    if not isinstance(moments, list):
        moments = [body["keyMoment"]] if "keyMoment" in body else []
    LOG.debug(
        "%s metadata event=%s cam=%s ramType=%s start=%d end=%d duration_ms=%d "
        "keyMoments=%s thumbnailMeta=%s region_counts=%s skipped_malformed=%s window=%s",
        job.operation, body.get("event"), body.get("camera"), body.get("ramType"),
        start_ms, end_ms, end_ms - start_ms, moments[:32], thumbnails, counts, skipped, window,
    )


def _log_index_callback(job: _QueuedJob, payload: dict[str, Any], delivered: bool) -> None:
    LOG.debug(
        "%s callback event=%s cam=%s delivered=%s thumbnailTags=%s searchSnapshots=%s",
        job.operation, payload["eventId"], payload["cameraId"], delivered,
        [(tag["trackerID"], tag["keyMomentMs"], len(tag["tags"]))
         for tag in payload.get("thumbnailTags", ())],
        [(snap["trackerID"], tag["keyMomentMs"], len(tag["tags"]))
         for tag in payload["keyMomentsTags"] for snap in tag.get("searchSnapshots", ())],
    )


_PERSON_META_SOURCES = ("thumbnailMeta", "roiMeta", "personMeta", "faceMeta")
_FACE_REGION_MAX_DT_MS = 1500


def collect_person_boxes(
    body: dict[str, Any], start_ms: int, end_ms: int
) -> list[tuple[int, int, list[float], str]]:
    """(ts, tracker, xywh_1000, kind) for every person/face box Protect sent within the window."""
    boxes: list[tuple[int, int, list[float], str]] = []
    seen: set[tuple[int, int, str]] = set()
    for source in _PERSON_META_SOURCES:
        for tracker, ts, coord, kind, _conf in extract_meta_regions(body.get(source)):
            k = "face" if source == "faceMeta" else _meta_object_kind(source, kind)
            if k not in ("person", "face") or not (start_ms <= ts <= end_ms):
                continue
            key = (tracker, ts, k)
            if key in seen:
                continue
            seen.add(key)
            boxes.append((ts, tracker, coord, k))
    return boxes


def count_person_trackers(body: dict[str, Any], start_ms: int, end_ms: int) -> int:
    return len(
        {tracker for _ts, tracker, _c, kind in collect_person_boxes(body, start_ms, end_ms) if kind == "person"}
    )


def count_class_trackers(body: dict[str, Any], start_ms: int, end_ms: int) -> dict[str, int]:
    """Distinct tracker IDs per canonical object class within ``start_ms..end_ms``."""
    by_class: dict[str, set[int]] = {}
    for source in _INDEX_META_SOURCES:
        for tracker, ts, _coord, kind, _conf in extract_meta_regions(body.get(source)):
            if not (start_ms <= ts <= end_ms):
                continue
            k = _meta_object_kind(source, kind)
            if k in _SNAPSHOT_TYPES:
                by_class.setdefault(k, set()).add(tracker)
    return {cls: len(ids) for cls, ids in by_class.items()}


def _collect_extra_context_regions(
    body: dict[str, Any],
    frame_timestamps: Sequence[int],
    *,
    clip_start: int,
    clip_end: int,
    existing_by_class: Counter[str],
    existing_ts_by_class: dict[str, set[int]],
    max_per_class: int = _MAX_SIGHTING_EMBEDDINGS,
    max_dt_ms: int = 600,
) -> dict[int, list[tuple[tuple[float, float, float, float], str]]]:
    """Find usable multi-angle object crops on already-decoded frames for classes with few samples."""
    if not frame_timestamps:
        return {}
    sorted_frames = sorted(set(frame_timestamps))
    # Map (frame_ts, kind) -> (conf, area, region)
    candidates: dict[tuple[int, str], tuple[float, float, tuple[float, float, float, float]]] = {}
    for source in ("vehicleMeta", "personMeta", "roiMeta"):
        for _tracker, ts, coord, kind, conf in extract_meta_regions(body.get(source)):
            if not (clip_start <= ts <= clip_end):
                continue
            k = _meta_object_kind(source, kind)
            if k not in _SNAPSHOT_TYPES:
                continue
            if existing_by_class[k] >= max_per_class:
                continue
            nearest_ts = min(sorted_frames, key=lambda ft: abs(ft - ts))
            if abs(nearest_ts - ts) > max_dt_ms:
                continue
            if nearest_ts in existing_ts_by_class.get(k, set()):
                continue
            region = _pad_xywh_1000(coord, 0.1)
            if not _is_usable_context_region(region):
                continue
            area = max(0.0, region[2] - region[0]) * max(0.0, region[3] - region[1])
            key = (nearest_ts, k)
            prev = candidates.get(key)
            if prev is None or (conf, area) > (prev[0], prev[1]):
                candidates[key] = (conf, area, region)

    per_class_budget: dict[str, int] = {}
    out: dict[int, list[tuple[tuple[float, float, float, float], str]]] = {}
    for (frame_ts, k), (_conf, _area, region) in sorted(candidates.items()):
        used = per_class_budget.get(k, 0)
        if existing_by_class[k] + used >= max_per_class:
            continue
        out.setdefault(frame_ts, []).append((region, k))
        per_class_budget[k] = used + 1
    return out


def event_may_contain_people(body: dict[str, Any]) -> bool:
    """False only when Protect metadata is present and lists exclusively non-person objects."""
    kinds: set[str] = set()
    for source in (*_PERSON_META_SOURCES, "vehicleMeta"):
        for _tr, _ts, _coord, kind, _conf in extract_meta_regions(body.get(source)):
            if kind:
                kinds.add("face" if source == "faceMeta" else kind.lower())
    return not kinds or bool(kinds & {"person", "face"})


_VEHICLE_META_SOURCES = ("vehicleMeta", "thumbnailMeta", "roiMeta")


def collect_vehicle_regions(
    body: dict[str, Any], start_ms: int, end_ms: int
) -> dict[int, list[tuple[int, tuple[float, float, float, float], float]]]:
    """Vehicle boxes per timestamp: ``{ts: [(tracker, (x1, y1, x2, y2) normalized, conf)]}``.

    Every ``vehicleMeta`` ROI counts as a vehicle; ``thumbnailMeta``/``roiMeta`` ROIs only when
    their objectType is ``vehicle``. One box per (ts, tracker), keeping the most confident.
    """
    best: dict[tuple[int, int], tuple[tuple[float, float, float, float], float]] = {}
    for source in _VEHICLE_META_SOURCES:
        for tracker, ts, coord, kind, conf in extract_meta_regions(body.get(source)):
            if not start_ms <= ts <= end_ms:
                continue
            if source != "vehicleMeta" and (kind or "").lower() != "vehicle":
                continue
            x, y, w, h = coord
            box = (x / 1000.0, y / 1000.0, min(1.0, (x + w) / 1000.0), min(1.0, (y + h) / 1000.0))
            key = (ts, tracker)
            if key not in best or conf > best[key][1]:
                best[key] = (box, conf)
    out: dict[int, list[tuple[int, tuple[float, float, float, float], float]]] = {}
    for (ts, tracker), (box, conf) in sorted(best.items()):
        out.setdefault(ts, []).append((tracker, box, conf))
    return out


def event_may_contain_vehicles(body: dict[str, Any]) -> bool:
    if body.get("vehicleMeta"):
        return True
    for source in ("thumbnailMeta", "roiMeta"):
        for _tr, _ts, _coord, kind, _conf in extract_meta_regions(body.get(source)):
            if (kind or "").lower() == "vehicle":
                return True
    smart_types = body.get("smartDetectTypes")
    return isinstance(smart_types, list) and any(
        str(t).lower() in {"vehicle", "licenseplate"} for t in smart_types
    )


def select_lpr_timestamps(
    regions_by_ts: dict[int, list[tuple[int, tuple[float, float, float, float], float]]],
    max_frames: int,
) -> list[int]:
    """Pick up to ``max_frames`` timestamps, covering every vehicle tracker's best frames first."""
    per_tracker: dict[int, list[tuple[float, float, int]]] = {}
    for ts, regions in regions_by_ts.items():
        for tracker, (x1, y1, x2, y2), conf in regions:
            # Prefer confident, large (close) vehicle boxes: plates are biggest there.
            per_tracker.setdefault(tracker, []).append((conf, (x2 - x1) * (y2 - y1), ts))
    for entries in per_tracker.values():
        entries.sort(key=lambda e: (-e[0], -e[1], e[2]))
    chosen: list[int] = []
    rank = 0
    limit = max(1, max_frames)
    while len(chosen) < limit and any(rank < len(v) for v in per_tracker.values()):
        for tracker in sorted(per_tracker):
            entries = per_tracker[tracker]
            if rank < len(entries) and entries[rank][2] not in chosen and len(chosen) < limit:
                chosen.append(entries[rank][2])
        rank += 1
    return sorted(chosen)


_TRIGGER_META_SOURCES = ("thumbnailMeta", "personMeta", "vehicleMeta", "faceMeta", "roiMeta")
_DETECTION_ALIASES = {"face": "person", "licenseplate": "vehicle"}


def extract_trigger_objects(body: dict[str, Any]) -> list[str]:
    """Return sorted canonical object classes detected in this Protect event."""
    kinds: set[str] = set()
    for source in _TRIGGER_META_SOURCES:
        for _tr, _ts, _coord, kind, _conf in extract_meta_regions(body.get(source)):
            k = "person" if source == "faceMeta" else (kind or "").strip().lower()
            if k == "face":
                k = "person"
            if k in _SNAPSHOT_TYPES:
                kinds.add(k)
        if kinds and source == "thumbnailMeta":
            break
    return sorted(kinds)


def event_detection_types(body: dict[str, Any]) -> set[str]:
    """Every object class Protect reports for the event, from all metadata and smartDetectTypes.

    Unlike ``extract_trigger_objects`` (the caption focus), this never stops at the thumbnails.
    """
    kinds: set[str] = set()
    for source in _TRIGGER_META_SOURCES:
        for _tr, _ts, _coord, kind, _conf in extract_meta_regions(body.get(source)):
            kinds.add("person" if source == "faceMeta" else _meta_object_kind(source, kind))
    smart_types = body.get("smartDetectTypes")
    if isinstance(smart_types, list):
        kinds.update(str(t).strip().lower() for t in smart_types)
    return {_DETECTION_ALIASES.get(k, k) for k in kinds} & _SNAPSHOT_TYPES


def _job_camera_event(payload: dict[str, Any]) -> tuple[str, str]:
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    cam = (
        payload.get("camera")
        or payload.get("cameraId")
        or params.get("camera")
        or params.get("cameraId")
        or "?"
    )
    evt = (
        payload.get("event")
        or payload.get("eventId")
        or params.get("event")
        or params.get("eventId")
        or payload.get("smartDetectObject")
        or "?"
    )
    return str(cam), str(evt)


def _format_exc(exc: Exception) -> str:
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def face_search_regions(
    boxes: list[tuple[int, int, list[float], str]], frame_ts: int | None
) -> list[tuple[float, float, float, float]]:
    """Normalized head-and-shoulders regions around person boxes close in time to ``frame_ts``."""
    if frame_ts is None or not boxes:
        return []
    nearest: dict[tuple[int, str], tuple[int, list[float]]] = {}
    for ts, tracker, coord, kind in boxes:
        dt = abs(ts - frame_ts)
        if dt > _FACE_REGION_MAX_DT_MS:
            continue
        key = (tracker, kind)
        if key not in nearest or dt < nearest[key][0]:
            nearest[key] = (dt, coord)
    regions: list[tuple[float, float, float, float]] = []
    for (_tracker, kind), (dt, coord) in sorted(nearest.items()):
        x, y, w, h = (v / 1000.0 for v in coord)
        slack = 0.15 if dt > 500 else 0.0  # subject may have moved between box and frame
        if kind == "face":
            pad = 0.6 + slack
            region = (x - pad * w, y - pad * h, x + (1 + pad) * w, y + (1 + pad) * h)
        else:
            padx = 0.35 + slack
            region = (x - padx * w, y - (0.1 + slack) * h, x + (1 + padx) * w, y + (0.6 + slack) * h)
        x1, y1 = max(0.0, region[0]), max(0.0, region[1])
        x2, y2 = min(1.0, region[2]), min(1.0, region[3])
        if x2 - x1 > 0.01 and y2 - y1 > 0.01:
            regions.append((x1, y1, x2, y2))
    return regions[:6]


def select_vlm_timestamps(
    moments: list[int],
    clip_start: int,
    clip_end: int,
    max_frames: int,
    *,
    bracket_ms: int = 1000,
    min_gap_ms: int = 250,
) -> list[int]:
    """Choose up to max_frames chronological timestamps (ms) for VLM motion analysis.

    When Protect provides fewer keyMoments than max_frames (commonly just 1),
    bracket tightly around the anchor moment (e.g. -1.0s, 0s, +1.0s) so the VLM
    can distinguish moving vs. stationary subjects without drifting into empty
    pre/post-roll.
    """
    if not moments:
        moments = [(clip_start + clip_end) // 2]
    max_frames = max(1, max_frames)
    if max_frames == 1:
        return [moments[len(moments) // 2]]
    if len(moments) >= max_frames:
        return [
            moments[i * (len(moments) - 1) // (max_frames - 1)]
            for i in range(max_frames)
        ]

    duration = clip_end - clip_start
    if duration < min_gap_ms * 2:
        return list(moments)

    margin = min(200, duration // 10)
    safe_start = clip_start + margin
    safe_end = clip_end - margin
    if safe_end <= safe_start:
        return list(moments)

    if len(moments) == 1:
        anchor = min(max(moments[0], safe_start), safe_end)
        half = (max_frames - 1) // 2
        step = min(bracket_ms, max(min_gap_ms, (safe_end - safe_start) // max(1, max_frames - 1)))
        raw = [anchor + (i - half) * step for i in range(max_frames)]
        if raw[0] < safe_start:
            shift = safe_start - raw[0]
            raw = [min(safe_end, t + shift) for t in raw]
        elif raw[-1] > safe_end:
            shift = raw[-1] - safe_end
            raw = [max(safe_start, t - shift) for t in raw]
        closest_idx = min(range(len(raw)), key=lambda idx: abs(raw[idx] - anchor))
        raw[closest_idx] = anchor
        candidates = sorted(raw)
    else:
        candidates = sorted(min(max(t, safe_start), safe_end) for t in moments)
        while len(candidates) < max_frames:
            gaps = [
                (candidates[i + 1] - candidates[i], (candidates[i] + candidates[i + 1]) // 2)
                for i in range(len(candidates) - 1)
            ]
            best_gap, best_mid = max(gaps, key=lambda g: g[0])
            if best_gap >= bracket_ms * 2:
                candidates.append(best_mid)
                candidates.sort()
                continue
            before = candidates[0] - bracket_ms
            after = candidates[-1] + bracket_ms
            before_room = candidates[0] - safe_start
            after_room = safe_end - candidates[-1]
            if before_room >= after_room and before_room >= min_gap_ms:
                candidates.append(max(safe_start, before))
            elif after_room >= min_gap_ms:
                candidates.append(min(safe_end, after))
            elif best_gap >= min_gap_ms * 2:
                candidates.append(best_mid)
            else:
                break
            candidates.sort()

    moment_set = set(moments)
    deduped: list[int] = []
    for ts in candidates:
        if not deduped or ts - deduped[-1] >= min_gap_ms:
            deduped.append(ts)
        elif ts in moment_set and deduped[-1] not in moment_set:
            deduped[-1] = ts
    return deduped


def resolve_caption_moments(
    moments: list[int],
    thumb_regions: list[tuple[int, float]],
    start_ms: int,
    end_ms: int,
    caption_window_ms: int,
    *,
    max_drift_ms: int = 2000,
) -> tuple[list[int], tuple[int, int] | None]:
    """Choose caption anchor timestamps and optional clip window.

    Protect's frame selector for AI Port cameras frequently places its single
    ``keyMoment`` at the ``leave`` edge (3.5s+ after the subject exited frame).
    When ``thumbnailMeta`` detections exist and every Protect ``keyMoment`` is
    more than ``max_drift_ms`` away from them, re-anchor on the highest-confidence
    ``thumbnailMeta`` timestamp so VLM frames and face scans capture the active
    subject instead of an empty post-exit tail.
    """
    eff_moments = list(moments) if moments else [(start_ms + end_ms) // 2]
    valid_thumbs = [(ts, conf) for ts, conf in thumb_regions if start_ms <= ts <= end_ms]

    if valid_thumbs and len(eff_moments) == 1:
        nearest = min(abs(eff_moments[0] - ts) for ts, _ in valid_thumbs)
        if nearest > max_drift_ms:
            best_ts = max(valid_thumbs, key=lambda item: (item[1], -item[0]))[0]
            eff_moments = [best_ts]

    if end_ms - start_ms > caption_window_ms:
        anchor = eff_moments[0]
        w_start = max(start_ms, anchor - caption_window_ms // 2)
        w_end = min(end_ms, w_start + caption_window_ms)
        w_start = max(start_ms, w_end - caption_window_ms)
        if valid_thumbs and not any(w_start <= ts <= w_end for ts, _ in valid_thumbs):
            anchor = max(valid_thumbs, key=lambda item: (item[1], -item[0]))[0]
            w_start = max(start_ms, anchor - caption_window_ms // 2)
            w_end = min(end_ms, w_start + caption_window_ms)
            w_start = max(start_ms, w_end - caption_window_ms)
        window = (w_start, w_end)
        in_win = [m for m in eff_moments if w_start <= m <= w_end] or [anchor]
        return in_win, window

    return eff_moments, None


_VIDEO_EXPORT_PATH = "/internal/aiprocessors/video/export"
# A clip begins at the keyframe before the requested start, a few seconds early at most. A header
# that puts it further back than this is not a clip start we can seek by.
_MAX_EXPORT_LEAD_S = 60.0


class MediaClip(bytes):
    """A video export, with how far before the requested start its first frame is."""

    lead_s: float = 0.0


def export_lead_seconds(url: str, headers: Mapping[str, str]) -> float:
    """Seconds from an export's first frame to its requested ``start``.

    Protect begins a clip at the keyframe at or before ``start`` (positive lead) or, when the
    recording itself begins later, at the recording's first frame (negative lead). Returns 0.0,
    i.e. "the clip starts where it was asked to", when the response does not say or says something
    implausible.
    """
    actual = export_start_ms(headers)
    query = dict(parse_qsl(urlsplit(url).query))
    try:
        start, end = int(query["start"]), int(query["end"])
    except (KeyError, ValueError):
        return 0.0
    if actual is None or actual >= end:
        return 0.0
    lead = (start - actual) / 1000.0
    return lead if lead <= _MAX_EXPORT_LEAD_S else 0.0


def rewrite_export_to_mp4(url: str, window: tuple[int, int] | None = None) -> str:
    """Rewrite Protect /internal/aiprocessors/video/export format=ubv -> format=mp4 (+ optional window)."""
    parsed = urlsplit(url)
    if parsed.path != _VIDEO_EXPORT_PATH:
        return url
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    updated: list[tuple[str, str]] = []
    for k, v in pairs:
        if k == "format" and v == "ubv":
            updated.append((k, "mp4"))
        elif window is not None and k == "start":
            updated.append((k, str(window[0])))
        elif window is not None and k == "end":
            updated.append((k, str(window[1])))
        else:
            updated.append((k, v))
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(updated), parsed.fragment))


class WorkerService:
    """Executes Protect AI Key jobs (recognizeKeyFrames, on-demand summaries, reverification)."""

    def __init__(
        self,
        config: Config,
        store: DeviceStateStore,
        vision: VisionClient,
        embedder: Embedder,
        vocab: RamTagVocabulary,
        notifier: EventNotifier,
        *,
        client_ssl_context: ssl.SSLContext,
        media_fingerprint: str,
        faces: FaceRecognizer | None = None,
        enhancer: FaceEnhancer | None = None,
        stt: Transcriber | None = None,
        lpr: LicensePlateRecognizer | None = None,
        detector: YoloxDetector | CoralDetector | None = None,
        history: HistoryStore | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.vision = vision
        self.embedder = embedder
        self.vocab = vocab
        self.notifier = notifier
        self.client_ssl_context = client_ssl_context
        self.media_fingerprint = media_fingerprint
        self.faces = faces
        self.enhancer = enhancer
        self.stt = stt
        self.lpr = lpr
        self.detector = detector
        self.wait_for_live_detection: Callable[[], Awaitable[None]] | None = None
        self.camera_name_lookup: Callable[[str], str] | None = None
        self.history = history
        self.wildlife = WildlifeClassifier(embedder, vocab)

        # Live jobs (recognizeKeyFrames, describeImage, on_demand, reverify) and retroactive
        # indexImages jobs use separate bounded queues: a retroactive burst can never take a
        # live slot, and workers only drain the retroactive queue while the live queue is empty.
        self._queue = _LiveJobQueue(maxsize=config.max_queue_size)
        self._active_captions = 0
        self._retro_queue: asyncio.Queue[_QueuedJob] = asyncio.Queue(
            maxsize=max(1, int(config.embeddings.retroactive_max_queued))
        )
        self._work_ready = asyncio.Event()
        self._live_queue_empty = asyncio.Event()
        self._live_queue_empty.set()
        self._retro_embed_batch = _MACOS_RETRO_EMBED_BATCH if sys.platform == "darwin" else None
        # At most one retroactive job runs at a time so the remaining workers stay free for
        # live events (worker_count >= 2).
        self._retro_concurrency = 1
        self.live_active = 0
        self.retro_active = 0
        self.retro_completed = 0
        self.retro_failed = 0
        self.retro_images_indexed = 0
        self.retro_images_skipped = 0
        self._seq = itertools.count()
        self._tasks: list[asyncio.Task[None]] = []
        self._session: aiohttp.ClientSession | None = None
        self._vlm_gate = _VlmGate(config.vision.max_concurrency)
        self._verify_vectors: dict[str, list[float]] | None = None
        self._export_retry_delays: tuple[float, ...] = (0.0, 3.0, 6.0)

        self.active = 0
        self.completed = 0
        self.failed = 0
        # Caption jobs only: a streak and its cause, so a status reader can tell one bad
        # job from a broken caption pipeline (other job types don't mask or fake it).
        self.caption_consecutive_failed = 0
        self.caption_last_error: str | None = None
        self.caption_last_error_at: int | None = None
        self.caption_last_success_at: int | None = None
        self._op_counts: Counter[str] = Counter()  # queued + active jobs per operation
        self.enhance_completed = 0
        self.enhance_failed = 0
        self._queued_by_category: dict[str, int] = {"ram": 0, "stt": 0}
        self._active_by_category: dict[str, int] = {"ram": 0, "stt": 0}
        self.stt_completed = 0
        self.stt_failed = 0
        self.stt_segments = 0
        self.stt_empty = 0
        self.lpr_events = 0
        self.lpr_plates = 0
        self.lpr_uploads = 0
        self.caption_count = 0
        self.caption_total_ms = 0
        self.last_caption_ms = 0
        self._captions_skipped: Counter[str] = Counter({"camera": 0, "object_type": 0})
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=100)
        self.recent_activity: deque[dict[str, Any]] = deque(maxlen=ACTIVITY_MAX_ITEMS)
        self._recent_sightings: deque[_RecentSighting] = deque(maxlen=96)
        self._episode_seq = itertools.count(1)
        self._event_identities: OrderedDict[str, list[Identity]] = OrderedDict()

    def _lookup_camera_config(self, camera_id: str) -> Any:
        cam = self.config.cameras.get(camera_id)
        if cam is not None:
            return cam
        norm = normalize_camera_id(camera_id)
        for key, entry in self.config.cameras.items():
            if normalize_camera_id(key) == norm:
                return entry
        return None

    def _camera_label(self, camera_id: str) -> str:
        cam = self._lookup_camera_config(camera_id)
        if cam and cam.name:
            return cam.name
        if self.camera_name_lookup is not None:
            name = self.camera_name_lookup(camera_id)
            if name:
                return name
        return camera_id

    async def record_activity(
        self, entry: dict[str, Any], *, thumb_jpeg: bytes | None = None, worker_event: bool = False
    ) -> dict[str, Any]:
        item = dict(entry)
        cam_id = str(item.get("cameraId") or "")
        if cam_id and not item.get("cameraName"):
            item["cameraName"] = self._camera_label(cam_id)
        item = append_activity(self.recent_activity, item, thumb_jpeg=thumb_jpeg)
        if self.history is not None:
            await self.history.record_async(dict(item), worker_event=worker_event)
        return item

    @staticmethod
    def _pick_activity_thumb(
        face_result: FaceEventResult | None,
        plate_result: PlateEventResult | None,
    ) -> bytes | None:
        if face_result is not None and face_result.faces:
            matched = [f for f in face_result.faces if f.match is not None]
            best = max(
                matched or face_result.faces,
                key=lambda f: f.match.similarity if f.match is not None else f.quality_score,
            )
            try:
                return best.crop_jpeg(max_side=128)
            except Exception:
                pass
        if plate_result is not None and plate_result.plates:
            best_plate = plate_result.best
            if best_plate is not None and best_plate.crop_jpeg:
                return best_plate.crop_jpeg
        return None

    def _camera_hint(self, camera_id: str) -> str:
        cam = self._lookup_camera_config(camera_id)
        if not cam:
            return ""
        if cam.hint:
            prefix = f"Camera layout ({cam.name}): " if cam.name else "Camera layout: "
            text = cam.hint.rstrip(".")
            return f"{prefix}{text}."
        if cam.name:
            return f"Camera: {cam.name}."
        return ""

    def _prune_recent_sightings(self, now: float, window_s: int) -> None:
        max_age_s = max(float(window_s) * 4.0, 600.0)
        while self._recent_sightings and (now - self._recent_sightings[0].recorded_at) > max_age_s:
            self._recent_sightings.popleft()

    def _match_cross_camera_sightings(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        queries: list[tuple[str | None, list[float]]],
        trigger_objects: Sequence[str] | None = None,
    ) -> tuple[list[_MatchedSighting], dict[str | None, int]]:
        """Find relevant recent sightings on other cameras, expanding linked multi-camera episodes.

        Returns ``(selected_chronological_matches, matched_episode_by_class)``.
        """
        window_s = self.config.vision.cross_camera_context_seconds
        if window_s <= 0 or not self._recent_sightings:
            return [], {}

        now = time.monotonic()
        self._prune_recent_sightings(now, window_s)
        if not self._recent_sightings:
            return [], {}

        q_by_class: dict[str | None, list[list[float]]] = {}
        for q_cls, q_vec in queries:
            norm = q_cls.lower() if q_cls else None
            if q_vec:
                q_by_class.setdefault(norm, []).append(q_vec)
        active_classes: set[str] = {c for c in q_by_class if c}
        if trigger_objects:
            active_classes.update(
                str(c).strip().lower() for c in trigger_objects if str(c).strip()
            )
        clip_mode = self.config.embeddings.enabled and self.config.embeddings.backend.lower() == "clip"
        if not q_by_class and (clip_mode or not active_classes):
            return [], {}

        min_sim = self.config.vision.cross_camera_min_similarity
        relaxed_sim = min(min_sim, self.config.vision.cross_camera_relaxed_similarity)
        max_sightings = max(1, int(self.config.vision.cross_camera_max_sightings))
        bridge_window_ms = min(window_s, 60) * 1000

        direct_matches: list[_MatchedSighting] = []
        best_rejected: tuple[float, _RecentSighting, int] | None = None

        for sighting in self._recent_sightings:
            if sighting.camera_id == camera_id or not sighting.description:
                continue
            timing = _sighting_gap_and_delta(
                sighting, start_ms=start_ms, end_ms=end_ms, now=now, window_s=window_s
            )
            if timing is None:
                continue
            gap_ms, delta_s = timing
            s_cls = sighting.object_class.lower() if sighting.object_class else None
            source_class = s_cls or sighting.full_frame_subject
            s_vecs = sighting.all_embeddings()

            best_sim = -1.0
            matched_cls: str | None = s_cls
            has_same_class_vecs = False
            for q_cls, q_vecs in q_by_class.items():
                if q_cls and source_class and q_cls != source_class:
                    continue
                if q_cls and s_cls and q_cls == s_cls and s_vecs:
                    has_same_class_vecs = True
                sim = _max_embedding_similarity(q_vecs, s_vecs)
                if sim > best_sim:
                    best_sim = sim
                    matched_cls = s_cls or q_cls

            if best_sim >= min_sim:
                direct_matches.append(
                    _MatchedSighting(sighting, best_sim, "strong", matched_cls, delta_s)
                )
            elif (
                s_cls is not None
                and s_cls in active_classes
                and has_same_class_vecs
                and relaxed_sim < min_sim
                and best_sim >= relaxed_sim
            ):
                direct_matches.append(
                    _MatchedSighting(sighting, best_sim, "cross_view", s_cls, delta_s)
                )
            elif not clip_mode and s_cls is not None and s_cls in active_classes:
                direct_matches.append(
                    _MatchedSighting(sighting, 0.0, "temporal", s_cls, delta_s)
                )
            elif (
                gap_ms <= bridge_window_ms
                and _sighting_is_delivery(sighting.description, sighting.tags, sighting.attributes)
                and (
                    ("package" in active_classes and s_cls in {"vehicle", "person"})
                    or ("vehicle" in active_classes and s_cls == "package")
                    or (
                        "person" in active_classes
                        and s_cls == "package"
                        and "person" in sighting.event_classes
                    )
                )
            ):
                direct_matches.append(
                    _MatchedSighting(
                        sighting, max(0.0, best_sim), "bridge", s_cls or "package", delta_s
                    )
                )
            elif has_same_class_vecs and best_sim >= 0.0:
                if best_rejected is None or best_sim > best_rejected[0]:
                    best_rejected = (best_sim, sighting, delta_s)

        if not direct_matches:
            if best_rejected is not None:
                rej_sim, rej_sighting, rej_delta = best_rejected
                LOG.debug(
                    "Cross-camera context skipped for cam=%s: closest same-class candidate cam=%s "
                    "(%s, sim=%.3f < relaxed=%.2f/strong=%.2f)",
                    camera_id,
                    rej_sighting.camera_id,
                    _format_rel_time(rej_delta),
                    rej_sim,
                    relaxed_sim,
                    min_sim,
                )
            return [], {}

        # Track episode linkage per class (only join an existing episode on strong visual,
        # delivery-bridge, or non-CLIP temporal matches so weak cross-view overlaps never merge
        # unrelated subjects; read-only episode expansion still surfaces prior hops in the prompt).
        tier_rank = {"strong": 4, "episode": 3, "cross_view": 2, "bridge": 2, "temporal": 1}
        episode_choice: dict[str | None, tuple[int, float, int, int]] = {}
        matched_episodes: set[int] = set()
        for m in direct_matches:
            ep = m.sighting.episode_id
            if ep <= 0:
                continue
            matched_episodes.add(ep)
            if m.tier == "cross_view":
                continue
            rank_key = (tier_rank[m.tier], m.similarity, -abs(m.delta_s))
            prev = episode_choice.get(m.matched_class)
            if prev is None or rank_key > prev[:3]:
                episode_choice[m.matched_class] = (*rank_key, ep)
        matched_episodes_by_class: dict[str | None, int] = {
            cls: item[3] for cls, item in episode_choice.items()
        }

        # Expand matched episodes so multi-camera chains (e.g. Gate -> Front Yard -> Garage)
        # carry earlier sightings chronologically even when the newest camera only matched the latest hop.
        all_matches = list(direct_matches)
        seen_ids = {id(m.sighting) for m in direct_matches}
        has_bridge = any(m.tier == "bridge" for m in direct_matches)
        if matched_episodes:
            for sighting in self._recent_sightings:
                if (
                    id(sighting) in seen_ids
                    or sighting.camera_id == camera_id
                    or not sighting.description
                    or sighting.episode_id not in matched_episodes
                ):
                    continue
                if active_classes and not has_bridge:
                    s_cls = sighting.object_class.lower() if sighting.object_class else None
                    if (
                        s_cls is not None
                        and s_cls not in active_classes
                        and not (sighting.event_classes & active_classes)
                        and not (
                            "package" in active_classes
                            and _sighting_is_delivery(
                                sighting.description, sighting.tags, sighting.attributes
                            )
                        )
                    ):
                        continue
                timing = _sighting_gap_and_delta(
                    sighting, start_ms=start_ms, end_ms=end_ms, now=now, window_s=window_s
                )
                if timing is None:
                    continue
                _gap_ms, delta_s = timing
                all_matches.append(
                    _MatchedSighting(sighting, 0.0, "episode", sighting.object_class, delta_s)
                )

        # Deduplicate per camera (keep best-ranked sighting for each other camera).
        by_camera: dict[str, _MatchedSighting] = {}
        for m in all_matches:
            cur = by_camera.get(m.sighting.camera_id)
            m_key = (tier_rank[m.tier], m.similarity, -abs(m.delta_s))
            if cur is None or m_key > (tier_rank[cur.tier], cur.similarity, -abs(cur.delta_s)):
                by_camera[m.sighting.camera_id] = m

        ranked = sorted(
            by_camera.values(),
            key=lambda m: (tier_rank[m.tier], m.similarity, -abs(m.delta_s)),
            reverse=True,
        )
        # Cover every matched object class first, then fill up to max_sightings by rank.
        selected: list[_MatchedSighting] = []
        covered_classes: set[str | None] = set()
        for m in ranked:
            if len(selected) >= max_sightings:
                break
            if m.matched_class not in covered_classes:
                selected.append(m)
                covered_classes.add(m.matched_class)
        for m in ranked:
            if len(selected) >= max_sightings:
                break
            if m not in selected:
                selected.append(m)

        # Present selected sightings chronologically (earliest to latest).
        selected.sort(
            key=lambda m: (
                m.sighting.start_ms if m.sighting.start_ms > 0 else 0,
                m.sighting.recorded_at,
            )
        )
        return selected, matched_episodes_by_class

    def _format_cross_camera_context(
        self, camera_id: str, selected: Sequence[_MatchedSighting]
    ) -> str:
        if not selected:
            return ""
        summary_log = [
            f"{m.sighting.camera_id}({m.tier},sim={m.similarity:.3f},{_format_rel_time(m.delta_s)})"
            for m in selected
        ]
        LOG.info("Cross-camera context match for cam=%s: %s", camera_id, ", ".join(summary_log))
        entries = "; ".join(
            f"{m.sighting.camera_label} ({_format_rel_time(m.delta_s)}): {_sighting_hint_details(m.sighting, self.vocab)}"
            for m in selected
        )
        prefix = "Related sighting on " if len(selected) == 1 else "Related sightings (chronological): "
        return f"{prefix}{entries} — use appearance details only when visually consistent with these frames."

    def _find_cross_camera_context(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        queries: list[tuple[str | None, list[float]]],
        trigger_objects: Sequence[str] | None = None,
    ) -> str:
        selected, _episodes = self._match_cross_camera_sightings(
            camera_id=camera_id,
            start_ms=start_ms,
            end_ms=end_ms,
            queries=queries,
            trigger_objects=trigger_objects,
        )
        return self._format_cross_camera_context(camera_id, selected)

    def _build_context_hint_with_episodes(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        queries: list[tuple[str | None, list[float]]],
        trigger_objects: Sequence[str] | None = None,
    ) -> tuple[str, dict[str | None, int]]:
        selected, episodes = self._match_cross_camera_sightings(
            camera_id=camera_id,
            start_ms=start_ms,
            end_ms=end_ms,
            queries=queries,
            trigger_objects=trigger_objects,
        )
        parts = [
            self._camera_hint(camera_id),
            self._format_cross_camera_context(camera_id, selected),
        ]
        return " ".join(p for p in parts if p), episodes

    def _build_context_hint(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        queries: list[tuple[str | None, list[float]]],
        trigger_objects: Sequence[str] | None = None,
    ) -> str:
        hint, _episodes = self._build_context_hint_with_episodes(
            camera_id=camera_id,
            start_ms=start_ms,
            end_ms=end_ms,
            queries=queries,
            trigger_objects=trigger_objects,
        )
        return hint

    def _record_sightings(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        description: str,
        queries: list[tuple[str | None, list[float]]],
        tags: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
        identities: tuple[str, ...] = (),
        event_id: str = "",
        episode_ids: dict[str | None, int] | None = None,
        linked_identities: Sequence[_LinkedIdentity] = (),
        redact_vehicle_names: Sequence[str] = (),
        face_inside_vehicle: bool = False,
        person_count: int = 0,
        class_trackers: dict[str, int] | None = None,
        trigger_objects: Sequence[str] | None = None,
        subjects: Sequence[str] | None = None,
        animals: Sequence[str] | None = None,
        vehicle_interaction: str | None = None,
    ) -> None:
        if not self.config.vision.allows_camera(camera_id):
            return
        # Keep stored descriptions for matching heuristics and redact verified names and plates.
        # Prompt appearance hints and verified identity propagation use separate structured fields.
        raw_desc = description.strip()
        vehicle_names = [
            *redact_vehicle_names,
            *(li.identity.name for li in linked_identities if li.identity.kind == "vehicle"),
            *(li.identity.plate for li in linked_identities if li.identity.kind == "vehicle" and li.identity.plate),
            *self.config.vehicles.values(),
            *self.config.vehicles.keys(),
        ]
        person_names = [
            *identities,
            *(li.identity.name for li in linked_identities if li.identity.kind == "person"),
        ]
        # Redact full vehicle nicknames first (e.g. "Alice's white sedan" -> "a vehicle") before
        # person-name redaction so possessive vehicle nicknames don't become "a person white sedan".
        desc = redact_names(raw_desc, vehicle_names, replacement="a vehicle")
        desc = redact_names(self._redact_names(desc), person_names, replacement="a person")
        if (
            not desc
            or _is_empty_description(desc, subjects=subjects)
            or self.config.vision.cross_camera_context_seconds <= 0
        ):
            return

        # Group multi-view CLIP vectors per object class, preserving chronological order.
        grouped: dict[str | None, list[list[float]]] = {}
        for obj_class, vec in queries:
            norm_class = obj_class.lower() if obj_class else None
            grouped.setdefault(norm_class, []).append(vec)
        clip_mode = self.config.embeddings.enabled and self.config.embeddings.backend.lower() == "clip"
        if not grouped and not clip_mode and trigger_objects:
            for obj_class in trigger_objects:
                norm_class = str(obj_class).strip().lower()
                if norm_class in _SNAPSHOT_TYPES:
                    grouped.setdefault(norm_class, [])
        if not grouped:
            return

        now = time.monotonic()
        label = self._camera_label(camera_id)
        distinct_classes = {c for c in grouped if c}
        multi_class = len(distinct_classes) > 1
        norm_tags = tuple(str(t).strip().lower() for t in (tags or ()) if str(t).strip())
        identity_pattern = compile_names_pattern(_fold_accents(n) for n in (*vehicle_names, *person_names) if n)
        norm_attrs = {}
        for key, raw in (attributes or {}).items():
            if not isinstance(raw, str) or not (value := raw.strip()):
                continue
            # Some visual labels are also names (e.g. Rose). Remove private identifiers
            # before sharing appearance. The carrier field is used only for matching.
            if key == "carrier":
                norm_attrs[key] = value
                continue
            items = value.split(",") if key in ("clothing", "accessories") else [value]
            public_items = []
            for item in items:
                normalized = unicodedata.normalize("NFC", " ".join(item.split()))
                folded = _fold_accents(normalized)
                if identity_pattern and identity_pattern.search(folded):
                    continue
                if any(self._redact_names(form) != form for form in {normalized, folded}):
                    continue
                public_items.append(normalized)
            if public_items:
                norm_attrs[str(key)] = ", ".join(public_items)
        localized = bool(self.config.vision.localized_description_language)

        def mentions_class(object_class: str) -> bool:
            if not localized:
                return _description_mentions_class(desc, tags, attributes, object_class, subjects=subjects)
            if subjects is not None:
                return object_class in subjects
            # Localized prose can't be matched against English class words (French "car" = because).
            return _description_mentions_class("", tags, attributes, object_class)

        person_mentioned = mentions_class("person")
        event_classes_set = {c for c in distinct_classes if mentions_class(c)}
        if person_mentioned:
            event_classes_set.add("person")
        if not event_classes_set:
            event_classes_set.update(distinct_classes)
        event_classes = frozenset(event_classes_set)

        # Share a single fallback episode across classes of this event when no class matched
        # an existing episode; if a single episode matched anywhere in the event, reuse it.
        ep_map = episode_ids or {}
        distinct_matched_eps = {ep for ep in ep_map.values() if ep > 0}
        shared_ep = (
            next(iter(distinct_matched_eps))
            if len(distinct_matched_eps) == 1
            else next(self._episode_seq)
        )

        # Share a species only when the reconciled event identifies one known species.
        species = animals[0] if animals and len(animals) == 1 and animals[0] in WILDLIFE_SPECIES else ""
        full_frame_subject = subjects[0] if subjects and len(subjects) == 1 else None
        if subjects is None and species:
            full_frame_subject = "animal"
        tracker_counts = class_trackers or {}
        added = 0
        for norm_class, raw_vecs in grouped.items():
            if norm_class and not mentions_class(norm_class):
                # In mixed-class events (e.g. vehicle + distant person), never attach a
                # vehicle-only caption to the person class; also guard single-class events
                # whose caption clearly describes a different object class instead.
                other_mentioned = any(
                    other != norm_class and mentions_class(other) for other in SUBJECT_TYPES
                )
                if multi_class or other_mentioned:
                    continue

            diverse = _select_diverse_embeddings(raw_vecs)
            primary_vec = diverse[0] if diverse else []
            extra_vecs = tuple(diverse[1:]) if len(diverse) > 1 else ()
            ep_id = ep_map.get(norm_class) or shared_ep
            source_class = norm_class or full_frame_subject
            cls_tracker_count = tracker_counts.get(source_class, 0) if source_class else 0

            # Attach verified linked identities cleanly per class:
            # - person sightings keep person identities
            # - companion sightings (vehicle/animal/package) keep vehicle identities (on vehicle)
            #   and single-person co-present/chained person identities when unambiguous;
            #   for vehicles, require occupant/interaction evidence so pedestrians walking past
            #   a parked car are never attached as its driver.
            sighting_links: list[_LinkedIdentity] = []
            for linked in linked_identities:
                ident = linked.identity
                if ident.kind == "vehicle":
                    if norm_class == "vehicle" and cls_tracker_count <= 1:
                        sighting_links.append(linked)
                elif ident.kind == "person":
                    if norm_class == "person":
                        sighting_links.append(linked)
                    elif (
                        norm_class in _SNAPSHOT_TYPES
                        and cls_tracker_count <= 1
                        and person_count <= 1
                    ):
                        if ident.via_class == norm_class:
                            sighting_links.append(linked)
                        elif person_mentioned and (
                            norm_class != "vehicle"
                            or _is_plausible_vehicle_person_link(
                                desc,
                                face_inside_vehicle=face_inside_vehicle,
                                vehicle_interaction=vehicle_interaction,
                            )
                        ):
                            sighting_links.append(linked)

            self._recent_sightings.append(
                _RecentSighting(
                    recorded_at=now,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    camera_id=camera_id,
                    camera_label=label,
                    object_class=norm_class,
                    description=desc,
                    embedding=primary_vec,
                    identities=identities if norm_class == "person" else (),
                    extra_embeddings=extra_vecs,
                    event_id=event_id,
                    episode_id=ep_id,
                    event_classes=event_classes,
                    tags=norm_tags,
                    attributes=norm_attrs,
                    linked_identities=tuple(sighting_links),
                    person_count=person_count,
                    class_tracker_count=cls_tracker_count,
                    animal_species=species if source_class == "animal" else "",
                    full_frame_subject=full_frame_subject if norm_class is None else None,
                )
            )
            added += 1
            if added >= 4:
                break

    # ------------------------------------------------------------------ faces / identities

    @property
    def lpr_active(self) -> bool:
        return self.lpr is not None and bool(self.config.lpr.enabled)

    async def _scan_plates(
        self,
        body: dict[str, Any],
        frame_cache: dict[int, bytes],
        mp4_bytes: bytes,
        *,
        clip_start: int,
        clip_end: int,
        fallback_ts: list[int],
    ) -> PlateEventResult | None:
        """Run local LPR over the best vehicle frames of an AI Key event (None when not applicable)."""
        if not self.lpr_active or not event_may_contain_vehicles(body):
            return None
        assert self.lpr is not None
        regions_by_ts = collect_vehicle_regions(body, clip_start, clip_end)
        max_frames = max(1, int(self.config.lpr.max_frames))
        if regions_by_ts:
            timestamps = select_lpr_timestamps(regions_by_ts, max_frames)
        else:
            timestamps = [ts for ts in fallback_ts if clip_start <= ts <= clip_end][:max_frames]
        frames: list[tuple[int | None, bytes, list[tuple[int, tuple[float, float, float, float]]]]] = []
        try:
            for ts in timestamps:
                # Plates need pixels: decode LPR frames at up to 2560px instead of the 1280px
                # caption frames (face recognition already keeps frame_cache at native size).
                if ts in frame_cache and self.faces_active:
                    data = frame_cache[ts]
                else:
                    data = await self._extract_frame(
                        mp4_bytes, (ts - clip_start) / 1000.0, max_side=2560
                    )
                regions = [(tracker, box) for tracker, box, _conf in regions_by_ts.get(ts, [])]
                frames.append((ts, data, regions))
            if not frames:
                return None
            result = await self.lpr.analyze_frames(frames)
        except Exception as exc:
            self.lpr.last_error = f"{type(exc).__name__}: {exc}"
            LOG.warning("License plate recognition failed (event=%s): %s", body.get("event"), exc)
            return None
        self.lpr_events += 1
        self.lpr_plates += len(result.plates)
        return result

    def _plate_identities(self, result: PlateEventResult | None) -> list[Identity]:
        if result is None:
            return []
        out: list[Identity] = []
        for plate in result.plates:
            label = self.config.vehicles.get(plate.text) or plate.text
            out.append(
                Identity(label, "lpr", similarity=plate.confidence, kind="vehicle", plate=plate.text)
            )
        return out

    @property
    def faces_active(self) -> bool:
        return self.faces is not None and self.faces.ready

    def _redact_names(self, text: str) -> str:
        if not self.faces_active or not text:
            return text
        assert self.faces is not None
        return self.faces.gallery.redact_names(text)

    def _sanitize_vlm_names(self, result: VisionResult, allowed: set[str]) -> VisionResult:
        """Strip any gallery name the VLM used that was not explicitly provided for this event."""
        if not self.faces_active:
            return result
        assert self.faces is not None
        gallery = self.faces.gallery
        # A provided identity like "<Name>'s Car" legitimately contains a gallery name.
        allowed = set(allowed).union(*(gallery.mentioned_names(a) for a in allowed))
        stray = gallery.mentioned_names(result.description) - allowed
        if stray:
            LOG.warning("VLM used unverified name(s) %s; redacting", sorted(stray))
            result.description = redact_names(result.description, stray, replacement="a person")
        known_lower = {n.lower() for n in gallery.names} | {n.lower() for n in allowed}
        result.tags = [t for t in result.tags if t.lower() not in known_lower]
        return result

    async def _scan_faces(
        self,
        body: dict[str, Any],
        frame_cache: dict[int, bytes],
        *,
        clip_start: int,
        clip_end: int,
        priority_ts: list[int],
    ) -> FaceEventResult | None:
        """Run local face recognition over the highest-value full-resolution frames."""
        if not self.faces_active or not frame_cache or not event_may_contain_people(body):
            return None
        assert self.faces is not None
        boxes = collect_person_boxes(body, clip_start, clip_end)
        ordered: list[int] = []
        for ts in [*priority_ts, *sorted(frame_cache)]:
            if ts in frame_cache and ts not in ordered:
                ordered.append(ts)
        frames = [
            (ts, frame_cache[ts], face_search_regions(boxes, ts))
            for ts in ordered[: max(1, self.config.faces.max_frames)]
        ]
        try:
            return await self.faces.analyze_frames(frames)
        except Exception as exc:
            self.faces.last_error = str(exc)
            LOG.warning("Face recognition failed (event=%s): %s", body.get("event"), exc)
            return None

    def _native_face_wanted(self, body: dict[str, Any]) -> bool:
        if not self.faces_active or not self.config.faces.native_protect:
            return False
        return bool(
            body.get("ramType") == "videoWithRecognition"
            or body.get("personMeta")
            or body.get("faceMeta")
        )

    def _build_native_face_part(
        self,
        body: dict[str, Any],
        face_result: FaceEventResult | None,
        *,
        camera_id: str,
        event_id: str,
        clip_start: int,
        clip_end: int,
    ) -> tuple[dict[str, Any], list[tuple[str, bytes]]] | None:
        """``faceInferenceSchema`` part for this event, or None when no quality face was seen."""
        if face_result is None or not face_result.faces or not self._native_face_wanted(body):
            return None
        started = time.monotonic()
        try:
            person_boxes = [
                (ts, tracker, coord)
                for ts, tracker, coord, kind in collect_person_boxes(body, clip_start, clip_end)
                if kind == "person"
            ]
            event_faces = deduplicate_event_faces(face_result.faces, person_boxes=person_boxes)
            if not event_faces:
                return None
            pre_ms = round((time.monotonic() - started) * 1000)
            payload, images = build_face_inference_payload(
                camera_id,
                event_id,
                event_faces,
                infer_ms=face_result.elapsed_ms,
                pre_process_ms=pre_ms,
            )
        except Exception as exc:  # never let face publishing break captions
            LOG.warning("Native face payload failed (event=%s): %s", event_id, exc)
            return None
        LOG.info(
            "Native Protect faces event=%s cam=%s: %d face track(s) %s",
            event_id,
            camera_id,
            len(event_faces),
            [
                f"{f.tracker_id}->person:{f.linked_person_tracker_id}" for f in event_faces
            ],
        )
        return payload, images

    async def _scan_faces_images(self, images: list[bytes]) -> FaceEventResult | None:
        if not self.faces_active or not images:
            return None
        assert self.faces is not None
        try:
            return await self.faces.analyze_frames([(None, img, []) for img in images[:2]])
        except Exception as exc:
            self.faces.last_error = str(exc)
            LOG.warning("Face recognition failed: %s", exc)
            return None

    async def _scan_faces_for_vehicle_propagation(
        self,
        body: dict[str, Any],
        frame_cache: dict[int, bytes],
        *,
        clip_start: int,
        clip_end: int,
        priority_ts: list[int],
    ) -> FaceEventResult | None:
        """Scan decoded vehicle frames for a driver face before inheriting a person identity."""
        if not self.faces_active or not frame_cache:
            return None
        assert self.faces is not None
        veh_by_ts = collect_vehicle_regions(body, clip_start, clip_end)
        ordered: list[int] = []
        for ts in [*priority_ts, *sorted(frame_cache)]:
            if ts in frame_cache and ts not in ordered:
                ordered.append(ts)
        frames: list[tuple[int | None, bytes, list[tuple[float, float, float, float]]]] = []
        for ts in ordered[: max(1, min(3, self.config.faces.max_frames))]:
            regions: list[tuple[float, float, float, float]] = []
            nearest_ts = min(veh_by_ts, key=lambda vt: abs(vt - ts), default=None)
            if nearest_ts is not None and abs(nearest_ts - ts) <= _FACE_REGION_MAX_DT_MS:
                regions = [box for _tr, box, _conf in veh_by_ts[nearest_ts][:4]]
            frames.append((ts, frame_cache[ts], regions))
        try:
            return await self.faces.analyze_frames(frames)
        except Exception as exc:
            self.faces.last_error = str(exc)
            LOG.warning("Vehicle face check failed (event=%s): %s", body.get("event"), exc)
            return None

    def _origin_within_window(
        self,
        sighting: _RecentSighting,
        *,
        start_ms: int,
        end_ms: int,
        now: float,
        window_s: int,
        linked: _LinkedIdentity | None = None,
    ) -> tuple[bool, int, float, int]:
        """Verify the originating direct recognition is still within ``window_s``.

        Returns ``(ok, origin_ms, origin_recorded_at, seconds_ago)``.
        """
        window_ms = window_s * 1000
        if linked is not None:
            origin_ms = linked.origin_ms or sighting.end_ms or sighting.start_ms
            origin_rec = linked.origin_recorded_at or sighting.recorded_at
            is_direct = linked.direct or linked.origin_ms == 0
        else:
            origin_ms = sighting.end_ms or sighting.start_ms
            origin_rec = sighting.recorded_at
            is_direct = True
        if start_ms > 0 and origin_ms > 0:
            eff_end = end_ms if end_ms >= start_ms else start_ms
            if is_direct and sighting.start_ms > 0 and sighting.end_ms >= sighting.start_ms:
                gap_ms = max(0, max(start_ms, sighting.start_ms) - min(eff_end, sighting.end_ms))
                if gap_ms > window_ms:
                    return False, origin_ms, origin_rec, 0
                cur_mid = (start_ms + eff_end) // 2
                other_mid = (sighting.start_ms + sighting.end_ms) // 2
                return True, origin_ms, origin_rec, round((cur_mid - other_mid) / 1000.0)
            gap_ms = max(0, max(start_ms, origin_ms) - min(eff_end, origin_ms))
            if gap_ms > window_ms:
                return False, origin_ms, origin_rec, 0
            cur_mid = (start_ms + eff_end) // 2
            return True, origin_ms, origin_rec, round((cur_mid - origin_ms) / 1000.0)
        age_s = now - origin_rec
        if age_s > window_s:
            return False, origin_ms, origin_rec, 0
        return True, origin_ms, origin_rec, round(age_s)

    def _episode_has_conflicting_direct_identity(
        self, episode_id: int, direct_identities: Sequence[Identity]
    ) -> bool:
        if episode_id <= 0 or not direct_identities:
            return False
        for sighting in self._recent_sightings:
            if sighting.episode_id != episode_id:
                continue
            for ident in direct_identities:
                for li in sighting.linked_identities:
                    if li.direct and li.kind == ident.kind and li.name.lower() != ident.name.lower():
                        return True
        return False

    def _find_identity_propagation_with_origin(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        queries: list[tuple[str | None, list[float]]],
        person_trackers: int,
        face_result: FaceEventResult | None,
        class_trackers: dict[str, int] | None = None,
    ) -> tuple[Identity, int, float] | None:
        """Inherit a person identity recognized on another camera, under strict guards.

        Two pathways (both blocked whenever a confident local face or unknown quality face
        is present, or more than one person is tracked in the receiving event):

        1. Direct ``person -> person`` multi-view CLIP matching (strict
           ``propagation_min_similarity`` and ``propagation_min_margin``).
        2. Companion-object / episode continuity (e.g. a person directly recognized inside a
           vehicle or alongside an animal/package carried to another camera tracking the same
           single companion object within ``propagation_seconds`` of the original recognition).
        """
        cfg = self.config.faces
        if not cfg.propagate or cfg.propagation_seconds <= 0:
            return None
        if person_trackers > 1:
            return None
        if face_result is not None and (face_result.matches or face_result.unknown_quality_faces):
            return None

        now = time.monotonic()

        # Pathway 1: direct person -> person multi-view CLIP match
        person_vecs = [vec for cls, vec in queries if cls and cls.lower() == "person" and vec]
        if person_trackers == 1 and person_vecs:
            scored: list[tuple[float, _RecentSighting]] = []
            for sighting in self._recent_sightings:
                if sighting.camera_id == camera_id or sighting.object_class != "person":
                    continue
                if (
                    _sighting_gap_and_delta(
                        sighting,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        now=now,
                        window_s=cfg.propagation_seconds,
                    )
                    is None
                ):
                    continue
                sim = _max_embedding_similarity(person_vecs, sighting.all_embeddings())
                if sim >= 0.0:
                    scored.append((sim, sighting))
            if scored:
                scored.sort(key=lambda item: -item[0])
                best_sim, best = scored[0]
                if len(best.identities) == 1 and best_sim >= cfg.propagation_min_similarity:
                    runner_sim = max(
                        (sim for sim, s in scored[1:] if s.identities != best.identities),
                        default=-1.0,
                    )
                    if best_sim - runner_sim >= cfg.propagation_min_margin:
                        ok, origin_ms, origin_rec, seconds_ago = self._origin_within_window(
                            best,
                            start_ms=start_ms,
                            end_ms=end_ms,
                            now=now,
                            window_s=cfg.propagation_seconds,
                        )
                        if ok:
                            LOG.info(
                                "Propagated identity %s to cam=%s from cam=%s (CLIP sim=%.3f, %ss)",
                                best.identities[0],
                                camera_id,
                                best.camera_id,
                                best_sim,
                                seconds_ago,
                            )
                            return (
                                Identity(
                                    name=best.identities[0],
                                    source="propagated",
                                    similarity=best_sim,
                                    from_camera=best.camera_label,
                                    seconds_ago=abs(seconds_ago),
                                ),
                                origin_ms,
                                origin_rec,
                            )
                    else:
                        LOG.info(
                            "Identity propagation to cam=%s rejected: %s sim=%.3f vs runner-up %.3f",
                            camera_id,
                            best.identities[0],
                            best_sim,
                            runner_sim,
                        )

        # Pathway 2: companion-object / episode continuity (vehicle, animal, package, ...)
        companion_vecs: dict[str, list[list[float]]] = {}
        for cls, vec in queries:
            if not cls or not vec:
                continue
            norm = cls.lower()
            if norm != "person":
                companion_vecs.setdefault(norm, []).append(vec)
        if not companion_vecs:
            return None

        companion_thr = cfg.propagation_companion_min_similarity
        strong_thr = max(self.config.vision.cross_camera_min_similarity, companion_thr)
        best_candidate: tuple[float, Identity, int, float] | None = None

        for comp_cls, comp_q_vecs in companion_vecs.items():
            # When no person is externally tracked in the receiving camera, only a vehicle
            # (where the driver rides occluded behind glass) may carry a person identity.
            if person_trackers == 0 and comp_cls != "vehicle":
                continue
            if class_trackers is not None and class_trackers.get(comp_cls, 0) > 1:
                continue

            comp_scored: list[tuple[float, _RecentSighting, Identity | None, int, float, int]] = []
            for sighting in self._recent_sightings:
                if sighting.camera_id == camera_id or sighting.object_class != comp_cls:
                    continue
                if (
                    _sighting_gap_and_delta(
                        sighting,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        now=now,
                        window_s=cfg.propagation_seconds,
                    )
                    is None
                ):
                    continue
                sim = _max_embedding_similarity(comp_q_vecs, sighting.all_embeddings())
                if sim < 0.0:
                    continue
                person_links = [li for li in sighting.linked_identities if li.kind == "person"]
                anchor: Identity | None = None
                origin_ms = 0
                origin_rec = 0.0
                seconds_ago = 0
                if len(person_links) == 1:
                    ok, origin_ms, origin_rec, seconds_ago = self._origin_within_window(
                        sighting,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        now=now,
                        window_s=cfg.propagation_seconds,
                        linked=person_links[0],
                    )
                    if ok:
                        anchor = person_links[0].identity
                comp_scored.append((sim, sighting, anchor, origin_ms, origin_rec, seconds_ago))

            if not comp_scored:
                continue
            comp_scored.sort(key=lambda item: -item[0])
            best_sim, best, anchor, origin_ms, origin_rec, seconds_ago = comp_scored[0]
            if anchor is None:
                continue

            competing = [
                sim
                for sim, s, a, _om, _or, _sa in comp_scored[1:]
                if (a is not None and a.name.lower() != anchor.name.lower())
                or (a is None and (best.episode_id == 0 or s.episode_id != best.episode_id))
            ]
            runner_sim = max(competing, default=-1.0)
            has_competing_companion = bool(competing)

            has_competing_person = False
            for s in self._recent_sightings:
                if s.camera_id == camera_id or s.object_class != "person":
                    continue
                if (
                    _sighting_gap_and_delta(
                        s,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        now=now,
                        window_s=cfg.propagation_seconds,
                    )
                    is None
                ):
                    continue
                s_names = {
                    n.lower()
                    for n in (
                        *s.identities,
                        *(li.name for li in s.linked_identities if li.kind == "person"),
                    )
                }
                if s_names == {anchor.name.lower()}:
                    continue
                if not s_names and best.episode_id > 0 and s.episode_id == best.episode_id:
                    continue
                has_competing_person = True
                break

            if has_competing_companion or has_competing_person:
                req_sim = strong_thr
            else:
                req_sim = companion_thr

            if best_sim < req_sim:
                LOG.debug(
                    "Companion identity propagation to cam=%s skipped (%s via %s): "
                    "sim=%.3f < %.2f (competing_companion=%s competing_person=%s)",
                    camera_id,
                    anchor.name,
                    comp_cls,
                    best_sim,
                    req_sim,
                    has_competing_companion,
                    has_competing_person,
                )
                continue
            if has_competing_companion and (best_sim - runner_sim) < cfg.propagation_min_margin:
                LOG.info(
                    "Companion identity propagation to cam=%s rejected (%s via %s): "
                    "sim=%.3f vs runner-up %.3f",
                    camera_id,
                    anchor.name,
                    comp_cls,
                    best_sim,
                    runner_sim,
                )
                continue

            origin_cam = anchor.from_camera or best.camera_label
            tentative = best_sim < strong_thr
            cand = Identity(
                name=anchor.name,
                source="propagated",
                similarity=best_sim,
                from_camera=origin_cam,
                seconds_ago=abs(seconds_ago),
                kind="person",
                via_class=comp_cls,
                tentative=tentative,
            )
            if best_candidate is None or best_sim > best_candidate[0]:
                best_candidate = (best_sim, cand, origin_ms, origin_rec)

        if best_candidate is None:
            return None
        best_sim, ident, origin_ms, origin_rec = best_candidate
        LOG.info(
            "Propagated identity %s to cam=%s from %s via %s (CLIP sim=%.3f, %ss%s)",
            ident.name,
            camera_id,
            ident.from_camera,
            ident.via_class,
            best_sim,
            ident.seconds_ago,
            ", tentative" if ident.tentative else "",
        )
        return ident, origin_ms, origin_rec

    def _find_identity_propagation(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        queries: list[tuple[str | None, list[float]]],
        person_trackers: int,
        face_result: FaceEventResult | None,
        class_trackers: dict[str, int] | None = None,
    ) -> Identity | None:
        found = self._find_identity_propagation_with_origin(
            camera_id=camera_id,
            start_ms=start_ms,
            end_ms=end_ms,
            queries=queries,
            person_trackers=person_trackers,
            face_result=face_result,
            class_trackers=class_trackers,
        )
        return found[0] if found is not None else None

    def _find_vehicle_identity_propagation_with_origin(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        queries: list[tuple[str | None, list[float]]],
        class_trackers: dict[str, int] | None = None,
    ) -> tuple[Identity, int, float] | None:
        """Carry a known vehicle identity (LPR / Protect) to a matching vehicle on another camera."""
        cfg = self.config.faces
        if not cfg.propagate or cfg.propagation_seconds <= 0:
            return None
        if class_trackers is not None and class_trackers.get("vehicle", 0) > 1:
            return None
        vehicle_vecs = [vec for cls, vec in queries if cls and cls.lower() == "vehicle" and vec]
        if not vehicle_vecs:
            return None

        now = time.monotonic()
        scored: list[tuple[float, _RecentSighting, Identity | None, int, float, int]] = []
        for sighting in self._recent_sightings:
            if sighting.camera_id == camera_id or sighting.object_class != "vehicle":
                continue
            if (
                _sighting_gap_and_delta(
                    sighting,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    now=now,
                    window_s=cfg.propagation_seconds,
                )
                is None
            ):
                continue
            sim = _max_embedding_similarity(vehicle_vecs, sighting.all_embeddings())
            if sim < 0.0:
                continue
            veh_links = [li for li in sighting.linked_identities if li.kind == "vehicle"]
            anchor: Identity | None = None
            origin_ms = 0
            origin_rec = 0.0
            seconds_ago = 0
            if len(veh_links) == 1:
                ok, origin_ms, origin_rec, seconds_ago = self._origin_within_window(
                    sighting,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    now=now,
                    window_s=cfg.propagation_seconds,
                    linked=veh_links[0],
                )
                if ok:
                    anchor = veh_links[0].identity
            scored.append((sim, sighting, anchor, origin_ms, origin_rec, seconds_ago))

        if not scored:
            return None
        scored.sort(key=lambda item: -item[0])
        best_sim, best, anchor, origin_ms, origin_rec, seconds_ago = scored[0]
        if anchor is None:
            return None

        competing = [
            sim
            for sim, s, a, _om, _or, _sa in scored[1:]
            if (a is not None and a.name.lower() != anchor.name.lower())
            or (a is None and (best.episode_id == 0 or s.episode_id != best.episode_id))
        ]
        runner_sim = max(competing, default=-1.0)
        companion_thr = cfg.propagation_companion_min_similarity
        strong_thr = max(self.config.vision.cross_camera_min_similarity, companion_thr)
        req_sim = strong_thr if competing else companion_thr
        if best_sim < req_sim:
            return None
        if competing and (best_sim - runner_sim) < cfg.propagation_min_margin:
            return None

        origin_cam = anchor.from_camera or best.camera_label
        tentative = best_sim < strong_thr
        ident = Identity(
            name=anchor.name,
            source="propagated",
            similarity=best_sim,
            from_camera=origin_cam,
            seconds_ago=abs(seconds_ago),
            kind="vehicle",
            plate=anchor.plate,
            via_class="vehicle",
            tentative=tentative,
        )
        LOG.info(
            "Propagated vehicle identity %s to cam=%s from %s (CLIP sim=%.3f, %ss%s)",
            ident.name,
            camera_id,
            origin_cam,
            best_sim,
            ident.seconds_ago,
            ", tentative" if tentative else "",
        )
        return ident, origin_ms, origin_rec

    def _remember_event_identities(self, event_id: str, identities: list[Identity]) -> None:
        if not event_id or not identities:
            return
        self._event_identities[event_id] = identities
        self._event_identities.move_to_end(event_id)
        while len(self._event_identities) > 256:
            self._event_identities.popitem(last=False)

    @staticmethod
    def _merge_identities(*groups: list[Identity]) -> list[Identity]:
        merged: dict[str, Identity] = {}
        rank = {"protect": 0, "face": 1, "lpr": 1, "propagated": 2}
        for group in groups:
            for ident in group:
                cur = merged.get(ident.name.lower())
                if cur is None or rank.get(ident.source, 9) < rank.get(cur.source, 9):
                    merged[ident.name.lower()] = ident
        return list(merged.values())

    def _log_face_result(self, event_id: str, camera_id: str, result: FaceEventResult | None) -> None:
        if result is None:
            return
        rejected_suffix = (
            f" rejected={dict(sorted(result.rejected_reasons.items()))}"
            if result.rejected_reasons
            else ""
        )
        LOG.info(
            "Faces event=%s cam=%s: frames=%d detections=%d quality=%d matched=%s unknown=%d%s (%d ms)",
            event_id,
            camera_id,
            result.frames_scanned,
            result.detections,
            result.quality_faces,
            [f"{m.name}:{m.similarity:.3f}/{m.margin:.3f}" for m in result.matches],
            result.unknown_quality_faces,
            rejected_suffix,
            result.elapsed_ms,
        )

    @property
    def media_origin(self) -> str:
        host = self.config.controller.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"https://{host}:{self.config.controller.media_port}"

    def _controller_headers(self) -> dict[str, str]:
        return {
            "x-ident": self.store.mac,
            "x-type": self.config.device.model,
            "x-sysid": self.config.device.sysid,
        }

    def _resolve_controller_url(self, raw: str) -> str:
        if raw.startswith("https://") or raw.startswith("http://"):
            parsed = urlsplit(raw)
            if parsed.hostname and parsed.hostname.lower() != self.config.controller.host.lower():
                raise ValueError(f"Refusing non-controller URL host: {parsed.hostname}")
            return raw
        return urljoin(self.media_origin + "/", raw.lstrip("/"))

    def _record_job_failure(self, operation: str, camera_id: str | None, cause: str) -> None:
        if operation not in _CAPTION_OPERATIONS:
            return
        self.caption_consecutive_failed += 1
        where = f" (camera={camera_id})" if camera_id else ""
        self.caption_last_error = f"{operation}{where}: {cause}"[:2000]
        self.caption_last_error_at = int(time.time() * 1000)

    def _record_job_success(self, operation: str) -> None:
        if operation not in _CAPTION_OPERATIONS:
            return
        self.caption_consecutive_failed = 0
        self.caption_last_success_at = int(time.time() * 1000)

    def _caption_skip_reason(self, camera_id: str, detected_types: Sequence[str]) -> str | None:
        if not self.vision.enabled:
            return None
        if not self.config.vision.allows_camera(camera_id):
            return "camera"
        allowed_types = self.config.vision.caption_object_types
        if allowed_types and set(allowed_types).isdisjoint(detected_types):
            return "object_type"
        return None

    def _record_caption_skip(self, job: _QueuedJob, reason: str, detected_types: Sequence[str]) -> None:
        job.caption_skipped = True
        self._captions_skipped[reason] += 1
        camera_id, event_id = _job_camera_event(job.payload)
        LOG.info(
            "Skipping caption event=%s cam=%s objects=%s reason=%s",
            event_id, camera_id, detected_types, reason,
        )

    def status(self) -> dict[str, Any]:
        live_queued = self._queue.qsize()
        retro_queued = self._retro_queue.qsize()
        stt_queued = self._queued_by_category.get("stt", 0)
        stt_active = self._active_by_category.get("stt", 0)
        return {
            "queued": live_queued + retro_queued,
            "active": self.active,
            "completed": self.completed,
            "failed": self.failed,
            "captionConsecutiveFailed": self.caption_consecutive_failed,
            "captionLastError": self.caption_last_error,
            "captionLastErrorAt": self.caption_last_error_at,
            "captionLastSuccessAt": self.caption_last_success_at,
            "liveQueued": live_queued,
            "liveActive": self.live_active,
            "retroactiveQueued": retro_queued,
            "retroactiveActive": self.retro_active,
            "retroactiveCapacity": self._retro_queue.maxsize,
            "retroactiveCompleted": self.retro_completed,
            "retroactiveFailed": self.retro_failed,
            "retroactiveImagesIndexed": self.retro_images_indexed,
            "retroactiveImagesSkipped": self.retro_images_skipped,
            "enhance": self._op_counts.get("enhanceImage", 0),
            "enhanceCompleted": self.enhance_completed,
            "enhanceFailed": self.enhance_failed,
            "stt": stt_queued + stt_active,
            "sttQueued": stt_queued,
            "sttActive": stt_active,
            "sttCompleted": self.stt_completed,
            "sttFailed": self.stt_failed,
            "sttSegments": self.stt_segments,
            "sttEmpty": self.stt_empty,
            "lprEvents": self.lpr_events,
            "lprPlates": self.lpr_plates,
            "lprUploads": self.lpr_uploads,
            "avgLatencyMs": round(self.caption_total_ms / self.caption_count)
            if self.caption_count
            else 0,
            "lastLatencyMs": self.last_caption_ms,
            "captionCount": self.caption_count,
            "captionTotalMs": self.caption_total_ms,
            "captionsSkipped": dict(self._captions_skipped),
        }

    async def start(self) -> None:
        if self._tasks:
            return
        self._session = aiohttp.ClientSession(
            connector=PinnedTCPConnector(
                ssl_context=self.client_ssl_context,
                expected_fingerprint=self.media_fingerprint,
            ),
            timeout=aiohttp.ClientTimeout(total=90, sock_connect=15),
        )
        worker_count = max(2, self.config.vision.max_concurrency + 1)
        for idx in range(worker_count):
            self._tasks.append(
                asyncio.create_task(self._worker_loop(), name=f"keystone-worker-{idx}")
            )

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def submit(self, envelope: dict[str, Any]) -> dict[str, Any]:
        """Admit a Protect control command into the bounded priority queue."""
        cmd = envelope.get("command")
        body = envelope.get("payload") or {}
        now = time.monotonic()

        if cmd == "recognizeKeyFrames":
            ram_type = body.get("ramType")
            if ram_type in ("video", "videoWithRecognition"):
                op = "recognizeKeyFrames"
                budget = _PROTECT_CAPTION_BUDGET_S
            elif ram_type == "image":
                op = "describeImage"
                budget = _PROTECT_CAPTION_BUDGET_S
            elif ram_type == "multipleImages":
                if (
                    not self.config.embeddings.enabled
                    or self.config.embeddings.backend.lower() != "clip"
                ):
                    raise ValueError("Retroactive processing requires CLIP embeddings")
                op = "indexImages"
                budget = _RETRO_EXEC_BUDGET_S
            else:
                raise ValueError(f"Unsupported recognizeKeyFrames ramType={ram_type!r}")
            res_url = self._resolve_controller_url(
                str(body.get("resUrl") or "/internal/aiprocessors/recognize-anything")
            )
            job = _QueuedJob(
                priority=_PRIORITY_ORDER[op],
                seq=next(self._seq),
                operation=op,
                payload=body,
                res_url=res_url,
                admitted_at=now,
                deadline=now + budget,
            )
        elif cmd == "RequestAI":
            target = str(body.get("targetUri") or "")
            timeout_ms = int(body.get("timeoutMs") or 60_000)
            res_url = self._resolve_controller_url(str(body.get("resUrl") or ""))
            inner = body.get("payload") or {}
            if target == ":7968/on_demand_inference":
                op = "on_demand"
            elif target in (":7445/segment-video", ":7445/segment-url"):
                if not self.config.embeddings.enabled or self.config.embeddings.backend.lower() != "clip":
                    raise ValueError("Segmentation requires CLIP embeddings")
                if not body.get("resUrl") or not (inner.get("videoUrl") or inner.get("imageUrl")):
                    raise ValueError("Segmentation requires a media URL and resUrl")
                op = "segment"
            elif target == ":7788/v1/models/second_verifier_mlabel/inference":
                if (
                    not self.config.embeddings.enabled
                    or not self.config.embeddings.reverification
                    or self.config.embeddings.backend.lower() != "clip"
                ):
                    raise ValueError("Reverification is disabled or requires CLIP embeddings")
                op = "reverify"
            else:
                raise ValueError(f"Unsupported RequestAI targetUri={target!r}")
            job = _QueuedJob(
                priority=_PRIORITY_ORDER[op],
                seq=next(self._seq),
                operation=op,
                payload=inner,
                res_url=res_url,
                admitted_at=now,
                deadline=now + min(timeout_ms / 1000.0, 120.0),
            )
        elif cmd == "enhanceImage":
            job = self._admit_enhance(body, now)
        elif cmd == "speechToText":
            if self.stt is None:
                raise ValueError("Speech-to-text is disabled (stt.enabled=false)")
            missing = [k for k in _STT_REQUIRED_FIELDS if not body.get(k)]
            if missing:
                raise ValueError(f"speechToText missing required field(s): {', '.join(missing)}")
            res_url = self._resolve_controller_url(
                str(body.get("resUrl") or "/internal/aiprocessors/speech-to-text")
            )
            job = _QueuedJob(
                priority=_PRIORITY_ORDER["speechToText"],
                seq=next(self._seq),
                operation="speechToText",
                payload=body,
                res_url=res_url,
                admitted_at=now,
                deadline=now + _STT_BUDGET_SECONDS,
            )
        else:
            raise ValueError(f"Unsupported worker command={cmd!r}")

        cam_id, evt_id = _job_camera_event(job.payload)
        if job.operation == "indexImages":
            if self._retro_queue.full():
                raise RuntimeError("Retroactive queue is full")
            self._retro_queue.put_nowait(job)
            self._op_counts[job.operation] += 1
            self._queued_by_category[_job_category(job.operation)] += 1
            LOG.debug(
                "Admitted indexImages (camera=%s event=%s retro_queue=%d/%d)",
                cam_id,
                evt_id,
                self._retro_queue.qsize(),
                self._retro_queue.maxsize,
            )
        else:
            if self._queue.full():
                raise RuntimeError("Worker queue is full")
            self._queue.put_nowait(job)
            self._live_queue_empty.clear()
            self._op_counts[job.operation] += 1
            self._queued_by_category[_job_category(job.operation)] += 1
            LOG.info(
                "Admitted %s (camera=%s event=%s queue=%d) timeout=%.1fs",
                job.operation,
                cam_id,
                evt_id,
                self._queue.qsize(),
                job.deadline - job.admitted_at,
            )
        self._work_ready.set()
        return {"status": "queued", "operation": job.operation}

    def _admit_enhance(self, body: dict[str, Any], now: float) -> _QueuedJob:
        """Validate a Protect 7.3.74 ``enhanceImage`` body (face crops only)."""
        if self.enhancer is None:
            raise CommandError(95, "Face enhancement is disabled")
        req_url = str(body.get("reqUrl") or "")
        req_parts = urlsplit(req_url)
        query = dict(parse_qsl(req_parts.query))
        kind = str(body.get("type") or query.get("type") or "").strip().lower()
        if kind != "face":
            # Protect's /image/enhanced route only stores type === "face"; skip anything else.
            raise CommandError(22, f"Unsupported enhanceImage type={kind or None!r}")
        obj_id = str(body.get("smartDetectObject") or query.get("smartDetectObject") or "").strip()
        if not obj_id:
            raise CommandError(22, "enhanceImage requires smartDetectObject")
        if not req_url:
            raise CommandError(22, "enhanceImage requires reqUrl")
        camera = str(
            body.get("camera")
            or body.get("cameraId")
            or query.get("camera")
            or query.get("cameraId")
            or ""
        ).strip()
        try:
            res_url = self._resolve_controller_url(str(body.get("resUrl") or ENHANCE_RES_PATH))
            self._resolve_controller_url(req_url)
        except ValueError as exc:
            raise CommandError(22, str(exc)) from exc
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug(
                "enhanceImage payload keys=%s camera=%r object=%r req=%s res=%s",
                sorted(body),
                camera,
                obj_id,
                req_parts.path,
                urlsplit(res_url).path,
            )
        payload = {**body, "type": "face", "camera": camera, "smartDetectObject": obj_id}
        return _QueuedJob(
            priority=_PRIORITY_ORDER["enhanceImage"],
            seq=next(self._seq),
            operation="enhanceImage",
            payload=payload,
            res_url=res_url,
            admitted_at=now,
            deadline=now + _ENHANCE_BUDGET_SECONDS,
        )

    @property
    def _retain_event_captions(self) -> bool:
        return self.config.vision.process_past_deadline and self.vision.enabled

    def _take_job(self) -> tuple[_QueuedJob, bool] | None:
        """Pop the next runnable job: live first; retroactive only when no live job waits."""
        if not self._queue.empty():
            # Leave excess captions queued so an on-demand job can claim the next
            # vision slot instead of waiting behind captions already on the semaphore.
            job = self._queue.get_runnable(
                allow_captions=(
                    self._active_captions < max(1, self.config.vision.max_concurrency)
                    or not self._retain_event_captions
                )
            )
            if job is None:
                return None
            if self._queue.empty():
                self._live_queue_empty.set()
            return job, False
        if self.retro_active < self._retro_concurrency and not self._retro_queue.empty():
            return self._retro_queue.get_nowait(), True
        return None

    async def _next_job(self) -> tuple[_QueuedJob, bool]:
        while True:
            taken = self._take_job()
            if taken is not None:
                return taken
            # No await between the check above and clear(): wakeups cannot be lost.
            self._work_ready.clear()
            await self._work_ready.wait()

    async def _worker_loop(self) -> None:
        while True:
            job, is_retro = await self._next_job()
            if job.operation == "on_demand":
                job.timings["queued"] = time.monotonic() - job.admitted_at
            is_caption = job.operation in _CAPTION_OPERATIONS
            if is_caption:
                self._active_captions += 1
            category = _job_category(job.operation)
            self._queued_by_category[category] = max(0, self._queued_by_category[category] - 1)
            self._active_by_category[category] += 1
            self.active += 1
            if is_retro:
                self.retro_active += 1
            else:
                self.live_active += 1
            ok = False
            try:
                if is_retro:
                    grace = 0.0
                    if self._retro_embed_batch:
                        max_images = max(0, int(self.config.embeddings.max_objects_per_event))
                        max_batches = math.ceil(max_images / self._retro_embed_batch)
                        grace = max_batches * _MACOS_RETRO_FOREGROUND_WAIT_S
                    job.deadline = time.monotonic() + _RETRO_EXEC_BUDGET_S + grace
                remaining = job.deadline - time.monotonic()
                # The Protect delivery window includes queue and VLM semaphore waits.
                # Give retained event captions an independent, bounded worker lifetime.
                if job.operation in _EVENT_CAPTIONS and self._retain_event_captions:
                    remaining = _LOCAL_CAPTION_BUDGET_S
                if remaining <= 1.0:
                    cam_id, evt_id = _job_camera_event(job.payload)
                    LOG.warning(
                        "Dropping expired %s job (camera=%s event=%s)%s",
                        job.operation,
                        cam_id,
                        evt_id,
                        f" ({job.timing_summary(time.monotonic())})" if job.timings else "",
                    )
                    self.failed += 1
                    if category == "stt":
                        self.stt_failed += 1
                    self._record_job_failure(job.operation, cam_id, "expired before it could run")
                    continue
                async with asyncio.timeout(remaining):
                    await self._execute(job)
                self.completed += 1
                if not job.caption_skipped:
                    self._record_job_success(job.operation)
                ok = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.failed += 1
                if category == "stt":
                    self.stt_failed += 1
                cam_id, evt_id = _job_camera_event(job.payload)
                error = _format_exc(exc)
                self._record_job_failure(job.operation, cam_id, error)
                if job.timings:
                    now = time.monotonic()
                    error += f" after {now - job.admitted_at:.1f}s ({job.timing_summary(now)})"
                LOG.warning(
                    "Job %s failed (camera=%s event=%s): %s",
                    job.operation,
                    cam_id,
                    evt_id,
                    error,
                )
            finally:
                if is_caption:
                    self._active_captions -= 1
                    self._work_ready.set()
                self.active -= 1
                self._op_counts[job.operation] -= 1
                if self._op_counts[job.operation] <= 0:
                    del self._op_counts[job.operation]
                self._active_by_category[category] = max(0, self._active_by_category[category] - 1)
                if is_retro:
                    if ok:
                        self.retro_completed += 1
                    else:
                        self.retro_failed += 1
                    try:
                        delay_ms = int(self.config.embeddings.retroactive_batch_delay_ms or 0)
                        if delay_ms > 0:
                            # Keep the retroactive slot held while pausing so backfills are
                            # paced; live jobs still run on the other workers meanwhile.
                            await asyncio.sleep(delay_ms / 1000.0)
                    finally:
                        self.retro_active -= 1
                        self._retro_queue.task_done()
                        self._work_ready.set()
                else:
                    self.live_active -= 1
                    self._queue.task_done()

    async def _fetch_bytes(self, url: str) -> bytes:
        data, headers = await self._fetch_media(url)
        if urlsplit(url).path != _VIDEO_EXPORT_PATH:
            return data
        clip = MediaClip(data)
        clip.lead_s = export_lead_seconds(url, headers)
        LOG.debug("Video export starts %.3fs before the requested start", clip.lead_s)
        return clip

    async def _fetch_media(self, url: str) -> tuple[bytes, Mapping[str, str]]:
        assert self._session is not None
        path = urlsplit(url).path
        is_video_export = path == _VIDEO_EXPORT_PATH
        delays = self._export_retry_delays if is_video_export else (0.0,)
        last_err: Exception | None = None
        for attempt, delay in enumerate(delays, start=1):
            if delay > 0:
                await asyncio.sleep(delay)
            try:
                async with self._session.get(
                    url, headers=self._controller_headers(), allow_redirects=False
                ) as resp:
                    if resp.status == 200:
                        return await resp.read(), resp.headers
                    err = MediaFetchError(path, resp.status)
                    retryable = (
                        (is_video_export and resp.status == 404)
                        or resp.status == 429
                        or resp.status >= 500
                    )
                    if not retryable or attempt >= len(delays):
                        raise err
                    last_err = err
            except (aiohttp.ClientError, TimeoutError) as exc:
                if not is_video_export or attempt >= len(delays):
                    raise
                last_err = exc
            LOG.warning(
                "Transient media fetch failure for %s (attempt %d/%d): %s",
                path,
                attempt,
                len(delays),
                last_err,
            )
        assert last_err is not None
        raise last_err

    def _frame_scale_filter(self) -> str:
        if self.faces_active:
            # Keep native resolution (no upscaling) up to frame_max_side so small faces survive;
            # the VLM path still downsizes to vision.max_image_side before upload.
            side = max(640, int(self.config.faces.frame_max_side))
            return (
                f"scale=w=min(iw\\,{side}):h=min(ih\\,{side}):force_original_aspect_ratio=decrease"
            )
        return "scale=1280:1280:force_original_aspect_ratio=decrease"

    async def _extract_frame(
        self, mp4_bytes: bytes, offset_s: float, *, max_side: int | None = None
    ) -> bytes:
        """Decode the frame ``offset_s`` after the clip's requested start."""
        # Callers measure from the requested start; the file's own clock starts at its first frame.
        offset_s += getattr(mp4_bytes, "lead_s", 0.0)
        with tempfile.TemporaryDirectory(prefix="keystone-vid-") as tmpdir:
            src = Path(tmpdir) / "clip.mp4"
            dst = Path(tmpdir) / "frame.jpg"
            src.write_bytes(mp4_bytes)
            for attempt in range(2):
                seek = ["-ss", f"{max(0.0, offset_s):.3f}"] if attempt == 0 else ["-sseof", "-0.5"]
                args = [
                    self.config.ffmpeg_path,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "mp4",
                    *seek,
                    "-i",
                    str(src),
                    "-an",
                    "-frames:v",
                    "1",
                    "-vf",
                    (
                        f"scale=w=min(iw\\,{max_side}):h=min(ih\\,{max_side}):"
                        "force_original_aspect_ratio=decrease"
                        if max_side
                        else self._frame_scale_filter()
                    ),
                    "-c:v",
                    "mjpeg",
                    "-pix_fmt",
                    "yuvj420p",
                    *(["-q:v", "3"] if self.faces_active else []),
                    str(dst),
                ]
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr = await proc.communicate()
                if proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
                    return dst.read_bytes()
                if attempt == 1:
                    raise RuntimeError(f"ffmpeg frame extract failed: {stderr.decode('utf-8', 'ignore')[:200]}")
        raise RuntimeError("ffmpeg produced no frame")

    def _rank_index_candidates(
        self, body: dict[str, Any], start_ms: int, end_ms: int
    ) -> tuple[
        list[tuple[int, int, tuple[float, float, float, float], str | None]],
        list[tuple[int, int, tuple[float, float, float, float], str]],
    ]:
        """Rank existing thumbnailMeta targets and fallback snapshot candidates by confidence."""
        existing: dict[tuple[int, int], tuple[float, tuple[float, float, float, float], str | None]] = {}
        # Protect matches an existing object by its exact tracker and timestamp. Allow
        # a small margin at event boundaries while keeping the original metadata clock.
        earliest = start_ms - _THUMBNAIL_EVENT_TOLERANCE_MS
        latest = end_ms + _THUMBNAIL_EVENT_TOLERANCE_MS
        for tracker, ts, coord, kind, conf in extract_meta_regions(body.get("thumbnailMeta")):
            if earliest <= ts <= latest and ((tracker, ts) not in existing or conf > existing[(tracker, ts)][0]):
                existing[(tracker, ts)] = (
                    conf, _pad_xywh_1000(coord), _meta_object_kind("thumbnailMeta", kind) or None
                )
        existing_ranked = [
            (tracker, ts, region, kind)
            for (tracker, ts), (_conf, region, kind) in sorted(
                existing.items(), key=lambda item: (-item[1][0], item[0])
            )
        ]

        snapshots: dict[int, tuple[float, int, tuple[float, float, float, float], str]] = {}
        for source in _INDEX_META_SOURCES[1:]:
            for tracker, ts, coord, kind, conf in extract_meta_regions(body.get(source)):
                k = _meta_object_kind(source, kind)
                if start_ms <= ts <= end_ms and k in _SNAPSHOT_TYPES:
                    if tracker not in snapshots or conf > snapshots[tracker][0]:
                        snapshots[tracker] = (conf, ts, _pad_xywh_1000(coord), k)
        snapshot_ranked = [
            (tracker, ts, region, kind)
            for tracker, (_conf, ts, region, kind) in sorted(
                snapshots.items(), key=lambda item: (-item[1][0], item[0])
            )
        ]
        return existing_ranked, snapshot_ranked

    async def _fetch_extra_index_frames(
        self, base_media_url: str, timestamps: list[int], event_id: str, *, deadline: float
    ) -> dict[int, bytes]:
        """Decode out-of-window targets from short exports within ``deadline``."""
        if not timestamps:
            return {}
        if urlsplit(base_media_url).path != _VIDEO_EXPORT_PATH:
            LOG.warning("Skipping extra index frames event=%s: media URL cannot be sliced", event_id)
            return {}

        groups: list[list[int]] = []
        for ts in sorted(timestamps):
            if not groups or ts - groups[-1][0] > _INDEX_EXPORT_TS_SPAN_MS:
                groups.append([])
            groups[-1].append(ts)

        frames: dict[int, bytes] = {}
        for idx, group in enumerate(groups):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                LOG.warning(
                    "Skipping remaining %d index slice(s) event=%s: extra-export budget exhausted",
                    len(groups) - idx, event_id,
                )
                break
            slice_start = max(0, group[0] - _INDEX_EXPORT_MARGIN_MS)
            slice_end = group[-1] + _INDEX_EXPORT_MARGIN_MS
            try:
                url = rewrite_export_to_mp4(base_media_url, window=(slice_start, slice_end))
                async with asyncio.timeout(min(_INDEX_EXPORT_FETCH_TIMEOUT_S, remaining)):
                    clip = await self._fetch_bytes(url)
            except Exception as exc:
                LOG.warning(
                    "Skipping index slice event=%s window=%d..%d timestamps=%s: %s",
                    event_id, slice_start, slice_end, group, _format_exc(exc),
                )
                continue
            lead_s = getattr(clip, "lead_s", 0.0)
            for ts in group:
                offset_s = (ts - slice_start) / 1000.0
                if offset_s + lead_s < -_INDEX_FRAME_MAX_LATE_S:
                    LOG.warning(
                        "Skipping late index frame event=%s ts=%d (export starts %.3fs after target)",
                        event_id, ts, -(offset_s + lead_s),
                    )
                    continue
                frame_remaining = deadline - time.monotonic()
                if frame_remaining <= 0:
                    LOG.warning(
                        "Skipping index frame event=%s ts=%d: extra-export budget exhausted",
                        event_id, ts,
                    )
                    break
                try:
                    async with asyncio.timeout(frame_remaining):
                        frames[ts] = await self._extract_frame(clip, offset_s)
                except Exception as exc:
                    LOG.warning("Skipping index frame event=%s ts=%d: %s", event_id, ts, _format_exc(exc))
        return frames

    async def _post_ram_callback(
        self,
        url: str,
        payload: dict[str, Any],
        images: list[tuple[str, bytes]] | None = None,
        extra_json_parts: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """POST the multipart ``ram`` JSON (+ optional JSON parts such as ``face``) and JPEGs."""
        assert self._session is not None
        ram_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        extra_bytes = [
            (name, json.dumps(part, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
            for name, part in (extra_json_parts or {}).items()
        ]
        retry_delays = (0.0, 1.0, 3.0)
        last_err: Exception | None = None
        for attempt, delay in enumerate(retry_delays, start=1):
            if delay > 0:
                await asyncio.sleep(delay)
            form = aiohttp.FormData()
            form.add_field(
                "ram",
                ram_bytes,
                filename="description.json",
                content_type="application/json",
            )
            for part_name, part_bytes in extra_bytes:
                form.add_field(
                    part_name,
                    part_bytes,
                    filename=f"{part_name}.json",
                    content_type="application/json",
                )
            for name, img_bytes in images or []:
                form.add_field(name, img_bytes, filename=f"{name}.jpg", content_type="image/jpeg")
            try:
                async with self._session.post(
                    url, headers=self._controller_headers(), data=form, allow_redirects=False
                ) as resp:
                    if 200 <= resp.status < 300:
                        return
                    text = (await resp.text())[:200]
                    if LOG.isEnabledFor(logging.DEBUG):
                        LOG.debug(
                            "RAM callback HTTP %d %s (path=%s ram=%dB extras=%s images=%d "
                            "resp_ct=%r body=%r)",
                            resp.status,
                            resp.reason,
                            urlsplit(url).path,
                            len(ram_bytes),
                            {name: len(part_bytes) for name, part_bytes in extra_bytes},
                            len(images or ()),
                            resp.headers.get("Content-Type"),
                            text,
                        )
                    err = RuntimeError(f"RAM callback HTTP {resp.status}: {text}")
                    if resp.status < 500 and resp.status != 429:
                        raise err
                    last_err = err
            except (aiohttp.ClientError, TimeoutError) as exc:
                last_err = exc
            if attempt < len(retry_delays):
                LOG.warning("Transient RAM callback failure (attempt %d/%d): %s", attempt, len(retry_delays), last_err)
        assert last_err is not None
        raise last_err

    async def _deliver_event_caption(
        self, job: _QueuedJob, callback: Awaitable[None]
    ) -> bool:
        if not self._retain_event_captions:
            await callback
            return True

        # A controller may still accept late vectors. Bound the extra time spent on
        # delivery so an unresponsive controller doesn't hold up local history.
        remaining = max(0.0, job.deadline - time.monotonic())
        try:
            async with asyncio.timeout(remaining + _LATE_CALLBACK_GRACE_S):
                await callback
        except (aiohttp.ClientError, TimeoutError, RuntimeError) as exc:
            if time.monotonic() < job.deadline:
                raise
            LOG.warning(
                "Protect callback failed past deadline for event=%s; retaining caption locally: %s",
                job.payload["event"], _format_exc(exc),
            )
            return False
        if time.monotonic() >= job.deadline:
            LOG.info("Protect accepted late caption callback for event=%s", job.payload["event"])
        return True

    async def _post_json_callback(self, url: str, payload: dict[str, Any]) -> None:
        assert self._session is not None
        headers = {
            **self._controller_headers(),
            "Content-Type": "application/json",
        }
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        retry_delays = (0.0, 1.0, 3.0)
        last_err: Exception | None = None
        for attempt, delay in enumerate(retry_delays, start=1):
            if delay > 0:
                await asyncio.sleep(delay)
            try:
                async with self._session.post(
                    url, headers=headers, data=body, allow_redirects=False
                ) as resp:
                    if 200 <= resp.status < 300:
                        return
                    text = (await resp.text())[:200]
                    if LOG.isEnabledFor(logging.DEBUG):
                        LOG.debug(
                            "JSON callback HTTP %d %s (path=%s bytes=%d keys=%s "
                            "resp_ct=%r body=%r)",
                            resp.status,
                            resp.reason,
                            urlsplit(url).path,
                            len(body),
                            sorted(payload),
                            resp.headers.get("Content-Type"),
                            text,
                        )
                    err = RuntimeError(f"JSON callback HTTP {resp.status}: {text}")
                    if resp.status < 500 and resp.status != 429:
                        raise err
                    last_err = err
            except (aiohttp.ClientError, TimeoutError) as exc:
                last_err = exc
            if attempt < len(retry_delays):
                LOG.warning("Transient JSON callback failure (attempt %d/%d): %s", attempt, len(retry_delays), last_err)
        assert last_err is not None
        raise last_err

    async def _post_enhanced_callback(
        self, url: str, *, camera: str, obj_id: str, jpeg: bytes
    ) -> None:
        """POST multipart {camera, type, smartDetectObject, file} to Protect's enhanced route."""
        assert self._session is not None
        retry_delays = (0.0, 1.0, 3.0)
        last_err: Exception | None = None
        for attempt, delay in enumerate(retry_delays, start=1):
            if delay > 0:
                await asyncio.sleep(delay)
            form = aiohttp.FormData()
            # Protect's multipartParser checks part Content-Type strictly against "text/plain";
            # aiohttp's default for str fields is "text/plain; charset=utf-8", which causes
            # Protect to drop the text fields and reject the upload with an empty HTTP 400.
            form.add_field("camera", camera, content_type="text/plain")
            form.add_field("type", "face", content_type="text/plain")
            form.add_field("smartDetectObject", obj_id, content_type="text/plain")
            form.add_field("file", jpeg, filename="enhanced.jpg", content_type="image/jpeg")
            try:
                async with self._session.post(
                    url, headers=self._controller_headers(), data=form, allow_redirects=False
                ) as resp:
                    if 200 <= resp.status < 300:
                        return
                    text = (await resp.text())[:200]
                    if LOG.isEnabledFor(logging.DEBUG):
                        LOG.debug(
                            "Enhanced image callback HTTP %d %s (path=%s camera=%r object=%r "
                            "jpeg=%dB resp_ct=%r body=%r)",
                            resp.status,
                            resp.reason,
                            urlsplit(url).path,
                            camera,
                            obj_id,
                            len(jpeg),
                            resp.headers.get("Content-Type"),
                            text,
                        )
                    err = RuntimeError(f"Enhanced image callback HTTP {resp.status}: {text}")
                    if resp.status < 500 and resp.status != 429:
                        raise err
                    last_err = err
            except (aiohttp.ClientError, TimeoutError) as exc:
                last_err = exc
            if attempt < len(retry_delays):
                LOG.warning(
                    "Transient enhanced image callback failure (attempt %d/%d): %s",
                    attempt,
                    len(retry_delays),
                    last_err,
                )
        assert last_err is not None
        raise last_err

    async def _run_enhance_image(self, job: _QueuedJob) -> None:
        if self.enhancer is None:
            raise RuntimeError("Face enhancement is disabled")
        body = job.payload
        started = time.monotonic()
        try:
            src = await self._fetch_bytes(self._resolve_controller_url(str(body["reqUrl"])))
            jpeg = await self.enhancer.enhance(src)
            await self._post_enhanced_callback(
                job.res_url,
                camera=str(body.get("camera") or ""),
                obj_id=str(body["smartDetectObject"]),
                jpeg=jpeg,
            )
        except Exception:
            self.enhance_failed += 1
            raise
        self.enhance_completed += 1
        elapsed_ms = round((time.monotonic() - started) * 1000)
        cam_id = str(body.get("camera") or "")
        LOG.info(
            "Enhanced face (camera=%s object=%s image=%s backend=%s %d->%d bytes) in %.2fs",
            cam_id or "?",
            body["smartDetectObject"],
            body.get("imageId") or "?",
            self.enhancer.last_backend,
            len(src),
            len(jpeg),
            elapsed_ms / 1000.0,
        )
        await self.record_activity(
            {
                "kind": "enhance",
                "cameraId": cam_id,
                "cameraName": self._camera_label(cam_id) if cam_id else "",
                "smartDetectObject": str(body["smartDetectObject"]),
                "backend": self.enhancer.last_backend,
                "description": f"Enhanced face crop via {self.enhancer.last_backend}",
                "elapsedMs": elapsed_ms,
            },
            thumb_jpeg=jpeg,
        )

    async def _execute(self, job: _QueuedJob) -> None:
        if job.operation == "enhanceImage":
            await self._run_enhance_image(job)
        elif job.operation == "recognizeKeyFrames":
            await self._run_recognize_keyframes(job)
        elif job.operation == "describeImage":
            await self._run_describe_image(job)
        elif job.operation == "indexImages":
            await self._run_index_images(job)
        elif job.operation == "on_demand":
            await self._run_on_demand(job)
        elif job.operation == "segment":
            await self._run_segment(job)
        elif job.operation == "reverify":
            await self._run_reverify(job)
        elif job.operation == "speechToText":
            await self._run_speech_to_text(job)

    async def _run_segment(self, job: _QueuedJob) -> None:
        body = job.payload
        video = body.get("videoUrl")
        url = self._resolve_controller_url(video or body["imageUrl"])
        if video:
            params = dict(parse_qsl(urlsplit(url).query))
            start = int(params.get("start", body.get("start", 0)))
            offset_s = max(0, int(body.get("timestamp", start)) - start) / 1000
            data = await self._fetch_bytes(rewrite_export_to_mp4(url))
            frame = await self._extract_frame(data, offset_s)
        else:
            frame = await self._fetch_bytes(url)

        objects = [("person", (0.0, 0.0, 1.0, 1.0))]
        if self.detector is not None:
            objects = [(d.object_type, d.box_norm) for d in await self.detector.detect(frame)
                       if d.object_type in _SNAPSHOT_TYPES]
        results = []
        if objects:
            vectors = await self.embedder.embed_image_crops(frame, [box for _, box in objects])
            for (kind, box), vec in zip(objects, vectors, strict=True):
                if len(vec) != CLIP_DIM:
                    raise ValueError("Invalid CLIP segment embedding dimension")
                x1, y1, x2, y2 = box
                item = {
                    "objectType": kind,
                    "bbox": list(box),
                    "contour": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    "embedding": [round(v, 6) for v in vec],
                }
                if kind == "person":
                    item.update(reidEmbedding=project_to_reid_1024(vec), reidModel=REID_MODEL)
                results.append(item)
        await self._post_json_callback(job.res_url, {"results": results})

    async def _run_speech_to_text(self, job: _QueuedJob) -> None:
        """Protect speechToText: fetch audio-only MP4 export, transcribe, POST JSON segments.

        Always answers Protect (with ``stt: []`` when the clip has no audio track, no speech, or
        transcription fails) so the event's AI task completes instead of waiting for a timeout.
        """
        started = time.monotonic()
        body = job.payload
        camera_id = str(body["camera"])
        event_id = str(body["event"])
        assert self.stt is not None

        # reqUrl already asks for format=mp4&skipVideo=true; keep every query param (only a
        # legacy format=ubv is rewritten).
        media_url = rewrite_export_to_mp4(self._resolve_controller_url(str(body["reqUrl"])))
        media, headers = await self._fetch_media(media_url)

        error: Exception | None = None
        segments: list[dict[str, Any]] = []
        audio_seconds = 0.0
        try:
            audio = await extract_audio(
                self.config.ffmpeg_path,
                media,
                max_seconds=self.config.stt.max_audio_seconds,
                timeout=min(60.0, self.config.stt.timeout_seconds),
            )
            audio_seconds = audio.size / 16_000
            if audio.size:
                raw = await asyncio.wait_for(
                    self.stt.transcribe(audio), timeout=self.config.stt.timeout_seconds
                )
                query = dict(parse_qsl(urlsplit(media_url).query))
                segments = event_stt_segments(
                    raw, int(audio_seconds * 1000), headers,
                    start_ms=int(body.get("start") or query.get("start") or 0),
                    end_ms=int(body.get("end") or query.get("end") or 0),
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # still close out the Protect task below
            error = exc
            segments = []

        await self._post_json_callback(job.res_url, build_stt_payload(camera_id, event_id, segments))
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if error is not None:
            raise RuntimeError(f"speech-to-text failed, posted empty transcript: {_format_exc(error)}")
        self.stt_completed += 1
        self.stt_segments += len(segments)
        if not segments:
            self.stt_empty += 1
        LOG.info(
            "STT camera=%s event=%s audio=%.1fs segments=%d (%d ms)",
            camera_id,
            event_id,
            audio_seconds,
            len(segments),
            elapsed_ms,
        )
        transcript = " ".join(seg["text"] for seg in segments)[:500]
        now_ms = int(time.time() * 1000)
        cam_name = self._camera_label(camera_id)
        stt_record = {
            "timestamp": now_ms,
            "cameraId": camera_id,
            "cameraName": cam_name,
            "eventId": event_id,
            "type": "speechToText",
            "description": f"Speech: {transcript}" if transcript else "Speech: (none)",
            "transcript": transcript,
            "sttSegments": len(segments),
            "elapsedMs": elapsed_ms,
        }
        self.recent_events.appendleft(stt_record)
        await self.record_activity(
            {
                **stt_record,
                "kind": "stt",
                "audioSeconds": round(audio_seconds, 1),
            },
            worker_event=True,
        )

    async def _classify_animal(self, vector: list[float]) -> WildlifeResult | None:
        try:
            return await self.wildlife.classify(vector)
        except Exception as exc:
            # Text inference is optional; a failed prompt must not discard the RAM upload.
            LOG.warning("Wildlife classification unavailable: %s", _format_exc(exc))
            return None

    async def _run_recognize_keyframes(self, job: _QueuedJob) -> None:
        started = time.monotonic()
        body = job.payload
        camera_id = str(body["camera"])
        event_id = str(body["event"])
        start_ms = int(body["start"])
        end_ms = int(body["end"])
        moments = sorted({int(m) for m in (body.get("keyMoments") or []) if start_ms <= int(m) <= end_ms})
        if not moments:
            moments = [(start_ms + end_ms) // 2]
        primary_key_moment_ms = moments[0]

        thumb_regions = [
            (ts, conf)
            for _tr, ts, _coord, _kind, conf in extract_meta_regions(body.get("thumbnailMeta"))
            if start_ms <= ts <= end_ms
        ]
        moments, window = resolve_caption_moments(
            moments,
            thumb_regions,
            start_ms,
            end_ms,
            self.config.caption_window_ms,
        )
        clip_start, clip_end = window if window is not None else (start_ms, end_ms)
        if LOG.isEnabledFor(logging.DEBUG):
            _log_index_metadata(job, start_ms, end_ms, window)

        base_media_url = self._resolve_controller_url(str(body["reqUrl"]))
        media_url = rewrite_export_to_mp4(base_media_url, window=window)
        mp4_bytes = await self._fetch_bytes(media_url)

        # Decode chronological keyframes for VLM description (bracket single keyMoment for motion)
        # Use a wider +/-2.0s bracket on longer events (>= 15s, e.g. loitering/gate stops) to capture slow motion.
        max_frames = max(1, self.config.vision.max_frames)
        bracket_ms = 2000 if (end_ms - start_ms) >= 15_000 else 1000
        chosen = select_vlm_timestamps(
            moments, clip_start, clip_end, max_frames, bracket_ms=bracket_ms
        )

        frame_cache: dict[int, bytes] = {}
        for ts in chosen:
            frame_cache[ts] = await self._extract_frame(mp4_bytes, (ts - clip_start) / 1000.0)
        vlm_frames = [frame_cache[ts] for ts in chosen]
        vlm_offsets = [(ts - clip_start) / 1000.0 for ts in chosen]

        # Precompute CLIP crop embeddings before VLM so they can both corroborate
        # cross-camera context and be reused verbatim for Find Anything indexing.
        targets: list[tuple[int, int, tuple[float, float, float, float], str | None]] = []
        by_ts: dict[int, list[tuple[int, tuple[float, float, float, float], str | None]]] = {}
        clip_vectors_by_ts: dict[int, list[list[float]]] = {}
        query_embeddings: list[tuple[str | None, list[float]]] = []
        wildlife_by_crop: dict[tuple[int, int], WildlifeResult] = {}
        extra_wildlife_by_crop: dict[tuple[int, int], WildlifeResult] = {}
        scene_wildlife = None
        clip_embed_ms = 0
        clip_backend = self.config.embeddings.backend.lower() == "clip"
        snapshot_mode = False
        extra_frames: dict[int, bytes] = {}

        async def index_frame(ts: int) -> bytes | None:
            # Keep the caption/recognition cache scoped to its original media window.
            if not clip_start <= ts <= clip_end:
                return extra_frames.get(ts)
            if ts not in frame_cache:
                frame_cache[ts] = await self._extract_frame(mp4_bytes, (ts - clip_start) / 1000.0)
            return frame_cache[ts]

        if self.config.embeddings.enabled:
            index_limit = max(0, self.config.embeddings.max_objects_per_event)
            existing_candidates, snapshot_candidates = self._rank_index_candidates(body, start_ms, end_ms)
            # Keep optional out-of-window exports bounded so the main caption callback keeps headroom.
            extra_budget = min(
                _INDEX_EXPORT_TOTAL_TIMEOUT_S,
                max(0.0, job.deadline - time.monotonic() - _INDEX_EXPORT_HEADROOM_S),
            )
            extra_deadline = time.monotonic() + extra_budget

            async def resolve_candidates(
                candidates: Sequence[tuple[int, int, tuple[float, float, float, float], str | None]],
                mode: str,
            ) -> tuple[list[tuple[int, int, tuple[float, float, float, float], str | None]], dict[int, bytes]]:
                if not candidates or index_limit == 0:
                    return [], {}
                primary = list(candidates[:index_limit])
                reserve = list(candidates[index_limit:])
                if not (clip_backend or mode == "snapshot"):
                    return primary, {}
                out_ts = sorted({ts for _, ts, _, _ in primary if not clip_start <= ts <= clip_end})
                fetched = await self._fetch_extra_index_frames(
                    base_media_url, out_ts, event_id, deadline=extra_deadline
                )
                kept = [t for t in primary if clip_start <= t[1] <= clip_end or t[1] in fetched]
                if len(kept) < index_limit and reserve:
                    for cand in reserve:
                        if clip_start <= cand[1] <= clip_end or cand[1] in fetched:
                            kept.append(cand)
                            if len(kept) >= index_limit:
                                break
                return kept, fetched

            active_candidates: Sequence[tuple[int, int, tuple[float, float, float, float], str | None]] = (
                existing_candidates
            )
            targets, extra_frames = await resolve_candidates(existing_candidates, "existing")
            if not targets and index_limit > 0 and snapshot_candidates:
                snapshot_mode = True
                active_candidates = snapshot_candidates
                targets, extra_frames = await resolve_candidates(snapshot_candidates, "snapshot")
            for tracker, ts, region, kind in targets:
                by_ts.setdefault(ts, []).append((tracker, region, kind))
            extra_frames = {ts: frame for ts, frame in extra_frames.items() if ts in by_ts}
            if LOG.isEnabledFor(logging.DEBUG):
                if len(active_candidates) > index_limit:
                    LOG.debug(
                        "recognizeKeyFrames indexing event=%s cam=%s capped=%d max_objects_per_event=%d",
                        event_id, camera_id, len(active_candidates) - index_limit, index_limit,
                    )
                mode_label = "snapshot" if snapshot_mode else "existing"
                LOG.debug(
                    "recognizeKeyFrames indexing event=%s cam=%s selected=%s outside_window=%d",
                    event_id, camera_id, [(tr, ts, kind, mode_label) for tr, ts, _, kind in targets],
                    sum(not clip_start <= ts <= clip_end for _, ts, _, _ in targets),
                )

            if clip_backend:
                t_clip_start = time.monotonic()
                timestamped_queries: list[tuple[int, str | None, list[float]]] = []
                existing_by_class: Counter[str] = Counter()
                existing_ts_by_class: dict[str, set[int]] = {}
                for ts, objs in sorted(by_ts.items()):
                    frame = await index_frame(ts)
                    if frame is None:
                        continue
                    vectors = await self.embedder.embed_image_crops(frame, [o[1] for o in objs])
                    clip_vectors_by_ts[ts] = vectors
                    for (tracker, region, kind), vec in zip(objs, vectors, strict=True):
                        usable_region = _is_usable_context_region(region)
                        if (kind or "").lower() == "animal" and len(vec) == CLIP_DIM and usable_region:
                            if match := await self._classify_animal(vec):
                                if clip_start <= ts <= clip_end:
                                    wildlife_by_crop[tracker, ts] = match
                                else:
                                    extra_wildlife_by_crop[tracker, ts] = match
                        if usable_region:
                            timestamped_queries.append((ts, kind, vec))
                            if kind:
                                k = kind.lower()
                                existing_by_class[k] += 1
                                existing_ts_by_class.setdefault(k, set()).add(ts)
                if self.config.vision.cross_camera_context_seconds > 0 and frame_cache:
                    extra_regions = _collect_extra_context_regions(
                        body,
                        list(frame_cache),
                        clip_start=clip_start,
                        clip_end=clip_end,
                        existing_by_class=existing_by_class,
                        existing_ts_by_class=existing_ts_by_class,
                    )
                    for ts, items in sorted(extra_regions.items()):
                        extra_vecs = await self.embedder.embed_image_crops(
                            frame_cache[ts], [region for region, _k in items]
                        )
                        for (_region, kind), vec in zip(items, extra_vecs, strict=True):
                            timestamped_queries.append((ts, kind, vec))
                timestamped_queries.sort(key=lambda item: item[0])
                query_embeddings = [(kind, vec) for _ts, kind, vec in timestamped_queries]
                # Indexing may select only person/vehicle thumbnails in a mixed event.
                # Use the best remaining animal ROI, or the scene if Protect sent only a trigger.
                fallback_animal = False
                if not any(t[3] == "animal" and t[1] in clip_vectors_by_ts for t in targets):
                    animal_roi = max(
                        (r for source in ("thumbnailMeta", "roiMeta")
                         for r in extract_meta_regions(body.get(source))
                         if (r[3] or "").lower() == "animal" and clip_start <= r[1] <= clip_end),
                        key=lambda r: r[4], default=None,
                    )
                    if animal_roi:
                        _, ts, coord, _, _ = animal_roi
                        region = _pad_xywh_1000(coord)
                        if _is_usable_context_region(region):
                            if ts not in frame_cache:
                                frame_cache[ts] = await self._extract_frame(mp4_bytes, (ts - clip_start) / 1000)
                            [vec] = await self.embedder.embed_image_crops(frame_cache[ts], [region])
                            scene_wildlife = await self._classify_animal(vec)
                    else:
                        fallback_animal = "animal" in (body.get("smartDetectTypes") or [])
                needs_context = (
                    not clip_vectors_by_ts
                    and not query_embeddings
                    and self.config.vision.cross_camera_context_seconds > 0
                )
                if (needs_context or fallback_animal) and vlm_frames:
                    mid_frame = vlm_frames[len(vlm_frames) // 2]
                    [full_vec] = await self.embedder.embed_image_crops(mid_frame, [(0.0, 0.0, 1.0, 1.0)])
                    if needs_context:
                        query_embeddings.append((None, full_vec))
                    if fallback_animal:
                        scene_wildlife = await self._classify_animal(full_vec)
                clip_embed_ms = round((time.monotonic() - t_clip_start) * 1000)

        # Local face recognition on full-resolution frames: Protect's best person thumbnails
        # first (usually the clearest face), then the VLM motion frames.
        person_target_ts = [ts for _tr, ts, _r, kind in targets if kind == "person"]
        face_result = await self._scan_faces(
            body,
            frame_cache,
            clip_start=clip_start,
            clip_end=clip_end,
            priority_ts=[*person_target_ts, *chosen],
        )
        self._log_face_result(event_id, camera_id, face_result)
        t_lpr_start = time.monotonic()
        plate_result = await self._scan_plates(
            body,
            frame_cache,
            mp4_bytes,
            clip_start=clip_start,
            clip_end=clip_end,
            fallback_ts=chosen,
        )
        lpr_total_ms = round((time.monotonic() - t_lpr_start) * 1000)
        if plate_result is not None and plate_result.plates:
            LOG.info(
                "LPR event=%s cam=%s plates=%s (%d frames, %dms)",
                event_id,
                camera_id,
                [f"{p.text}:{p.confidence:.2f}" for p in plate_result.plates],
                plate_result.frames_scanned,
                lpr_total_ms,
            )
        native_identities = extract_native_identities(body, known_vehicles=self.config.vehicles)
        direct_identities = self._merge_identities(
            native_identities,
            face_result.identities if face_result else [],
            self._plate_identities(plate_result),
        )
        # Context can now include crops beyond the main clip (including boundary thumbnails),
        # so count every tracker across that span before propagating an identity.
        if extra_frames:
            tracker_start = min(start_ms, *extra_frames)
            tracker_end = max(end_ms, *extra_frames)
        else:
            tracker_start, tracker_end = clip_start, clip_end
        class_trackers = count_class_trackers(body, tracker_start, tracker_end)
        person_trackers = count_person_trackers(body, tracker_start, tracker_end)
        has_unknown_face = bool(face_result and face_result.unknown_quality_faces)
        # Only unambiguous single-person events may seed cross-camera person identity propagation.
        person_identities = [i for i in direct_identities if i.kind == "person"]
        vehicle_identities = [i for i in direct_identities if i.kind == "vehicle"]
        seed_identities: tuple[str, ...] = (
            (person_identities[0].name,)
            if len(person_identities) == 1 and person_trackers <= 1 and not has_unknown_face
            else ()
        )
        identities: list[Identity] = list(direct_identities)

        # Run VLM for rich description + tags + attributes.
        # Build context hint and record sightings inside the VLM gate so back-to-back queued
        # events across cameras immediately see each other's completed descriptions.
        description_is_english = not self.config.vision.localized_description_language
        vlm_result = VisionResult(description="", tags=[], attributes={})
        t_vlm_start = time.monotonic()
        wildlife_by_crop, clip_wildlife = consolidate_wildlife_crops(wildlife_by_crop, scene_wildlife)
        extra_wildlife_by_crop, extra_wildlife_species = consolidate_wildlife_crops(extra_wildlife_by_crop)
        trigger_objects = extract_trigger_objects(body)
        if clip_wildlife:
            if "animal" not in trigger_objects:
                trigger_objects.append("animal")
            LOG.info(
                "Wildlife CLIP event=%s cam=%s matches=%s",
                event_id,
                camera_id,
                [
                    f"{w.species}:{w.confidence:.3f}"
                    + (f"(+{w.margin:.3f}>{w.runner_up})" if w.runner_up else "")
                    for w in clip_wildlife.values()
                ],
            )
        has_animal_detection = bool(
            clip_wildlife
            or wildlife_by_crop
            or "animal" in trigger_objects
            or any((t[3] or "").lower() == "animal" for t in targets)
        )
        detected_types = sorted(event_detection_types(body).union(trigger_objects))
        skip_reason = self._caption_skip_reason(camera_id, detected_types)
        if self.vision.enabled and skip_reason is None:
            async with self._vlm_gate.caption(camera_id, event_id) as slot:
                hint, matched_episodes = self._build_context_hint_with_episodes(
                    camera_id=camera_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    queries=query_embeddings,
                    trigger_objects=trigger_objects,
                )
                if clip_wildlife:
                    labels = [
                        w.species + (" (predator)" if w.is_predator else " (non-predator)")
                        for w in clip_wildlife.values()
                    ]
                    hint = (
                        f"{hint} Animal crop classifier suggests {', '.join(labels)} "
                        "(verify visually and ignore if a different species is visible)."
                    ).strip()
                propagated_person: Identity | None = None
                prop_person_origin: tuple[int, float] | None = None
                propagated_vehicle: Identity | None = None
                prop_vehicle_origin: tuple[int, float] | None = None
                if not any(i.kind == "person" for i in identities):
                    found_p = self._find_identity_propagation_with_origin(
                        camera_id=camera_id,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        queries=query_embeddings,
                        person_trackers=person_trackers,
                        face_result=face_result,
                        class_trackers=class_trackers,
                    )
                    if found_p is not None:
                        propagated_person, p_origin_ms, p_origin_rec = found_p
                        prop_person_origin = (p_origin_ms, p_origin_rec)
                        if face_result is None and self.faces_active:
                            # Vehicle-only events skip the initial face scan; run a targeted
                            # face check on the decoded vehicle frames before inheriting a name
                            # so a different driver visible behind the windshield can block or
                            # supersede the inherited identity.
                            face_result = await self._scan_faces_for_vehicle_propagation(
                                body,
                                frame_cache,
                                clip_start=clip_start,
                                clip_end=clip_end,
                                priority_ts=chosen,
                            )
                            self._log_face_result(event_id, camera_id, face_result)
                            if face_result is not None and face_result.identities:
                                direct_identities = self._merge_identities(
                                    direct_identities, face_result.identities
                                )
                                person_identities = [
                                    i for i in direct_identities if i.kind == "person"
                                ]
                                has_unknown_face = bool(face_result.unknown_quality_faces)
                                seed_identities = (
                                    (person_identities[0].name,)
                                    if len(person_identities) == 1
                                    and person_trackers <= 1
                                    and not has_unknown_face
                                    else ()
                                )
                                identities = self._merge_identities(
                                    identities, face_result.identities
                                )
                                propagated_person = None
                                prop_person_origin = None
                            elif face_result is not None and face_result.unknown_quality_faces:
                                has_unknown_face = True
                                propagated_person = None
                                prop_person_origin = None
                        if propagated_person is not None:
                            identities = [*identities, propagated_person]
                if not any(i.kind == "vehicle" for i in identities):
                    found_v = self._find_vehicle_identity_propagation_with_origin(
                        camera_id=camera_id,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        queries=query_embeddings,
                        class_trackers=class_trackers,
                    )
                    if found_v is not None:
                        propagated_vehicle, v_origin_ms, v_origin_rec = found_v
                        prop_vehicle_origin = (v_origin_ms, v_origin_rec)
                        identities = [*identities, propagated_vehicle]
                vlm_result = await self._vlm_gate.describe_caption(
                    slot,
                    partial(
                        self.vision.describe,
                        vlm_frames,
                        camera_id=camera_id,
                        frame_offsets_s=vlm_offsets,
                        hint=hint,
                        people=[i.prompt_label() for i in identities],
                        focus_objects=trigger_objects,
                    ),
                )
                vlm_result = self._sanitize_vlm_names(vlm_result, {i.name for i in identities})
                # Drop tentative (low-CLIP cross-view) propagated identities unless the VLM
                # visually corroborated them by using the name in the caption.
                identities = [
                    i
                    for i in identities
                    if not i.tentative or name_mentioned(vlm_result.description, i.name)
                ]

                cam_label = self._camera_label(camera_id)
                now_mono = time.monotonic()
                event_origin_ms = end_ms or start_ms
                linked_for_sightings: list[_LinkedIdentity] = []
                if len(person_identities) == 1 and person_trackers <= 1 and not has_unknown_face:
                    p0 = person_identities[0]
                    linked_for_sightings.append(
                        _LinkedIdentity(
                            identity=Identity(
                                name=p0.name,
                                source=p0.source,
                                similarity=p0.similarity,
                                from_camera=cam_label,
                                kind="person",
                            ),
                            origin_ms=event_origin_ms,
                            origin_recorded_at=now_mono,
                            direct=True,
                        )
                    )
                elif (
                    propagated_person is not None
                    and propagated_person in identities
                    and not propagated_person.tentative
                    and prop_person_origin is not None
                ):
                    linked_for_sightings.append(
                        _LinkedIdentity(
                            identity=propagated_person,
                            origin_ms=prop_person_origin[0],
                            origin_recorded_at=prop_person_origin[1],
                            direct=False,
                        )
                    )

                if len(vehicle_identities) == 1 and class_trackers.get("vehicle", 0) <= 1:
                    v0 = vehicle_identities[0]
                    linked_for_sightings.append(
                        _LinkedIdentity(
                            identity=Identity(
                                name=v0.name,
                                source=v0.source,
                                similarity=v0.similarity,
                                from_camera=cam_label,
                                kind="vehicle",
                                plate=v0.plate,
                            ),
                            origin_ms=event_origin_ms,
                            origin_recorded_at=now_mono,
                            direct=True,
                        )
                    )
                elif (
                    propagated_vehicle is not None
                    and propagated_vehicle in identities
                    and not propagated_vehicle.tentative
                    and prop_vehicle_origin is not None
                ):
                    linked_for_sightings.append(
                        _LinkedIdentity(
                            identity=propagated_vehicle,
                            origin_ms=prop_vehicle_origin[0],
                            origin_recorded_at=prop_vehicle_origin[1],
                            direct=False,
                        )
                    )

                # Never merge into an episode that already holds a conflicting direct identity.
                safe_episodes = {
                    cls: ep
                    for cls, ep in matched_episodes.items()
                    if not self._episode_has_conflicting_direct_identity(ep, direct_identities)
                }
                redact_vehicle_names = [
                    val
                    for v in identities
                    if v.kind == "vehicle"
                    for val in (v.name, v.plate)
                    if val
                ]
                face_in_veh = _face_inside_vehicle_boxes(face_result, body, clip_start, clip_end)

                reconciled_wildlife = reconcile_wildlife_with_vlm(
                    clip_species=clip_wildlife,
                    by_crop=wildlife_by_crop,
                    description=vlm_result.description,
                    vlm_tags=vlm_result.tags,
                    vision_enabled=True,
                    has_animal_detection=has_animal_detection,
                    vocab=self.vocab,
                    vlm_animals=vlm_result.animals,
                    vlm_subjects=vlm_result.subjects,
                    description_is_english=description_is_english,
                )
                for species in reconciled_wildlife.append_species:
                    vlm_result.description = (
                        f"{vlm_result.description} Detected animal: {species}."
                    ).strip()

                self._record_sightings(
                    camera_id=camera_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    description=vlm_result.description,
                    queries=query_embeddings,
                    tags=vlm_result.tags,
                    attributes=vlm_result.attributes,
                    identities=seed_identities,
                    event_id=event_id,
                    episode_ids=safe_episodes,
                    linked_identities=linked_for_sightings,
                    redact_vehicle_names=redact_vehicle_names,
                    face_inside_vehicle=face_in_veh,
                    person_count=person_trackers,
                    class_trackers=class_trackers,
                    trigger_objects=trigger_objects,
                    subjects=vlm_result.subjects,
                    animals=reconciled_wildlife.vlm_species or tuple(reconciled_wildlife.species),
                    vehicle_interaction=vlm_result.vehicle_interaction,
                )
        else:
            if skip_reason is not None:
                self._record_caption_skip(job, skip_reason, detected_types)
            reconciled_wildlife = reconcile_wildlife_with_vlm(
                clip_species=clip_wildlife,
                by_crop=wildlife_by_crop,
                description=vlm_result.description,
                vlm_tags=vlm_result.tags,
                vision_enabled=False,
                has_animal_detection=has_animal_detection,
                vocab=self.vocab,
            )
            for species in reconciled_wildlife.append_species:
                vlm_result.description = (
                    f"{vlm_result.description} Detected animal: {species}."
                ).strip()
        self._remember_event_identities(event_id, identities)
        infer_txt_ms = round((time.monotonic() - t_vlm_start) * 1000)

        if reconciled_wildlife.overridden_clip:
            LOG.info(
                "Wildlife reconciled event=%s cam=%s: discarded CLIP %s in favor of VLM %s",
                event_id,
                camera_id,
                list(reconciled_wildlife.overridden_clip),
                list(reconciled_wildlife.vlm_species) or ["(none)"],
            )
        wildlife_species = dict(reconciled_wildlife.species)
        for species, match in extra_wildlife_species.items():
            prev = wildlife_species.get(species)
            if prev is None or match.confidence > prev.confidence:
                wildlife_species[species] = match
        wildlife_by_crop = {**reconciled_wildlife.by_crop, **extra_wildlife_by_crop}

        # Map VLM output onto Protect's 5,375-tag ramTags vocabulary
        # An explicitly empty scene can still mention "person" in a negation or carry a person ROI.
        exclude_tags = ("person",) if vlm_result.subjects == [] else ()
        scene_ram_tags = self.vocab.map_event_tags(
            exclude_tags=exclude_tags,
            candidate_tags=vlm_result.tags,
            attributes=vlm_result.attributes,
            description=vlm_result.description,
            mine_description=description_is_english,
        )

        for match in wildlife_species.values():
            _add_wildlife_tags(scene_ram_tags, match)

        # Package detected object embeddings & snapshots for Find Anything
        t_tag_start = time.monotonic()
        thumbnail_tags: list[dict[str, Any]] = []
        key_moment_tags: list[dict[str, Any]] = []
        snapshot_images: list[tuple[str, bytes]] = []

        if scene_ram_tags:
            key_moment_tags.append({"keyMomentMs": primary_key_moment_ms, "tags": scene_ram_tags})

        if self.config.embeddings.enabled and targets:
            distinct_kinds = {t[3] for t in targets if t[3]}
            if wildlife_species:
                distinct_kinds.add("animal")
            single_class_scene = len(distinct_kinds) <= 1

            text_vec: list[float] | None = None
            for ts, objs in sorted(by_ts.items()):
                snapshot_frame = None
                if snapshot_mode:
                    snapshot_frame = await index_frame(ts)
                    if snapshot_frame is None:
                        continue

                if clip_backend:
                    if ts not in clip_vectors_by_ts:
                        continue
                    vectors = clip_vectors_by_ts[ts]
                else:
                    if text_vec is None:
                        text_vec = await self.embedder.embed_text(
                            vlm_result.description
                            or " ".join(vlm_result.tags)
                            or " ".join(detected_types)
                            or "motion"
                        )
                    vectors = [text_vec for _ in objs]

                in_caption_window = clip_start <= ts <= clip_end
                pil_frame: Image.Image | None = None
                for (tracker, region, kind), vec in zip(objs, vectors, strict=True):
                    emb = [round(v, 6) for v in vec]
                    obj_attrs = (
                        _filter_attributes_for_object(vlm_result.attributes, kind)
                        if in_caption_window
                        else {}
                    )
                    obj_tags = self.vocab.map_event_tags(
                        exclude_tags=exclude_tags,
                        candidate_tags=vlm_result.tags if (in_caption_window and single_class_scene) else None,
                        attributes=obj_attrs,
                        description=vlm_result.description if (in_caption_window and single_class_scene) else "",
                        object_class=kind,
                        mine_description=description_is_english,
                    )
                    if match := wildlife_by_crop.get((tracker, ts)):
                        _add_wildlife_tags(obj_tags, match)
                    elif in_caption_window and (kind or "").lower() == "animal" and len(wildlife_species) == 1:
                        _add_wildlife_tags(obj_tags, next(iter(wildlife_species.values())))
                    if not snapshot_mode:
                        thumbnail_tags.append(
                            {
                                "keyMomentMs": ts,
                                "tags": obj_tags,
                                "trackerID": tracker,
                                "imgEmbed": emb,
                                **self._thumbnail_reid(kind, vec),
                            }
                        )
                    else:
                        if pil_frame is None:
                            assert snapshot_frame is not None
                            pil_frame = Image.open(BytesIO(snapshot_frame)).convert("RGB")
                        w, h = pil_frame.size
                        crop = pil_frame.crop(
                            (
                                int(region[0] * w),
                                int(region[1] * h),
                                max(int(region[0] * w) + 1, round(region[2] * w)),
                                max(int(region[1] * h) + 1, round(region[3] * h)),
                            )
                        )
                        crop.thumbnail((512, 512))
                        buf = BytesIO()
                        crop.save(buf, format="JPEG", quality=85)
                        snap_name = f"{tracker}.jpg"
                        key_moment_tags.append(
                            {
                                "keyMomentMs": ts,
                                "tags": obj_tags,
                                "imgEmbed": emb,
                                "searchSnapshots": [
                                    {
                                        "clockBestMonotonic": ts,
                                        "clockBestWall": ts,
                                        "smartDetectHeatmap": "",
                                        "smartDetectSnapshot": snap_name,
                                        "smartDetectSnapshotName": snap_name,
                                        "smartDetectSnapshotType": kind or "person",
                                        "trackerID": tracker,
                                    }
                                ],
                            }
                        )
                        snapshot_images.append((str(tracker), buf.getvalue()))

        infer_tag_ms = clip_embed_ms + round((time.monotonic() - t_tag_start) * 1000)
        total_ms = round((time.monotonic() - started) * 1000)

        ram_payload: dict[str, Any] = {
            "cameraId": camera_id,
            "eventId": event_id,
            "description": vlm_result.description,
            "status": "success",
            "keyMomentsTags": key_moment_tags,
            "inferBoxMs": 0,
            "inferTagMs": infer_tag_ms,
            "inferTxtMs": infer_txt_ms,
            "preProcessMs": max(0, total_ms - infer_txt_ms - infer_tag_ms),
            "timeElapsedMs": total_ms,
        }
        if thumbnail_tags:
            ram_payload["thumbnailTags"] = thumbnail_tags

        indexed_objects = len(thumbnail_tags) + len(snapshot_images)
        extra_parts: dict[str, dict[str, Any]] = {}

        # Native Protect Face Recognition (AI Key supportFaceRecognition): reuse the faces already
        # embedded above (no second inference) and attach a "face" part + per-face JPEGs.
        native_faces = self._build_native_face_part(
            body, face_result, camera_id=camera_id, event_id=event_id,
            clip_start=clip_start, clip_end=clip_end,
        )
        if native_faces is not None:
            face_payload, face_images = native_faces
            extra_parts["face"] = face_payload
            snapshot_images.extend(face_images)

        # Native Protect License Plate Recognition (AI Key supportLicensePlateRecognition):
        # attach an "lpr" part + cropped plate JPEGs (920_000+ tracker range).
        if (
            plate_result is not None
            and plate_result.plates
            and self.config.lpr.native_protect
            and (body.get("ramType") == "videoWithRecognition" or body.get("vehicleMeta"))
        ):
            vehicle_tids = {p.vehicle_tracker_id for p in plate_result.plates}
            vlm_vehicle_attrs = vehicle_attrs_from_vlm(vlm_result.attributes)
            # VLM colour/type describe the scene, so only attach them to a lone vehicle.
            vehicle_attrs = (
                {next(iter(vehicle_tids)): vlm_vehicle_attrs}
                if len(vehicle_tids) == 1 and None not in vehicle_tids and vlm_vehicle_attrs
                else None
            )
            lpr_payload, lpr_images = build_lpr_inference_payload(
                camera_id,
                event_id,
                plate_result.plates,
                infer_ms=plate_result.infer_ms,
                pre_process_ms=max(0, lpr_total_ms - plate_result.infer_ms),
                elapsed_ms=lpr_total_ms,
                vehicle_attrs=vehicle_attrs,
            )
            if lpr_images:
                extra_parts["lpr"] = lpr_payload
                snapshot_images.extend(lpr_images)

        if "lpr" in extra_parts and LOG.isEnabledFor(logging.DEBUG):
            # Logged before delivery so a callback Protect rejects still shows its payload.
            LOG.debug(
                "LPR callback event=%s cam=%s payload=%s",
                event_id, camera_id,
                json.dumps(extra_parts["lpr"], separators=(",", ":"), ensure_ascii=False),
            )
        if extra_parts:
            callback = self._post_ram_callback(
                job.res_url, ram_payload, images=snapshot_images, extra_json_parts=extra_parts
            )
        else:
            callback = self._post_ram_callback(job.res_url, ram_payload, images=snapshot_images)
        delivered = await self._deliver_event_caption(job, callback)
        if LOG.isEnabledFor(logging.DEBUG):
            _log_index_callback(job, ram_payload, delivered)
        if not delivered:
            indexed_objects = 0
        elif "lpr" in extra_parts:
            self.lpr_uploads += 1

        tag_names = [t["tag"] for t in scene_ram_tags]
        identity_dicts = [i.to_dict() for i in identities]
        if skip_reason is None:
            LOG.info(
                "Captioned event=%s cam=%s in %.1fs (%d frames): %r tags=%s (indexed=%d)%s",
                event_id,
                camera_id,
                total_ms / 1000.0,
                len(vlm_frames),
                vlm_result.description,
                tag_names[:8],
                indexed_objects,
                f" identities={[f'{i.name}({i.source})' for i in identities]}" if identities else "",
            )
            self.caption_count += 1
            self.caption_total_ms += total_ms
            self.last_caption_ms = total_ms
        now_ms = int(time.time() * 1000)
        cam_name = self._camera_label(camera_id)
        event_record: dict[str, Any] = {
            "timestamp": now_ms,
            "cameraId": camera_id,
            "cameraName": cam_name,
            "eventId": event_id,
            "description": vlm_result.description,
            "tags": tag_names,
            "attributes": vlm_result.attributes,
            "identities": identity_dicts,
            "faces": face_result.to_dict() if face_result else None,
            "plates": plate_result.to_dict() if plate_result else None,
            "indexedObjects": indexed_objects,
            "protectCallbackDelivered": delivered,
            "elapsedMs": total_ms,
        }
        if wildlife_species:
            event_record["wildlife"] = [{"species": w.species, "isPredator": w.is_predator}
                                       for w in wildlife_species.values()]
        if skip_reason is not None:
            event_record["captionSkipped"] = skip_reason
        self.recent_events.appendleft(event_record)
        await self.record_activity(
            {**event_record, "kind": "caption"},
            worker_event=True,
            thumb_jpeg=self._pick_activity_thumb(face_result, plate_result),
        )
        await self.notifier.notify(
            camera_id=camera_id,
            event_id=event_id,
            description=vlm_result.description,
            tags=tag_names,
            attributes=vlm_result.attributes,
            identities=identity_dicts,
        )

    async def _run_describe_image(self, job: _QueuedJob) -> None:
        started = time.monotonic()
        body = job.payload
        camera_id = str(body["camera"])
        event_id = str(body["event"])
        start_ms = int(body.get("start") or body.get("keyMoment") or 0)
        end_ms = int(body.get("end") or start_ms)
        if LOG.isEnabledFor(logging.DEBUG):
            _log_index_metadata(job, start_ms, end_ms)
            LOG.debug("describeImage indexing event=%s cam=%s selected=[] (caption only)", event_id, camera_id)
        img_bytes = await self._fetch_bytes(self._resolve_controller_url(str(body["reqUrl"])))
        query_embeddings: list[tuple[str | None, list[float]]] = []
        if (
            self.config.embeddings.enabled
            and self.config.embeddings.backend == "clip"
            and self.config.vision.cross_camera_context_seconds > 0
        ):
            [full_vec] = await self.embedder.embed_image_crops(img_bytes, [(0.0, 0.0, 1.0, 1.0)])
            query_embeddings.append((None, full_vec))
        face_result = (
            await self._scan_faces_images([img_bytes]) if event_may_contain_people(body) else None
        )
        self._log_face_result(event_id, camera_id, face_result)
        identities = self._merge_identities(
            extract_native_identities(body, known_vehicles=self.config.vehicles),
            face_result.identities if face_result else [],
        )
        self._remember_event_identities(event_id, identities)
        description_is_english = not self.config.vision.localized_description_language
        vlm_result = VisionResult(description="", tags=[], attributes={})
        describe_wildlife = None
        trigger_objects = extract_trigger_objects(body)
        detected_types = sorted(event_detection_types(body))
        skip_reason = self._caption_skip_reason(camera_id, detected_types)
        if skip_reason is not None:
            self._record_caption_skip(job, skip_reason, detected_types)
        elif self.vision.enabled:
            has_unknown_face = bool(face_result and face_result.unknown_quality_faces)
            person_identities = [i for i in identities if i.kind == "person"]
            vehicle_identities = [i for i in identities if i.kind == "vehicle"]
            seed_identities: tuple[str, ...] = (
                (person_identities[0].name,)
                if len(person_identities) == 1 and not has_unknown_face
                else ()
            )
            async with self._vlm_gate.caption(camera_id, event_id) as slot:
                hint, matched_episodes = self._build_context_hint_with_episodes(
                    camera_id=camera_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    queries=query_embeddings,
                    trigger_objects=trigger_objects,
                )
                vlm_result = await self._vlm_gate.describe_caption(
                    slot,
                    partial(
                        self.vision.describe,
                        [img_bytes],
                        camera_id=camera_id,
                        hint=hint,
                        people=[i.prompt_label() for i in identities],
                        focus_objects=trigger_objects,
                    ),
                )
                vlm_result = self._sanitize_vlm_names(vlm_result, {i.name for i in identities})
                cam_label = self._camera_label(camera_id)
                now_mono = time.monotonic()
                event_origin_ms = end_ms or start_ms
                linked_for_sightings: list[_LinkedIdentity] = []
                if len(person_identities) == 1 and not has_unknown_face:
                    p0 = person_identities[0]
                    linked_for_sightings.append(
                        _LinkedIdentity(
                            identity=Identity(
                                name=p0.name,
                                source=p0.source,
                                similarity=p0.similarity,
                                from_camera=cam_label,
                                kind="person",
                            ),
                            origin_ms=event_origin_ms,
                            origin_recorded_at=now_mono,
                            direct=True,
                        )
                    )
                if len(vehicle_identities) == 1:
                    v0 = vehicle_identities[0]
                    linked_for_sightings.append(
                        _LinkedIdentity(
                            identity=Identity(
                                name=v0.name,
                                source=v0.source,
                                similarity=v0.similarity,
                                from_camera=cam_label,
                                kind="vehicle",
                                plate=v0.plate,
                            ),
                            origin_ms=event_origin_ms,
                            origin_recorded_at=now_mono,
                            direct=True,
                        )
                    )
                redact_vehicle_names = [
                    val
                    for v in identities
                    if v.kind == "vehicle"
                    for val in (v.name, v.plate)
                    if val
                ]
                describe_wildlife = (
                    reconcile_wildlife_with_vlm(
                        clip_species={},
                        by_crop={},
                        description=vlm_result.description,
                        vlm_tags=vlm_result.tags,
                        vision_enabled=True,
                        has_animal_detection=True,
                        vocab=self.vocab,
                        vlm_animals=vlm_result.animals,
                        vlm_subjects=vlm_result.subjects,
                        description_is_english=description_is_english,
                    )
                    if vlm_result.animals
                    else None
                )
                if describe_wildlife is not None:
                    for species in describe_wildlife.append_species:
                        vlm_result.description = (
                            f"{vlm_result.description} Detected animal: {species}."
                        ).strip()
                self._record_sightings(
                    camera_id=camera_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    description=vlm_result.description,
                    queries=query_embeddings,
                    tags=vlm_result.tags,
                    attributes=vlm_result.attributes,
                    identities=seed_identities,
                    event_id=event_id,
                    episode_ids=matched_episodes,
                    linked_identities=linked_for_sightings,
                    redact_vehicle_names=redact_vehicle_names,
                    trigger_objects=trigger_objects,
                    subjects=vlm_result.subjects,
                    animals=describe_wildlife.vlm_species if describe_wildlife else (),
                    class_trackers=count_class_trackers(body, start_ms, end_ms),
                    vehicle_interaction=vlm_result.vehicle_interaction,
                )
        ram_tags = self.vocab.map_event_tags(
            candidate_tags=vlm_result.tags,
            attributes=vlm_result.attributes,
            description=vlm_result.description,
            mine_description=description_is_english,
        )
        if self.vision.enabled and describe_wildlife is not None:
            for match in describe_wildlife.species.values():
                _add_wildlife_tags(ram_tags, match)
        elapsed_ms = round((time.monotonic() - started) * 1000)
        payload = {
            "cameraId": camera_id,
            "eventId": str(body["event"]),
            "description": vlm_result.description,
            "status": "success",
            "keyMomentsTags": (
                [{"keyMomentMs": int(body.get("keyMoment", body.get("start", 0))), "tags": ram_tags}]
                if ram_tags
                else []
            ),
            "inferBoxMs": 0,
            "inferTagMs": 0,
            "inferTxtMs": elapsed_ms,
            "preProcessMs": 0,
            "timeElapsedMs": elapsed_ms,
        }
        delivered = await self._deliver_event_caption(
            job, self._post_ram_callback(job.res_url, payload)
        )
        if LOG.isEnabledFor(logging.DEBUG):
            _log_index_callback(job, payload, delivered)
        if skip_reason is None:
            self.caption_count += 1
            self.caption_total_ms += elapsed_ms
            self.last_caption_ms = elapsed_ms
        activity: dict[str, Any] = {
            "kind": "caption",
            "subtype": "image",
            "protectCallbackDelivered": delivered,
            "cameraId": camera_id,
            "cameraName": self._camera_label(camera_id),
            "eventId": event_id,
            "description": vlm_result.description,
            "tags": [t["tag"] for t in ram_tags],
            "identities": [i.to_dict() for i in identities],
            "faces": face_result.to_dict() if face_result else None,
            "elapsedMs": elapsed_ms,
        }
        if skip_reason is not None:
            activity["captionSkipped"] = skip_reason
        await self.record_activity(activity, thumb_jpeg=self._pick_activity_thumb(face_result, None))
        if skip_reason is None:
            LOG.info(
                "Described image event=%s cam=%s in %.1fs: %r",
                event_id,
                camera_id,
                elapsed_ms / 1000.0,
                vlm_result.description,
            )

    def _retro_image_url(self, entry: dict[str, Any]) -> str | None:
        """Thumbnail URL for a multipleImages entry: reqUrl if valid, else /image/<imageId>."""
        req_url = entry.get("reqUrl")
        if isinstance(req_url, str) and req_url.strip():
            try:
                return self._resolve_controller_url(req_url.strip())
            except ValueError as exc:
                LOG.warning("Ignoring retroactive reqUrl %r: %s", req_url, exc)
        image_id = entry.get("imageId")
        if isinstance(image_id, (str, int)) and not isinstance(image_id, bool) and str(image_id):
            return self._resolve_controller_url(
                f"/internal/aiprocessors/image/{quote(str(image_id), safe='')}"
            )
        return None

    async def _fetch_thumbnail(self, url: str) -> bytes | None:
        """Fetch one historical thumbnail; None (logged) when it is gone or unreachable."""
        try:
            data = await self._fetch_bytes(url)
        except MediaFetchError as exc:
            level = logging.DEBUG if exc.status in (404, 410) else logging.WARNING
            LOG.log(level, "Skipping retroactive thumbnail %s: HTTP %d", exc.path, exc.status)
            return None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.warning(
                "Skipping retroactive thumbnail %s: %s", urlsplit(url).path, _format_exc(exc)
            )
            return None
        if not data:
            LOG.debug("Skipping empty retroactive thumbnail %s", urlsplit(url).path)
            return None
        return data

    async def _embed_retro_thumbnails(self, images: list[bytes]) -> list[list[float] | None]:
        if self._retro_embed_batch is None:
            return await self._embed_thumbnails(images)

        vectors: list[list[float] | None] = []
        for start in range(0, len(images), self._retro_embed_batch):
            try:
                async with asyncio.timeout(_MACOS_RETRO_FOREGROUND_WAIT_S):
                    while True:
                        await self._live_queue_empty.wait()
                        if self.wait_for_live_detection is not None:
                            await self.wait_for_live_detection()
                        if self._live_queue_empty.is_set():
                            break
            except TimeoutError:
                # Sustained camera activity must not stall the historical event forever.
                pass
            batch = images[start : start + self._retro_embed_batch]
            vectors.extend(await self._embed_thumbnails(batch))
        return vectors

    async def _embed_thumbnails(self, images: list[bytes]) -> list[list[float] | None]:
        """Whole-image CLIP vectors, batched when the embedder supports it; None = unusable."""
        batch_fn = getattr(self.embedder, "embed_images_batch", None)
        if callable(batch_fn):
            vectors = list(await batch_fn(images))
            if len(vectors) != len(images):
                raise RuntimeError(
                    f"embed_images_batch returned {len(vectors)} vectors for {len(images)} images"
                )
            return vectors
        out: list[list[float] | None] = []
        for data in images:
            try:
                [vec] = await self.embedder.embed_image_crops(data, [(0.0, 0.0, 1.0, 1.0)])
                out.append(vec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.debug("Skipping unembeddable retroactive thumbnail: %s", _format_exc(exc))
                out.append(None)
        return out

    def _thumbnail_reid(self, kind: str | None, vec: list[float]) -> dict[str, list[float]]:
        if (
            kind == "person"
            and self.config.embeddings.backend.lower() == "clip"
            and len(vec) == CLIP_DIM
        ):
            return {"reidEmbed": project_to_reid_1024(vec)}
        return {}

    async def _run_index_images(self, job: _QueuedJob) -> None:
        """Retroactive Find Anything indexing of one historical event (ramType=multipleImages).

        Every usable thumbnail is fetched in parallel and embedded in CLIP batches.
        Missing, pruned (404/410) or corrupt thumbnails are skipped individually, and the
        success callback is always posted, since Protect closes the task only on that callback.
        """
        started = time.monotonic()
        body = job.payload
        camera_id = str(body.get("camera") or "")
        event_id = str(body.get("event") or "")
        try:
            default_ts = int(body.get("start") or 0)
        except (TypeError, ValueError):
            default_ts = 0
        raw_entries = body.get("images")
        entries = raw_entries if isinstance(raw_entries, list) else []

        candidates: list[tuple[str, int, int, dict[str, Any]]] = []
        skipped = 0
        for entry in entries:
            if not isinstance(entry, dict):
                skipped += 1
                continue
            tracker = _as_tracker_id(entry.get("trackerId"))
            url = self._retro_image_url(entry) if tracker is not None else None
            if tracker is None or url is None:
                LOG.debug(
                    "Skipping retroactive entry without valid trackerId/image (event=%s): %r",
                    event_id,
                    {k: entry.get(k) for k in ("imageId", "trackerId", "objectType")},
                )
                skipped += 1
                continue
            try:
                key_ms = int(entry.get("keyMoment") or default_ts)
            except (TypeError, ValueError):
                key_ms = default_ts
            candidates.append((url, tracker, key_ms, entry))

        limit = max(0, int(self.config.embeddings.max_objects_per_event))
        if len(candidates) > limit:
            def _conf(item: tuple[str, int, int, dict[str, Any]]) -> float:
                conf = item[3].get("confidence")
                ok = isinstance(conf, (int, float)) and not isinstance(conf, bool)
                return float(conf) if ok else 0.0

            candidates = sorted(candidates, key=_conf, reverse=True)
            skipped += len(candidates) - limit
            candidates = candidates[:limit]

        t_pre = time.monotonic()
        fetch_sem = asyncio.Semaphore(_RETRO_FETCH_CONCURRENCY)

        async def _bounded_fetch(url: str) -> bytes | None:
            async with fetch_sem:
                return await self._fetch_thumbnail(url)

        fetched = await asyncio.gather(*(_bounded_fetch(c[0]) for c in candidates))
        ready = [(c, data) for c, data in zip(candidates, fetched, strict=True) if data]
        skipped += len(candidates) - len(ready)
        pre_ms = round((time.monotonic() - t_pre) * 1000)

        t_infer = time.monotonic()
        vectors = await self._embed_retro_thumbnails([data for _c, data in ready]) if ready else []
        thumb_tags: list[dict[str, Any]] = []
        for ((_url, tracker, key_ms, entry), _data), vec in zip(ready, vectors, strict=True):
            if vec is None:
                skipped += 1
                continue
            obj_class = entry.get("objectType")
            tags = self.vocab.map_event_tags(
                attributes=protect_attributes_to_tag_inputs(entry.get("attributes")),
                object_class=str(obj_class) if obj_class else None,
            )
            thumb_tags.append(
                {
                    "keyMomentMs": key_ms,
                    "tags": tags,
                    "trackerID": tracker,
                    "imgEmbed": [round(v, 6) for v in vec],
                    **self._thumbnail_reid(obj_class, vec),
                }
            )
        infer_ms = round((time.monotonic() - t_infer) * 1000)
        elapsed_ms = round((time.monotonic() - started) * 1000)
        payload = {
            "cameraId": camera_id,
            "eventId": event_id,
            "description": "",
            "status": "success",
            "keyMomentsTags": [],
            "thumbnailTags": thumb_tags,
            "inferBoxMs": 0,
            "inferTagMs": infer_ms,
            "inferTxtMs": 0,
            "preProcessMs": max(0, elapsed_ms - infer_ms),
            "timeElapsedMs": elapsed_ms,
        }
        await self._post_ram_callback(job.res_url, payload)
        self.retro_images_indexed += len(thumb_tags)
        self.retro_images_skipped += skipped
        LOG.info(
            "Retroactively indexed event=%s cam=%s: %d thumbnail(s), %d skipped in %dms "
            "(fetch=%dms, embed=%dms)",
            event_id or "?",
            camera_id or "?",
            len(thumb_tags),
            skipped,
            elapsed_ms,
            pre_ms,
            infer_ms,
        )

    async def _run_on_demand(self, job: _QueuedJob) -> None:
        started = job.set_phase("media")
        body = job.payload
        raw_url = ""
        if isinstance(body.get("videoUrl"), str) and body["videoUrl"]:
            raw_url = body["videoUrl"]
        elif isinstance(body.get("reqUrls"), list):
            raw_url = next((str(url) for url in body["reqUrls"] if url), "")
        elif isinstance(body.get("reqUrl"), str) and body["reqUrl"]:
            raw_url = body["reqUrl"]

        resolved = self._resolve_controller_url(raw_url) if raw_url else ""
        orig_query = dict(parse_qsl(urlsplit(resolved).query))
        cam_id = str(body.get("cameraId") or body.get("camera") or orig_query.get("camera") or "")
        evt_id = str(body.get("eventId") or body.get("event") or "?")
        if not self.config.vision.allows_camera(cam_id):
            job.caption_skipped = True
            self._captions_skipped["camera"] += 1
            LOG.info("Skipping AI Summary event=%s cam=%s reason=camera", evt_id, cam_id or "?")
            job.set_phase("callback")
            await self._post_json_callback(job.res_url, {"description": _CAMERA_SUMMARY_DISABLED})
            job.set_phase(None)
            return
        if not resolved:
            raise ValueError("on_demand job provided no usable media")

        target_ts = body.get("timestamp")
        ev_start_ms = 0
        ev_end_ms = 0
        window: tuple[int, int] | None = None
        offset_s = 1.0
        try:
            start_ms = int(orig_query["start"]) if "start" in orig_query else None
            end_ms = int(orig_query["end"]) if "end" in orig_query else None
            if start_ms is not None and end_ms is not None and end_ms > start_ms:
                ev_start_ms, ev_end_ms = start_ms, end_ms
                if isinstance(target_ts, (int, float)):
                    anchor = min(max(int(target_ts), start_ms), end_ms)
                else:
                    anchor = (start_ms + end_ms) // 2
                if end_ms - start_ms > 6000:
                    w_start = max(start_ms, anchor - 2000)
                    w_end = min(end_ms, w_start + 4000)
                    w_start = max(start_ms, w_end - 4000)
                    window = (w_start, w_end)
                    eff_start, eff_end = w_start, w_end
                else:
                    eff_start, eff_end = start_ms, end_ms
                offset_s = max(0.0, (anchor - eff_start) / 1000.0)
                offset_s = min(offset_s, max(0.0, (eff_end - eff_start) / 1000.0 - 0.25))
        except (ValueError, TypeError):
            window = None
            offset_s = 1.0
        url = rewrite_export_to_mp4(resolved, window=window)
        data = await self._fetch_bytes(url)
        if data.startswith((b"\xff\xd8\xff", b"\x89PNG")):
            images = [data]
        else:
            images = [await self._extract_frame(data, offset_s)]
        if ev_start_ms == 0 and isinstance(target_ts, (int, float)):
            ev_start_ms = ev_end_ms = int(target_ts)
        query_embeddings: list[tuple[str | None, list[float]]] = []
        if (
            self.config.embeddings.enabled
            and self.config.embeddings.backend == "clip"
            and self.config.vision.cross_camera_context_seconds > 0
            and self._recent_sightings
        ):
            [full_vec] = await self.embedder.embed_image_crops(images[0], [(0.0, 0.0, 1.0, 1.0)])
            query_embeddings.append((None, full_vec))
        # Reuse identities already established for this event by recognizeKeyFrames, plus a
        # fresh face scan of the summary frame.
        face_result = await self._scan_faces_images(images)
        self._log_face_result(evt_id, cam_id or "?", face_result)
        identities = self._merge_identities(
            list(self._event_identities.get(evt_id, [])),
            face_result.identities if face_result else [],
        )
        job.set_phase("vlm_wait")
        async with self._vlm_gate.summary(evt_id):
            job.set_phase("inference")
            hint = self._build_context_hint(
                camera_id=cam_id,
                start_ms=ev_start_ms,
                end_ms=ev_end_ms,
                queries=query_embeddings,
            )
            vlm_result = await self.vision.describe(
                images,
                camera_id=cam_id,
                summary_only=True,
                hint=hint,
                people=[i.prompt_label() for i in identities],
            )
            vlm_result = self._sanitize_vlm_names(vlm_result, {i.name for i in identities})
        job.set_phase("callback")
        await self._post_json_callback(job.res_url, {"description": vlm_result.description})
        finished = job.set_phase(None)
        elapsed_ms = round((finished - started) * 1000)
        self.caption_count += 1
        self.caption_total_ms += elapsed_ms
        self.last_caption_ms = elapsed_ms
        await self.record_activity(
            {
                "kind": "caption",
                "subtype": "on_demand",
                "cameraId": cam_id,
                "cameraName": self._camera_label(cam_id) if cam_id else "",
                "eventId": evt_id,
                "description": vlm_result.description,
                "identities": [i.to_dict() for i in identities],
                "faces": face_result.to_dict() if face_result else None,
                "elapsedMs": elapsed_ms,
            },
            thumb_jpeg=self._pick_activity_thumb(face_result, None),
        )
        LOG.info(
            "On-demand AI Summary event=%s cam=%s in %.1fs: %r%s (%s)",
            evt_id,
            cam_id or "?",
            elapsed_ms / 1000.0,
            vlm_result.description,
            f" identities={[i.name for i in identities]}" if identities else "",
            job.timing_summary(finished),
        )

    async def _run_reverify(self, job: _QueuedJob) -> None:
        if (
            not self.config.embeddings.enabled
            or not self.config.embeddings.reverification
            or self.config.embeddings.backend.lower() != "clip"
        ):
            raise RuntimeError("Reverification is disabled or requires CLIP embeddings")
        started = time.monotonic()
        params = job.payload.get("params") or {}
        if self._verify_vectors is None:
            self._verify_vectors = {
                kind: await self.embedder.embed_text(prompt)
                for kind, prompt in _VERIFY_PROMPTS.items()
            }
        raw_url = self._resolve_controller_url(str(params["reqUrl"]))
        raw_query = dict(parse_qsl(urlsplit(raw_url).query))
        regions = extract_meta_regions(params.get("thumbnailMeta"))
        raw_start = int(raw_query.get("start") or (min(r[1] for r in regions) if regions else 0))
        raw_end = int(raw_query.get("end") or (max(r[1] for r in regions) if regions else raw_start))
        # Protect sets start == end for single-thumbnail reverifications, which makes its MP4
        # exporter return HTTP 404. Pad narrow windows so export succeeds reliably.
        if raw_start > 0 and raw_end - raw_start < 2000:
            clip_start = max(0, raw_start - 1500)
            clip_end = raw_end + 1500
            window: tuple[int, int] | None = (clip_start, clip_end)
        else:
            clip_start = raw_start
            window = None
        media_url = rewrite_export_to_mp4(raw_url, window=window)
        mp4_bytes = await self._fetch_bytes(media_url)
        t_pre_done = time.monotonic()

        verification_results: list[dict[str, Any]] = []
        frame_cache: dict[int, bytes] = {}
        for tracker, ts, coord, kind, _conf in regions:
            if ts not in frame_cache:
                frame_cache[ts] = await self._extract_frame(
                    mp4_bytes, max(0.0, (ts - clip_start) / 1000.0)
                )
            [img_vec] = await self.embedder.embed_image_crops(frame_cache[ts], [_pad_xywh_1000(coord, 0.1)])
            logits = {
                k: 100.0 * sum(a * b for a, b in zip(img_vec, pvec, strict=True))
                for k, pvec in self._verify_vectors.items()
            }
            peak = max(logits.values())
            weights = {k: math.exp(v - peak) for k, v in logits.items()}
            total = sum(weights.values())
            probs = {k: w / total for k, w in weights.items()}
            best = max(probs, key=lambda k: probs[k])
            orig_kind = (kind or "person").lower()
            if best == orig_kind:
                verdict, confirmed = orig_kind, True
            elif best != "background" and probs[best] >= 0.9:
                verdict, confirmed = best, False
            else:
                verdict, confirmed = "none", best != "background"
            verification_results.append(
                {
                    "thumbnailMs": ts,
                    "trackerID": tracker,
                    "objectType": orig_kind,
                    "isValidDetection": confirmed,
                    "detectedAs": verdict,
                    "detectionConfidence": round(probs[best], 4),
                }
            )
        t_infer_done = time.monotonic()
        pre_process_ms = round((t_pre_done - started) * 1000)
        infer_ms = round((t_infer_done - t_pre_done) * 1000)
        total_ms = round((t_infer_done - started) * 1000)
        camera_id = str(params.get("camera") or "")
        event_id = str(params.get("event") or "")
        await self._post_json_callback(
            job.res_url,
            {
                "action": str(job.payload.get("action") or "classify"),
                "inference_time_ms": infer_ms,
                "result": {
                    "cameraId": camera_id,
                    "eventId": event_id,
                    "verificationResults": verification_results,
                    "status": "success",
                    "preProcessMs": pre_process_ms,
                    "inferMs": infer_ms,
                    "timeElapsedMs": total_ms,
                },
            },
        )
        LOG.info(
            "Reverified event=%s cam=%s in %.1fs (%d detections: %s)",
            event_id or "?",
            camera_id or "?",
            total_ms / 1000.0,
            len(verification_results),
            [
                f"{r['objectType']}->{r['detectedAs']}({r['detectionConfidence']:.2f})"
                for r in verification_results
            ],
        )
