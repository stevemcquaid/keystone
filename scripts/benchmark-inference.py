"""Measure Keystone inference latency, CPU use, and Apple Silicon CPU energy."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import math
import os
import platform
import resource
import statistics
import sys
import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Any

import onnxruntime
from PIL import Image, ImageDraw

from keystone.aiport_coral import CoralDetector
from keystone.aiport_detector import YoloxDetector
from keystone.config import load_config
from keystone.embedder import create_embedder
from keystone.launchd import LIBSYSTEM
from keystone.vlm import VisionClient

QUERIES = ("a red car in the driveway", "a person carrying a parcel", "a dog on the sidewalk")


class _ProcessUsage(ctypes.Structure):
    # sys/resource.h, struct rusage_info_v6 on Darwin. The prefix includes the 16-byte UUID.
    _fields_ = [
        ("prefix", ctypes.c_uint64 * 42),
        ("energy_nj", ctypes.c_uint64),
        ("suffix", ctypes.c_uint64 * 15),
    ]


@cache
def _process_usage_api():
    get_usage = ctypes.CDLL(LIBSYSTEM).proc_pid_rusage
    get_usage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_ProcessUsage))
    get_usage.restype = ctypes.c_int
    return get_usage


def process_cpu_energy_joules() -> float | None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    usage = _ProcessUsage()
    if _process_usage_api()(os.getpid(), 6, ctypes.byref(usage)) == 0 and usage.energy_nj:
        return usage.energy_nj / 1e9
    return None


def sample_frames() -> list[bytes]:
    frames = []
    for offset in (0, 80, 160):
        image = Image.new("RGB", (960, 540), "#c2d8dd")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 200, 959, 539), fill="#566c55")
        draw.polygon(((470, 220), (620, 220), (950, 540), (80, 540)), fill="#5d5a5e")
        draw.rectangle((220 + offset, 300, 443 + offset, 368), fill="#b63731")
        draw.polygon(
            ((258 + offset, 300), (300 + offset, 260), (381 + offset, 260), (417 + offset, 300)),
            fill="#384652",
        )
        for x in (254, 375):
            draw.ellipse((x + offset, 344, x + offset + 49, 388), fill="#252327")
        data = BytesIO()
        image.save(data, format="JPEG", quality=90)
        frames.append(data.getvalue())
    return frames


async def measure(infer: Callable[[int], Awaitable[Any]], iterations: int) -> dict[str, Any]:
    first_start = time.perf_counter()
    await infer(0)
    first_ms = (time.perf_counter() - first_start) * 1000

    times = []
    energy_start = process_cpu_energy_joules()
    cpu_start = time.process_time()
    start = time.perf_counter()
    for i in range(iterations):
        call_start = time.perf_counter()
        await infer(i + 1)
        times.append(time.perf_counter() - call_start)
    elapsed = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start
    energy_end = process_cpu_energy_joules()
    energy = None
    if energy_start is not None and energy_end is not None and energy_end > energy_start:
        energy = energy_end - energy_start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "iterations": iterations,
        "first_call_ms": round(first_ms, 2),
        "wall_ms_p50": round(1000 * statistics.median(times), 2),
        "wall_ms_p95": round(1000 * sorted(times)[math.ceil(0.95 * iterations) - 1], 2),
        "timed_seconds": round(elapsed, 3),
        "requests_per_second": round(iterations / elapsed, 2),
        "process_cpu_ms_per_call": round(1000 * cpu_seconds / iterations, 2),
        "process_cpu_pct": round(100 * cpu_seconds / elapsed, 2),
        "process_cpu_joules_per_call": round(energy / iterations, 4) if energy is not None else None,
        "process_cpu_watts": round(energy / elapsed, 2) if energy is not None else None,
        "peak_rss_mib": round(peak_rss / (2**20 if sys.platform == "darwin" else 2**10), 2),
    }


async def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config, use_env=False)
    frames = [path.read_bytes() for path in args.image] or sample_frames()
    result = {
        "workload": args.workload,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
    }

    async with AsyncExitStack() as stack:
        if args.workload in {"clip-image", "clip-text"}:
            if cfg.embeddings.backend.lower() != "clip":
                raise ValueError("The CLIP workloads require embeddings.backend: clip.")
            embedder = create_embedder(cfg.embeddings, acceleration=cfg.acceleration)
            stack.push_async_callback(embedder.close)
            result.update(
                model=embedder.model_name,
                quantization=cfg.embeddings.quantization,
                threads=cfg.embeddings.threads,
            )
            if args.workload == "clip-image":
                result["batch_size"] = args.batch_size

                async def infer(i: int) -> None:
                    batch = [frames[(i + j) % len(frames)] for j in range(args.batch_size)]
                    vectors = await embedder.embed_images_batch(batch)
                    if any(vector is None for vector in vectors):
                        raise ValueError("CLIP could not decode an input image.")
            else:
                async def infer(i: int) -> None:
                    await embedder.embed_text(QUERIES[i % len(QUERIES)])
        elif args.workload == "detection":
            if cfg.aiport.detector_backend == "coral":
                # No fallback: a missing TPU should fail the benchmark, not time YOLOX.
                detector = CoralDetector(
                    model_dir=Path(cfg.aiport.coral_model_dir),
                    auto_download=cfg.aiport.detector_auto_download,
                    confidence_threshold=cfg.aiport.confidence_threshold,
                    device=cfg.aiport.coral_device,
                )
            else:
                detector = YoloxDetector(
                    model_dir=Path(cfg.aiport.detector_model_dir),
                    variant=cfg.aiport.detector_variant,
                    auto_download=cfg.aiport.detector_auto_download,
                    threads=cfg.aiport.detector_threads,
                    confidence_threshold=cfg.aiport.confidence_threshold,
                    acceleration=cfg.acceleration,
                )
            result.update(model=detector.variant, threads=detector.threads)

            async def infer(i: int) -> None:
                await detector.detect(frames[i % len(frames)])
        else:
            vision = VisionClient(cfg.vision)
            stack.push_async_callback(vision.close)
            frames = frames[:cfg.vision.max_frames]
            frame_offsets = list(range(len(frames)))
            result.update(model=cfg.vision.model, provider=cfg.vision.provider, frames=len(frames))

            async def infer(_i: int) -> None:
                await vision.describe(frames, frame_offsets_s=frame_offsets)

        result.update(await measure(infer, args.iterations))
        if args.workload == "clip-image":
            result["provider"] = embedder.active_provider
        elif args.workload == "clip-text":
            result["provider"] = embedder.text_active_provider
        elif args.workload == "detection":
            result["provider"] = detector.active_provider
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("clip-image", "clip-text", "detection", "caption"))
    parser.add_argument("--config", required=True, type=Path, help="Keystone YAML configuration")
    parser.add_argument("--image", action="append", type=Path, default=[], help="Local JPEG, repeatable")
    parser.add_argument("--batch-size", type=int, default=1, help="Images per CLIP request")
    parser.add_argument("--iterations", type=int, default=20, help="Timed calls after the first call")
    args = parser.parse_args()
    if args.iterations < 1 or args.batch_size < 1:
        parser.error("--iterations and --batch-size must be positive")
    print(json.dumps(asyncio.run(benchmark(args)), indent=2))


if __name__ == "__main__":
    main()
