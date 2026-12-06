# Google Coral Edge TPU for AI Port detection

The AI Port detector finds people, vehicles and animals in each analyzed frame. By default that is YOLOX on ONNX Runtime, on your CPU or GPU. With a Coral Edge TPU, Keystone runs Coral's SSD MobileNet v2 (COCO, 300×300, int8) on the accelerator instead. Tracking, zones, lines, faces and plates are unchanged.

## What was and was not measured

**No Edge TPU was available when this was written.** The Edge TPU rows below come from Google's published benchmarks, not from Keystone. The CPU rows were measured here, with the pinned models and the benchmark script's generated frames. Run the benchmark on your own hardware before relying on any figure; the commands are at the end.

Measured on a 4-vCPU Intel Xeon (2.3 GHz) container, 960×540 JPEG frames, 60 timed calls, including JPEG decode and resize:

| Detector | Runs on | p50 per frame | p95 | Process CPU per frame |
| --- | --- | ---: | ---: | ---: |
| YOLOX-M (default), 2 threads | CPU, ONNX Runtime | 289.8 ms | 433.7 ms | 629.9 ms |
| YOLOX-tiny, 2 threads | CPU, ONNX Runtime | 36.3 ms | 56.7 ms | 81.0 ms |
| SSD MobileNet v2 int8, 2 threads | CPU, TFLite (XNNPACK) | 15.8 ms | 20.6 ms | 27.6 ms |
| SSD MobileNet v2 int8, 4 threads | CPU, TFLite (XNNPACK) | 12.7 ms | 14.1 ms | 31.0 ms |
| SSD MobileNet v2 int8 | Edge TPU | not measured | | about 3.8 ms (decode and resize only, measured) plus USB or PCIe transfer |

Google's [Edge TPU benchmarks](https://coral.ai/docs/edgetpu/benchmarks/) time the model alone, in C++, for MobileNet v2 SSD at 224×224: 106 ms on a Xeon Gold 6154 CPU against 7.2 ms with the USB Accelerator on the same host, and 282 ms on a quad-core Cortex-A53 against 14 ms on the Dev Board. Keystone's model takes 300×300 input, so expect more than the published 7.2 ms.

## What that means

- **Against the default YOLOX-M, the gain is large.** Median latency drops from about 290 ms to roughly the time of one Edge TPU inference plus about 4 ms of decode, and the process stops spending about 630 ms of CPU per frame on detection. At the default 1 frame per second per camera that is more than half a core per camera saved, and ten cameras no longer saturate a small host. Part of that comes from the smaller model, not only the accelerator.
- **Against a model of the same size on a modern CPU, the gain is small.** The same int8 SSD model already runs in 12–16 ms on this Xeon. The Edge TPU matters most on weak CPUs (a Raspberry Pi class board took 282 ms in Google's table) and on hosts where the CPU is busy with CLIP, faces or transcription.
- **Accuracy is lower.** SSD MobileNet v2 scores about 22 mAP on COCO; YOLOX-M scores about 47. Expect more missed small or distant objects and more false positives. `aiport.confidence_threshold` applies to both backends but the score scales differ, so re-tune it. Keep YOLOX if detection quality matters more than CPU headroom.
- **Only the AI Port detector moves to the TPU.** Faces, plates, CLIP and speech stay on the CPU or GPU.

## Setup

1. Install Google's runtime library: `libedgetpu1-std` from the [Coral apt repository](https://coral.ai/docs/accelerator/get-started/#1-install-the-edge-tpu-runtime), or a community build for current kernels. Use `libedgetpu1-max` only with adequate cooling.
2. Install Keystone with the TensorFlow Lite runtime: `pip install 'keystone[coral]'`.
3. Give the process access to the device: a USB Accelerator needs access to `/dev/bus/usb` (udev rule from the Coral guide, or `--device /dev/bus/usb` in Docker); a PCIe or M.2 module appears as `/dev/apex_0` and needs the `gasket` and `apex` kernel modules.
4. Set the backend:

```yaml
aiport:
  detector_backend: coral
  # coral_device: usb   # or pci, usb:0, pci:1 when several Edge TPUs are attached
```

`keystone doctor` lists detected Edge TPUs and warns when the backend is `coral` but the runtime or device is missing. The model downloads once into `<state_dir>/models/coral`, verified by SHA-256, unless `aiport.detector_auto_download` is false.

The published Docker images do not include `libedgetpu`; use a native install or a derived image for now.

## Fallback

If the runtime, driver or TPU fails at startup or mid-run, Keystone logs a warning and serves detections from YOLOX (`aiport.detector_variant`) on ONNX Runtime, then retries the TPU every 60 seconds. The status UI's `detectorProvider` shows `EdgeTPU`, or the fallback provider with `(Edge TPU unavailable)`. A single undecodable frame does not trigger the fallback.

## Measure on your hardware

```sh
# aiport.detector_backend: onnx  (baseline)
python scripts/benchmark-inference.py detection --config benchmark.yaml --iterations 80
# aiport.detector_backend: coral
python scripts/benchmark-inference.py detection --config benchmark.yaml --iterations 80
```

The Coral run has no fallback, so a missing TPU fails instead of timing YOLOX. Check the reported `provider` is `EdgeTPU`. See [macos-inference-benchmark.md](macos-inference-benchmark.md) for the config and the meaning of each field.

## Limits

- Not tested against a physical Edge TPU. The detector is tested with a fake interpreter, and its decoding with the uncompiled build of the same model on CPU.
- Google's `libedgetpu` was last released in 2021 and has known compatibility problems with the newest TensorFlow Lite builds and Python versions. If the delegate fails to load, the error is in `keystone` logs and `last_error`, and detection continues on YOLOX.
