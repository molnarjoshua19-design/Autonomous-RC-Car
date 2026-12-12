# Autonomous RC Car — final implementation

## Overview

This repository contains the final working implementation for an autonomous RC car perception and steering project. It segments the drivable area from a 320×240 RGB camera frame with a custom lightweight U-Net, estimates track geometry, and produces bounded steering commands for Pixhawk RC1. The default live pipeline is Geometry V2.4 with the final width calibration, median filtering (window 3), EMA smoothing (alpha 0.5), and a 1.5 normalized-units/second steering rate limiter.

The implementation is intended for controlled bench testing and supervised vehicle testing. The repository does not claim continuous autonomous driving was demonstrated.

## Objectives

- Binary drivable-area segmentation from RGB camera input.
- Stable geometric steering from the segmented track.
- Explicit authorization, manual takeover, telemetry, timeout, and fault-recovery behavior.
- Visualization-only and stationary bench workflows before any hardware transmission.

## Hardware

- RGB USB/Linux camera or compatible video source.
- Pixhawk/ArduPilot-compatible flight controller connected over serial MAVLink.
- RC1 steering output and RC6 authorization/manual-takeover input.
- RC vehicle steering actuator and independent manual safety control.

## Software architecture

`simulation/run_live_steering.py` is the entry point. It uses `perception/live_camera.py`, loads `models/unet_v6b_best.pth`, and calls `control/live_steering_pipeline.py`. The pipeline uses V3 track detection, Geometry V2.4 (`perception/track_geometry_v2_4.py` and `control/geometry_steering_v2_4.py`), filtering, and rate limiting. Hardware mode is supervised by `hardware/live_steering_supervisor.py`, with MAVLink transport in `hardware/pixhawk_connection.py` and RC1 mapping in `hardware/pixhawk_steering.py`/`hardware/pwm_mapping.py`.

## U-Net and training

The model in `models/unet.py` is a lightweight encoder/decoder U-Net: RGB input, channel widths 16→32→64→128, bilinear decoder upsampling with skip connections, and one output logit channel for binary segmentation. Training uses `training/train_experiment_06.py` and `training/dataset_loader.py`, with 320×240 tensors, binary masks, BCE-with-logits loss, Adam, validation-IoU checkpoint selection, and Experiment 6B fine-tuning from the earlier V4 checkpoint. Raw datasets are intentionally not included.

The included V6B training summary records 31 test images, mean IoU **0.97899**, mean Dice **0.98932**, mean pixel accuracy **0.99234**, and median inference time **1.93 ms** in the recorded evaluation environment. These are recorded evaluation results, not a guarantee for new cameras, tracks, or hardware.

## Geometry V2.4 steering

Geometry V2.4 extracts the left/right drivable boundaries at calibrated image rows, estimates the centerline and heading, and converts the heading error into bounded normalized steering. `calibration/width_calibration.json` contains the final 320×240 row-wise track-width calibration. The live defaults are: geometry confidence threshold 0.55, minimum vertical coverage 0.25, median window 3, EMA alpha 0.5, and steering rate 1.5 units/s. Final steering PWM calibration is the `final` profile (1050/1500/1950).

## Installation

Create a Python 3.10+ virtual environment and install the minimal dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For PyTorch, install the wheel appropriate for the target platform and CUDA/CPU runtime from the official PyTorch instructions before or instead of the generic PyPI install. CUDA builds are platform-specific; the repository does not vendor CUDA libraries.

## Visualization and bench commands

Visualization-only with a camera (no MAVLink transmission):

```bash
python -m simulation.run_live_steering --mode visualization --camera 0 --no-display
```

Deterministic visualization/bench processing from a recorded video:

```bash
python -m simulation.run_live_steering --mode bench --video /path/to/video.mp4 --no-display --max-frames 100
```

Run hardware-independent regression tests:

```bash
python -m pytest -q
```

Hardware mode is deliberately opt-in and requires the explicit `--hardware-enable` and `--confirm-secured` flags plus the assisted-driving safety confirmation. Follow the entry-point help and validate stationary, takeover, loss-of-link, and track-loss behavior before connecting an actuator.

## Safety considerations

Keep the vehicle lifted or mechanically restrained for bench tests. Do not enable throttle through this repository. RC6 authorization/manual takeover, telemetry freshness, camera freshness, perception validity, command timeout, rate limiting, bounded PWM, and supervisor fault recovery remain active. A human operator must be able to remove authorization and power immediately.

## Current limitations

- No raw dataset or recording is shipped, so full retraining and end-to-end reproduction require external data.
- Camera exposure, viewpoint, track surface, and calibration can change segmentation and geometry validity.
- Pixhawk serial hardware and camera devices cannot be validated in this repository-only smoke test.
- Recorded metrics are limited to the evaluation artifacts retained from the source project.

## Future development

- Add a versioned, privacy-reviewed dataset release and reproducible training manifest.
- Add hardware-in-the-loop tests with a MAVLink simulator.
- Improve calibration tooling and cross-track generalization.
- Add deployment profiling on the target companion computer.

## License and repository status

No license was present in the source project; add one before public distribution. This directory is prepared locally only. No GitHub repository has been created or pushed.
