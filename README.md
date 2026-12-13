# Autonomous RC Car — final implementation

## Overview

This repository contains two independently developed autonomous RC car perception and control implementations: U-Net track following and YOLOv8 red-cup obstacle avoidance. The track-following implementation is described below. It segments the drivable area from a 320×240 RGB camera frame with a custom lightweight U-Net, estimates track geometry, and produces bounded steering commands for Pixhawk RC1. The default live pipeline is Geometry V2.4 with the final width calibration, median filtering (window 3), EMA smoothing (alpha 0.5), and a 1.5 normalized-units/second steering rate limiter.

The implementation is intended for controlled bench testing and supervised vehicle testing. The repository does not claim continuous autonomous driving was demonstrated.

The obstacle-avoidance implementation detects red cups, estimates their distance from the front bumper, and generates steering and throttle commands through Pixhawk. Combined operation of the two pipelines has not been validated.

## Objectives

\- Binary drivable-area segmentation from RGB camera input.

\- Stable geometric steering from the segmented track.

\- Explicit authorization, manual takeover, telemetry, timeout, and fault-recovery behavior.

\- Visualization-only and stationary bench workflows before any hardware transmission.

## Hardware

\- RGB USB/Linux camera or compatible video source.

\- Pixhawk/ArduPilot-compatible flight controller connected over serial MAVLink.

\- RC1 steering output and RC6 authorization/manual-takeover input.

\- RC vehicle steering actuator and independent manual safety control.

## Software architecture

`simulation/run_live_steering.py` is the entry point. It uses `perception/live_camera.py`, loads `models/unet_v6b_best.pth`, and calls `control/live_steering_pipeline.py`. The pipeline uses V3 track detection, Geometry V2.4 (`perception/track_geometry_v2_4.py` and `control/geometry_steering_v2_4.py`), filtering, and rate limiting. Hardware mode is supervised by `hardware/live_steering_supervisor.py`, with MAVLink transport in `hardware/pixhawk_connection.py` and RC1 mapping in `hardware/pixhawk_steering.py`/`hardware/pwm_mapping.py`.

## U-Net and training

The model in `models/unet.py` is a lightweight encoder/decoder U-Net: RGB input, channel widths 16→32→64→128, bilinear decoder upsampling with skip connections, and one output logit channel for binary segmentation. Training uses `training/train_experiment_06.py` and `training/dataset_loader.py`, with 320×240 tensors, binary masks, BCE-with-logits loss, Adam, validation-IoU checkpoint selection, and Experiment 6B fine-tuning from the earlier V4 checkpoint. Raw datasets are intentionally not included.

The included V6B training summary records 31 test images, mean IoU **0.97899**, mean Dice **0.98932**, mean pixel accuracy **0.99234**, and median inference time **1.93 ms** in the recorded evaluation environment. These are recorded evaluation results, not a guarantee for new cameras, tracks, or hardware.

## Geometry V2.4 steering

Geometry V2.4 extracts the left/right drivable boundaries at calibrated image rows, estimates the centerline and heading, and converts the heading error into bounded normalized steering. `calibration/width_calibration.json` contains the final 320×240 row-wise track-width calibration. The live defaults are: geometry confidence threshold 0.55, minimum vertical coverage 0.25, median window 3, EMA alpha 0.5, and steering rate 1.5 units/s. Final steering PWM calibration is the `final` profile (1050/1500/1950).

## Object detection and obstacle avoidance

### Training

The object detector uses pretrained YOLOv8n weights and is fine-tuned on a single class (`red_cup`). The red-cup dataset contains 108 training images and 53 validation images, with matching label-file counts (161 images total).

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epoch limit | 50 |
| Early stopping patience | 10 |
| Image size | 640 |
| Batch size | 4 |
| Workers | 2 |
| Random seed | 42 |
| Training device | NVIDIA CUDA GPU |

Training files are in `object_detection/training/`. `prepare_cups.py` prepares the red-cup dataset; `train_cups.py` trains the detector. Earlier cone experiments are retained separately. The final trained PyTorch weights (`best.pt`) and exported NCNN model (`best_ncnn_model/`) are included in `object_detection/deployment/`. NCNN is used for CPU inference on the Raspberry Pi. The training results CSV was unavailable during documentation, so final mAP, precision and recall are not reported here.

### Deployment architecture

```text
USB camera -> YOLOv8 NCNN -> Bounding boxes
                              |
                    Distance and image zone
                              |
                      Avoidance logic
                              |
                    MAVLink vehicle control
                              |
                  Pixhawk steering/throttle
```

| File | Purpose |
|---|---|
| `live_detection_avoidance_final.py` | Camera, inference, distance estimation, Flask stream and command generation |
| `avoidance_logic.py` | Rule-based obstacle avoidance |
| `vehicle_control_final.py` | MAVLink commands, background control loop and timeout |
| `calibrate_distance.py` | Distance calibration |
| `best.pt` | Trained PyTorch weights |
| `best_ncnn_model/` | Exported NCNN model |

### Distance estimation and decisions

Distance from the front bumper is estimated as `max(0, 81.632 / box_height_px - 0.0508)` meters. The camera offset is 0.0508 m (2 inches). The calibrated operating range is 0.40–1.60 m; measurements outside this range should not be treated as reliable. The image is divided into left, center and right thirds.

| Condition (in priority order) | Command |
|---|---|
| Any clipped detection or obstacle at or below 0.50 m | STOP |
| No obstacle within 1.20 m | STRAIGHT |
| Left and right zones occupied within 1.20 m | STOP |
| Left zone occupied within 1.20 m | TURN RIGHT |
| Right zone occupied within 1.20 m | TURN LEFT |
| Center-only obstacle within 1.20 m | TURN LEFT |

The final uploaded script requests 640×480 MJPG camera frames, uses inference size 320 and confidence threshold 0.50, and flags boxes within 5 pixels of an image edge. It rejects processing cycles exceeding 0.25 s. The control worker sends RC1 steering and RC3 throttle overrides at a nominal 20 Hz over serial MAVLink (`/dev/ttyACM0`, 115200 baud). A stale command requests neutral throttle. This software timeout is not a substitute for an independently verified hardware failsafe.

The Flask stream displays annotated detections, estimated distance, obstacle count, inference time, FPS and the selected command. Processing is driven by the stream request, rather than an independent perception service.

### Object detection installation

From the repository root, create a separate environment for training:

```bash
cd object_detection/training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install the appropriate CUDA-enabled PyTorch build for the training computer. The current training script requires CUDA and will not train unchanged on an Apple Silicon Mac. Confirm the dataset YAML resolves to the local `data/red_cups` directory before training with `python train_cups.py`.

For Raspberry Pi deployment, from the repository root in a fresh terminal:

```bash
cd object_detection/deployment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The deployment dependencies include Ultralytics, PyTorch, OpenCV, NumPy, Flask, pymavlink and NCNN. Exact versions from the original Raspberry Pi environment have not yet been verified. Linux V4L2 camera access and the serial device path must be checked on the target hardware.

For hardware-independent logic checks, inspect and run `test_avoidance.py` from the deployment directory. The full entry point is `live_detection_avoidance_final.py`, which connects to Pixhawk and can command throttle. It is not a visualization-only script. Keep propulsion physically disabled during initial testing. Its browser stream uses port 5000 and is intended for a trusted test network only.

## Installation (track following)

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

Keep the vehicle lifted or mechanically restrained for bench tests. Do not enable throttle through the track-following pipeline. The separate obstacle-avoidance pipeline can command throttle and does not implement the same explicit RC6 authorization supervisor. Keep propulsion physically disabled during initial tests, verify manual takeover and loss-of-link behavior independently, and do not run both MAVLink command producers simultaneously. RC6 authorization/manual takeover, telemetry freshness, camera freshness, perception validity, command timeout, rate limiting, bounded PWM, and supervisor fault recovery remain active. A human operator must be able to remove authorization and power immediately.

## Current limitations

\- The track-following raw dataset and recordings are not shipped, so full retraining requires external data. The red-cup prepared dataset is present locally; verify that all images and labels are tracked in Git before relying on a fresh clone.

\- Camera exposure, viewpoint, track surface, and calibration can change segmentation and geometry validity.

\- Pixhawk serial hardware and camera devices cannot be validated in this repository-only smoke test.

\- Recorded metrics are limited to the evaluation artifacts retained from the source project.

- The red-cup detector is class-specific; it is not a general obstacle detector. Clipped boxes may trigger unnecessary stops.
- The obstacle-avoidance control worker does not independently verify ongoing Pixhawk telemetry freshness or physical stopping. USB and transmitter loss behavior require validation.
- Combined track following and obstacle avoidance have not been validated.

## Future development

\- Add a versioned, privacy-reviewed dataset release and reproducible training manifest.

\- Add hardware-in-the-loop tests with a MAVLink simulator.

\- Improve calibration tooling and cross-track generalization.

\- Add deployment profiling on the target companion computer.

- Integrate both perception outputs through a single behavior planner and authorized vehicle-control interface.
- Validate obstacle avoidance alongside track boundaries, improve edge handling and verify hardware failsafes.

## License and repository status

No license was present in the source project; add one before public distribution. The project is hosted on GitHub in `molnarjoshua19-design/Autonomous-RC-Car`.

