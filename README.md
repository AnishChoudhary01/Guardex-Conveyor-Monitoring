# Guardex conveyor monitoring

Python/OpenCV experiments for the Guardex AI assignment. **Phase 2 is implemented and evaluated; the tested classical detectors remain unreliable.** The recommendation is to evaluate a lightweight custom parcel detector before tracking. No trained model is included.

## Results

- [Phase 1 report](reports/phase1/REPORT.md) and all original inspection files are preserved.
- [Phase 2 report](reports/phase2/REPORT.md): stabilization, detection metrics, failure analysis, CPU cost and hardware.
- [Detection-only video](reports/phase2/detection_only.mp4), explicitly labelled with known detection failures.
- [Held-out comparison](reports/phase2/comparison_00480.jpg): green labels, red predictions.
- [ROI/background masks](reports/phase2/roi_and_background_masks.jpg) and [stabilization comparison](reports/phase2/stabilization_00600.jpg).
- [Detection metrics](reports/phase2/detection_metrics.csv), [performance](reports/phase2/performance.csv), and detailed JSON files alongside them.
- [40-frame annotations](data/annotations/phase2/annotations.json), source images, and review sheets. Labels were visually authored by Codex; **they are not independently human-verified ground truth**.

No parcel tracking, counting, individual speeds, belt speeds or web components are implemented. No edge-hardware performance is claimed.

## Setup

From the project root in PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Tested: Windows, Python 3.12.6, OpenCV 4.14.0, NumPy 2.5.5. Only NumPy and OpenCV are required. Exact benchmark versions and hardware are recorded in the results. OpenCV is configured for one worker thread.

## Reproduce Phase 1

~~~powershell
.\.venv\Scripts\python.exe scripts\inspect_video.py --input data\input.mp4
.\.venv\Scripts\python.exe scripts\probe_feasibility.py
~~~

These write only Phase 1 outputs. The inspection script accepts input/output paths; the original probe is specific to this clip.

## Reproduce Phase 2

The input must be at `data/input.mp4`. Keep the supplied annotation JSON for reproducible metrics. To regenerate extracted frames and the same literal visually authored labels:

~~~powershell
.\.venv\Scripts\python.exe scripts\prepare_phase2_frames.py
.\.venv\Scripts\python.exe scripts\author_phase2_annotations.py
.\.venv\Scripts\python.exe scripts\render_annotations.py
~~~

Run the following sequentially. Tuning writes the selected parameters and frozen background template; later commands use that configuration:

~~~powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py tune
.\.venv\Scripts\python.exe scripts\run_phase2.py evaluate --config reports\phase2\selected_config.json
.\.venv\Scripts\python.exe scripts\run_phase2.py benchmark --config reports\phase2\selected_config.json
.\.venv\Scripts\python.exe scripts\run_phase2.py demo --config reports\phase2\selected_config.json
.\.venv\Scripts\python.exe scripts\report_phase2.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

These commands replace Phase 2 results. Benchmark without concurrent detector experiments. Demo output uses OpenCV MP4V, preserves nominal source FPS, and is decoded again to verify its frame count. No GUI is required.

## Configuration and modules

`config/phase2.json` defines reference dimensions, stationary fitting/validation polygons, parcel/belt ROIs, optional exclusions, processing width, direction, detection/morphology/geometric thresholds, IoU matching and benchmark repetitions. Coordinates belong to the first frame. The separate belt mask preserves exposed texture. Changing the source, ROI or processing width requires recalibration.

| Module | Responsibility |
|---|---|
| `conveyor/stabilization.py` | Background Shi–Tomasi/LK, RANSAC, withheld-feature validation |
| `conveyor/detection.py` | MOG2, temporal, edges, LAB, frozen reference, fusion, watershed |
| `conveyor/pipeline.py` | Resize, cropped alignment, fit quality gate, source-coordinate boxes |
| `conveyor/evaluation.py` | IoU assignment, precision/recall/F1 and failure diagnostics |
| `conveyor/geometry.py` | Masks, transforms, overlap and suppression |

Calibration uses frames 0–180 only. There are 13 tuning frames, 3 guard frames and 24 later evaluation frames. One-clip temporal correlation and approximate labels limit the metrics; see the report for exact definitions.

Integration API: `DetectionPipeline(first_frame, config, method, belt_lab)`, then `process(frame)`. Dimensions must match configuration. This phase's runner reads the supplied file. Robust live-camera acquisition/reconnection is deferred; no live-camera benchmark was performed.

## Engineering decisions and next steps

Similarity compensation is needed because translation leaves excess camera drift. Pixel-based background models require alignment, so only the resized parcel ROI is warped; boxes map back by coordinates. Frozen appearance proposals persist in a synthetic repeated-image test, but this does not prove real stop/restart robustness. Mixed wrapping, shadows, moving belt texture, occlusion and contaminated background initialization still defeat clean instance masks.

Recommend human review of annotations, more varied parcel footage, and a small trained single-class detector benchmark before tracking. No model training or Phase 3 work is included. Wait for approval before proceeding.

## Footage attribution and permissions

The user supplied the video. Original creator, source URL, licence and redistribution permission remain unknown. Obtain them before redistributing the footage, extracted frames or derivative demo. No physical scale or real-world speed is asserted.
