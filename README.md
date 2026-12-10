# Guardex Conveyor Monitoring

A practical computer-vision internship assignment that estimates parcel counts and speeds from the **original 20.25-second conveyor video**. The footage contains cartons and wrapped parcels moving from right to left, with some camera drift.

## Assignment objectives

| Required output | Implemented method | Unit |
| --- | --- | --- |
| Total objects passed | Track identities crossing a virtual line from right to left | Estimated parcel count |
| Individual object speed | Camera-compensated displacement over video timestamps | Pixels/second |
| Conveyor belt speed | Median tracked-object velocity along the conveyor, assuming no slippage | Pixels/second |

The application draws all three outputs on the video and saves per-track measurements. The main workflow is in [main.py](main.py), with shared detection and stabilization modules. It runs on CPU using OpenCV, NumPy and ONNX Runtime; a GPU is not required for inference.

## Methodology and plan of action

The processing sequence is: **read video → estimate camera motion → detect parcels → suppress duplicate boxes → track → count and measure speed → visualize and save**.

### 1. Compensate for camera movement

Shi–Tomasi features are selected from stationary background regions outside the conveyor. Lucas–Kanade optical flow follows these features, and RANSAC estimates a similarity transformation to the first-frame reference. Parcel coordinates are compensated using this transformation, avoiding a full-frame image warp. Moving parcels and belt texture are excluded from camera-motion estimation.

The existing [stabilization module](conveyor/stabilization.py) and [selected configuration](reports/classical_detection/selected_config.json) define the camera-motion settings and conveyor regions. Off-conveyor detections are filtered using the parcel region of interest.

### 2. Detect parcels and suppress duplicate boxes

The existing **YOLOv8n** model detects one class, `parcel`, at 640-pixel inference resolution using ONNX Runtime. Detection runs every third video frame by default, with confidence threshold 0.25. The model was trained on the external **Package-Seg dataset**, not on this conveyor recording. Earlier classical detection experiments are preserved as a baseline.

Before tracking, lightweight grouping checks overlap, containment, aligned box bases and connected parcel-surface evidence. Visible belt gaps and separating edges discourage merging separate parcels. Proximity alone is insufficient to merge boxes. This reduces cases where different faces of one large carton produce several IDs, although ambiguous wrapped parcels can still fragment.

### 3. Maintain object identities

A lightweight tracker associates refreshed detections using position and box overlap. Between detector calls, sparse Lucas–Kanade flow follows parcel-supported features. Short gaps use velocity-based prediction; prediction-only tracks expire after 0.6 seconds by default. Supported duplicate identities can be reconciled while retaining the surviving motion history.

Green boxes indicate detections or validated optical flow. Gray boxes and `~` speed labels indicate predictions during gaps. A parcel must first be detected to acquire an identity.

### 4. Count virtual-line crossings

A vertical counting line is placed at **x = 360** in the original first-frame coordinates. A confirmed track is counted once when observed moving across it from right to left. Direction checks and a small hysteresis reduce repeated counts near the line; prediction-only positions cannot trigger a count.

The result counts crossings during the clip. Objects already downstream at the start, or not yet crossing by the end, are excluded.

### 5. Calculate individual and belt speeds

Object velocity is the slope of stabilized position against video time, fitted over a rolling **0.8-second** window. Conceptually:

```text
object velocity = change in stabilized position / elapsed video time
object speed = magnitude of object velocity
belt speed = median of measured object velocities projected along the belt
```

The regression smooths detection jitter. Measurements use source-video timestamps, with frame index divided by source FPS as a fallback. Processing wall time is not used. Internal resized coordinates are converted back to **native 960 × 540 first-frame reference pixels**, so displayed speeds are **px/s**.

Belt speed assumes parcels move with the belt **without slipping**. It is derived from object motion; independent belt-surface optical flow is not implemented. With no measured tracks, the belt display shows `N/A`. Zero remains valid when parcels stop; near-stationary background tracks are excluded when several tracks clearly move.

## Setup and execution

Run commands from the repository root. For a fresh environment on Windows:

```powershell
python -m venv .venv-practical
.\.venv-practical\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-practical\Scripts\python.exe main.py
```

Alternatively, use the existing environment:

```powershell
.\.venv-detector\Scripts\python.exe main.py
```

These local assets must be present:

- Original video: `data/input.mp4`.
- Trained model: `artifacts/parcel_detector/run_20261210_120217_utc/exports/640/best.onnx`.

Videos, trained models, datasets and generated outputs are excluded from Git. A clone alone does not contain those assets; place the existing supplied video and model at the paths above. The current configuration expects the original 960 × 540 recording. No dataset preparation or training is required to run the application.

Optional live display and parameter example:

```powershell
.\.venv-practical\Scripts\python.exe main.py --show --line-x 360 --detect-every 3 --max-gap 0.6
.\.venv-practical\Scripts\python.exe main.py --help
```

Press **Q** to stop the live display. The fresh-environment commands use only [requirements.txt](requirements.txt); the larger `requirements-detector.txt` supports the preserved training/evaluation workflow.

## Outputs and delivered results

| File | Contents |
| --- | --- |
| [output/annotated_h264.mp4](output/annotated_h264.mp4) | Delivered annotated video in browser-friendly H.264 format |
| `output/annotated.mp4` | Annotated MP4V video generated when running `main.py` |
| [output/objects.csv](output/objects.csv) | Track ID, crossing status/time, speed at crossing and median object speed |
| [output/summary.json](output/summary.json) | Count, clip-median belt estimate, settings and measurement assumptions |
| [output/REVIEW.md](output/REVIEW.md) | Brief review of the delivered run and remaining errors |
| [output/duplicate_fix_comparison.jpg](output/duplicate_fix_comparison.jpg) | Visual comparison of the duplicate-box correction |

The delivered 607-frame run reports:

- **10 estimated line crossings**.
- **89.2 px/s clip-median belt speed**, under the no-slippage assumption.
- **77.6–93.1 px/s individual speeds at the recorded crossings**.

These are measured application outputs, not verified physical ground truth. The instantaneous belt value displayed on each frame may differ from the clip median. CSV rows represent track identities; detection or identity errors can prevent a one-to-one correspondence with physical parcels. Rerunning the program writes the video, CSV and summary into the selected output directory; H.264 conversion is not performed automatically.

## Limitations

- Some wrapped parcels still produce fragmented or partial detections. Missed detections, duplicate IDs and identity switches can cause missed or extra counts and incorrect speeds. The count has not been independently verified.
- Conservative duplicate suppression reduces repeated carton-face detections but cannot guarantee correct separation for every touching or occluded parcel.
- Without physical calibration, speeds are pixels/second, not metres/second. Perspective, parcel height, rotation and camera-compensation error affect image measurements.
- Belt speed is valid as a parcel-motion proxy only when parcels follow the belt without slipping. It is not an independent measurement of belt motion.
- Earlier assistant-authored local annotations are not human-verified ground truth. External dataset metrics do not establish counting accuracy on this recording.
- Output playback FPS does not establish processing FPS. No edge-device performance claim is made.

## Preserved work and attribution

Previous inspection, classical detection, dataset research, preparation and training results remain available. See [the earlier project documentation](README_previous_work.md), [dataset attribution](reports/parcel_detection/DATASET_ATTRIBUTION.md), and [detector training notebook](notebooks/train_parcel_detector.ipynb). Original footage attribution is recorded in the earlier documentation. These materials explain the development history; they are not prerequisites for running the compact application.
