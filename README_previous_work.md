# Guardex conveyor monitoring

Python/OpenCV experiments for the Guardex AI assignment. **The Classical detection classical baseline and Parcel detector training external YOLOv8n training have been evaluated.** Trained artifacts are stored locally outside Git. Local accuracy remains provisional until independent annotation verification; tracking has not started.

## Parcel detector training dataset and Colab workflow

**Use the existing prepared dataset; do not repeat preprocessing in Colab.** Upload [the current notebook](notebooks/train_parcel_detector.ipynb) to [Google Colab](https://colab.research.google.com/), select a GPU, and supply [the prepared dataset ZIP](artifacts/parcel_detector/package_seg_parcel_prepared.zip) (**107.95 MB**, 107,948,754 bytes) by upload or Drive. An **already-extracted Drive folder is also supported**: set `DATASET_INPUT='drive'` and point `DATASET_DRIVE_PATH` to it. Follow [these short instructions](reports/parcel_detection/COLAB_INSTRUCTIONS.md). No VS Code, repository clone or local GPU is required.

[Prepared-ZIP workflow](reports/parcel_detection/PREPARED_DATASET_WORKFLOW.md) documents the current handoff. The original [preparation report](reports/parcel_detection/REPORT.md), [dataset audit](reports/parcel_detection/dataset/audit.json), [annotation previews](reports/parcel_detection/dataset/annotation_previews.jpg), and [attribution/licence](reports/parcel_detection/DATASET_ATTRIBUTION.md) remain preserved. The ZIP contains ready-to-train images, bounding-box labels, configuration and integrity/provenance manifests with the exact **1,638 / 267 / 292** splits. To rebuild only the ZIP/notebook from existing prepared files:

~~~powershell
.\.venv\Scripts\python.exe scripts\package_parcel_dataset.py
.\.venv\Scripts\python.exe scripts\build_training_notebook.py
~~~

Training is unchanged: YOLOv8n, 640 pixels, maximum 50 epochs, patience 10, batch 16 with memory fallback, optimizer auto, seed 42. **Colab performs only GPU training, external validation/held-out evaluation and model export**, then downloads a result ZIP containing weights, ONNX models, metrics and plots. No dataset acquisition/conversion/resplitting, conveyor upload/evaluation or CPU benchmarking runs there. The returned run completed 14 epochs on a Tesla T4 before early stopping: Package-Seg test F1 **0.4275**, mAP50 **0.3893**, mAP50-95 **0.2059**. These are external dataset results, not conveyor-video accuracy. Local quantitative scores remain provisional until signed human verification. Local fine-tuning requires separate approval; tracking/counting/speed estimation remain absent.

Keep conveyor footage and all CPU/PyTorch/ONNX inference benchmarking local after downloading the results. `scripts/evaluate_conveyor_detector.py` accepts the extracted run for local raw/stabilized evaluation using the unchanged camera estimator. Use `requirements-detector.txt` in a separate local neural-inference environment. The prior full-flow notebook is retained in `notebooks/archive/`; the original preprocessing modules/results and legacy notebook builder are preserved for history. Use the new builder above for the active notebook.

### Returned model: local CPU evaluation

See the [measured Parcel detector training report](reports/parcel_detection/returned_run/REPORT.md), [backend/resolution comparison](reports/parcel_detection/returned_run/validation_cpu_comparison.csv), and [provisional local comparison](reports/parcel_detection/returned_run/local_comparison_PROVISIONAL.csv). Preserve the downloaded ZIP and extract it under `artifacts/parcel_detector/run_20261210_120217_utc/` so that `weights/best.pt` and `exports/{640,512,416}/best.onnx` are inside that directory. Keep the existing prepared dataset in `data/parcel_dataset/package_detection/`.

The current one-thread runtime candidate is **ONNX 640, confidence 0.25**. On the exposed 24-frame legacy evaluation segment, provisional F1 is **0.2857 raw / 0.3120 stabilized**, versus **0.2296** for the best classical baseline. Wrapped parcels are frequently missed or reduced to partial face/label boxes. Both full videos contain 607 frames with zero invalid camera fits. Measured compute pipeline throughput is **1.95 / 2.24 FPS** on the loaded i3 laptop; these session-specific desktop measurements are not edge performance or controlled maximum throughput. **The detector is not ready for Multi-object tracking.** Verify/correct the annotations and seek approval for targeted local fine-tuning before further training.

~~~powershell
python -m venv .venv-detector
.\.venv-detector\Scripts\python.exe -m pip install --no-compile torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv-detector\Scripts\python.exe -m pip install --no-compile -r requirements-detector.txt
.\.venv-detector\Scripts\python.exe scripts\benchmark_trained_detector.py --run artifacts/parcel_detector/run_20261210_120217_utc
.\.venv-detector\Scripts\python.exe scripts\check_detector_coordinates.py --run artifacts/parcel_detector/run_20261210_120217_utc
.\.venv-detector\Scripts\python.exe scripts\report_detector_evaluation.py --run artifacts/parcel_detector/run_20261210_120217_utc
~~~

The benchmark checks model hashes/ONNX graphs, evaluates resolutions at fixed confidence 0.25 on external **validation only**, measures CPU detection and stabilization pipeline costs, then exports full local detection-only videos for the selected runtime candidate. The external test is not reopened for runtime selection. Completed benchmark stages can resume; use a fresh `--output` directory for changed artifacts, labels or software. Exact measured environment versions are saved in `returned_run/pip_freeze.txt`; the commands above install available CPU PyTorch versions. No local training is initiated.

For the exact measured package versions, use `reports/parcel_detection/returned_run/requirements-cpu-measured.txt` in a fresh environment with `--extra-index-url https://download.pytorch.org/whl/cpu`. The native-frame geometry check runs separately from timed benchmarks and compares our letterbox/decoding with Ultralytics on the same original video frames.

## Dataset research research and human review

[Dataset research proposal](reports/dataset_research/REPORT.md) covers dataset sources/licences, annotation issues, leakage prevention, YOLOv8n training and estimated resources. [Dataset research](reports/dataset_research/DATASET_RESEARCH.md) recommends auditing Package-Seg first; [training feasibility](reports/dataset_research/TRAINING_FEASIBILITY.md) specifies the bounded experiments and separate evaluation sets. `config/detector_training_plan.json` is a proposal, not an executable training configuration.

Open the [annotation review index](reports/dataset_research/ANNOTATION_REVIEW.md) for all 40 native-resolution raw/label pairs. Complete `reports/dataset_research/object_review.csv` and `frame_review.csv` for independent human verification. Draft labels remain unverified; original annotations/results are unchanged. To regenerate previews without replacing review decisions:

~~~powershell
.\.venv\Scripts\python.exe scripts\prepare_annotation_review.py
~~~

At the Dataset research checkpoint, no datasets, weights or neural libraries had been downloaded and acquisition/training awaited approval. See Parcel detector training above for the current approved acquisition and prepared training workflow. The exposed Classical detection evaluation frames remain a legacy comparison set; a genuinely unseen local test requires another recording.

## Results

- [Video inspection report](reports/video_inspection/REPORT.md) and all original inspection files are preserved.
- [Classical detection report](reports/classical_detection/REPORT.md): stabilization, detection metrics, failure analysis, CPU cost and hardware.
- [Detection-only video](reports/classical_detection/detection_only.mp4), explicitly labelled with known detection failures.
- [Held-out comparison](reports/classical_detection/comparison_00480.jpg): green labels, red predictions.
- [ROI/background masks](reports/classical_detection/roi_and_background_masks.jpg) and [stabilization comparison](reports/classical_detection/stabilization_00600.jpg).
- [Detection metrics](reports/classical_detection/detection_metrics.csv), [performance](reports/classical_detection/performance.csv), and detailed JSON files alongside them.
- [40-frame annotations](data/annotations/conveyor/annotations.json), source images, and review sheets. Labels were visually authored by Codex; **they are not independently human-verified ground truth**.

No parcel tracking, counting, individual speeds, belt speeds or web components are implemented. No edge-hardware performance is claimed.

## Setup

From the project root in PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Tested: Windows, Python 3.12.6, OpenCV 4.14.0, NumPy 2.5.5. Only NumPy and OpenCV are required. Exact benchmark versions and hardware are recorded in the results. OpenCV is configured for one worker thread.

## Reproduce Video inspection

~~~powershell
.\.venv\Scripts\python.exe scripts\inspect_video.py --input data\input.mp4
.\.venv\Scripts\python.exe scripts\probe_feasibility.py
~~~

These write only Video inspection outputs. The inspection script accepts input/output paths; the original probe is specific to this clip.

## Reproduce Classical detection

The input must be at `data/input.mp4`. Keep the supplied annotation JSON for reproducible metrics. To regenerate extracted frames and the same literal visually authored labels:

~~~powershell
.\.venv\Scripts\python.exe scripts\extract_annotation_frames.py
.\.venv\Scripts\python.exe scripts\author_parcel_annotations.py
.\.venv\Scripts\python.exe scripts\render_annotations.py
~~~

Run the following sequentially. Tuning writes the selected parameters and frozen background template; later commands use that configuration:

~~~powershell
.\.venv\Scripts\python.exe scripts\evaluate_classical_detection.py tune
.\.venv\Scripts\python.exe scripts\evaluate_classical_detection.py evaluate --config reports\classical_detection\selected_config.json
.\.venv\Scripts\python.exe scripts\evaluate_classical_detection.py benchmark --config reports\classical_detection\selected_config.json
.\.venv\Scripts\python.exe scripts\evaluate_classical_detection.py demo --config reports\classical_detection\selected_config.json
.\.venv\Scripts\python.exe scripts\report_classical_detection.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

These commands replace Classical detection results. Benchmark without concurrent detector experiments. Demo output uses OpenCV MP4V, preserves nominal source FPS, and is decoded again to verify its frame count. No GUI is required.

## Configuration and modules

`config/classical_detection.json` defines reference dimensions, stationary fitting/validation polygons, parcel/belt ROIs, optional exclusions, processing width, direction, detection/morphology/geometric thresholds, IoU matching and benchmark repetitions. Coordinates belong to the first frame. The separate belt mask preserves exposed texture. Changing the source, ROI or processing width requires recalibration.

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

Recommend human review of annotations, more varied parcel footage, and a small trained single-class detector benchmark before tracking. No model training or Multi-object tracking work is included. Wait for approval before proceeding.

## Footage attribution and permissions

The user supplied the video. Original creator, source URL, licence and redistribution permission remain unknown. Obtain them before redistributing the footage, extracted frames or derivative demo. No physical scale or real-world speed is asserted.
