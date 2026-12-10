# Parcel detector training — returned Colab model and local evaluation

The external detector has been trained and evaluated. Local results remain **provisional**: no complete reviewer-signed frames are present. Multi-object tracking is **not recommended yet**; verify/correct local annotations and inspect individual parcel separation first. No local fine-tuning or tracking was performed.

## Provenance and training

- Returned ZIP: `run_20261210_120217_utc_training_results.zip`; archive bytes/SHA256 are recorded in `returned_archive.json`.
- Best checkpoint SHA256: `826e89a8e275f08a83185db5d874e728c5c2570e8263107f38d18bce7aadad49`; 3,011,043 parameters; 6,245,546 bytes.
- Colab Tesla T4: 14 completed epochs, best recorded validation mAP50-95 at epoch 4; total training wrapper time 370.75 seconds. Approved maximum 50 epochs, patience 10, batch 16, seed 42, optimizer auto (resolved AdamW), input 640. OOM fallback attempts: 0.
- Dataset remained 1,638 train / 267 validation / 292 test. Colab verified all 4,403 payload hashes against the locally prepared manifest; no acquisition, conversion or resplitting was repeated.
- Class 0 is `parcel`. ONNX hashes and graph checks pass for all three exports. Original ZIP, weights, preprocessing pipeline and previous results are preserved. Licence/attribution: [dataset notice](../DATASET_ATTRIBUTION.md).

## External Package-Seg results

Frozen confidence 0.25; NMS IoU 0.60; detection matching IoU 0.50. mAP is official confidence-ranked Ultralytics AP. These external scores cannot be compared directly with local classical scores.

| Split | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| val | 0.5049 | 0.3542 | 0.4163 | 0.3702 | 0.1941 |
| test | 0.4428 | 0.4131 | 0.4275 | 0.3893 | 0.2059 |

Saved plots and metrics: `colab/`. Training loss curves, PR curves and confusion matrices originate from the returned Colab run. Visual inspection of saved external test mosaics also shows rotated and color-shifted source images: upstream augmentation is present in evaluation data as well as training data. These transformations were not introduced by our approved mild training augmentations. Interpret external scores as performance on the preserved publisher split, rather than pristine local conveyor frames. The prior duplicate audit checks specific hashes/parent keys and perceptual-hash distances; it cannot prove the absence of every transformed or temporally correlated variant.

## CPU resolution and backend comparison

Hardware: 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz; 4 logical CPUs; 7.78 GiB RAM; Windows-11-10.0.26300-SP0. Actual installed versions: `hardware.json` and `pip_freeze.txt`. CPU inference, batch 1, one algorithm thread. No edge device was tested.

All 267 external validation images are used for each quality comparison; the external test is not reopened for selection. Confidence stays 0.25. Both backends use FP32 inference; ONNX exports have static square input, batch 1 and external NMS. Detection timing: 50 evenly spaced validation images, three passes (150 samples), five warm-ups, image reads excluded. Pipeline sample: first 100 sequential conveyor frames, first ten excluded, one pass, no overlay or encoding. Timings are separate sequential measurements and may vary with host load.

| Backend | Input | Val F1 | Val mAP50 | Val mAP50-95 | Detection ms | Pipeline ms | Pipeline FPS | Model MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| torch | 640 | 0.4163 | 0.3702 | 0.1941 | 328.94 | 552.49 | 1.81 | 6.25 |
| onnx | 640 | 0.4163 | 0.3702 | 0.1941 | 427.99 | 453.95 | 2.20 | 12.24 |
| torch | 512 | 0.3888 | 0.3434 | 0.1777 | 372.08 | 471.53 | 2.12 | 6.25 |
| onnx | 512 | 0.3888 | 0.3434 | 0.1777 | 169.65 | 295.12 | 3.39 | 12.18 |
| torch | 416 | 0.3680 | 0.3049 | 0.1524 | 162.72 | 205.72 | 4.86 | 6.25 |
| onnx | 416 | 0.3680 | 0.3049 | 0.1524 | 171.75 | 171.44 | 5.83 | 12.14 |

| Backend | Input | Detection median ms | Detection p95 ms |
|---|---:|---:|---:|
| torch | 640 | 335.10 | 431.88 |
| onnx | 640 | 273.44 | 1336.19 |
| torch | 512 | 310.16 | 752.32 |
| onnx | 512 | 165.78 | 196.87 |
| torch | 416 | 143.84 | 247.39 |
| onnx | 416 | 113.08 | 365.11 |

Latency variation is substantial on this shared laptop. A snapshot during evaluation recorded 91.2% RAM use and 100.0% CPU use (including the evaluation job, not an idle-host baseline); see `host_load_snapshot.json`. Means, medians and p95 must be read together. These runs measure the observed session and do not establish a controlled intrinsic backend ranking or the maximum achievable performance of this CPU. Repeat shortlisted timing measurements under controlled load before deployment.

Selected runtime candidate: **onnx 640**, using the fastest measured pipeline within 0.02 absolute validation F1 and mAP50-95 of PyTorch 640, subject to ONNX parity. Full parity diagnostics are in `validation_and_cpu_benchmark.json`. This runtime selection does not establish tracking readiness.

## Local conveyor comparison — provisional

The same previously exposed 24-frame legacy evaluation segment (frames 240–585 every 15 frames) and preserved ignore regions/IoU matcher are used for all approaches. Thirteen tuning and three guard frames remain reported separately. No split is called an unseen local test. Draft boxes can include displaced bounds/shadows and missing parcels; the scores below cannot establish true accuracy.

| Approach | Precision | Recall | F1 | TP | FP | Misses | Merge flags | Duplicate flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mog2 | 0.1897 | 0.1571 | 0.1719 | 22 | 94 | 118 | 32 | 0 |
| temporal | 0.2385 | 0.2214 | 0.2296 | 31 | 99 | 109 | 30 | 1 |
| edges | 0.0000 | 0.0000 | 0.0000 | 0 | 1 | 140 | 0 | 0 |
| appearance | 0.1791 | 0.0857 | 0.1159 | 12 | 55 | 128 | 23 | 0 |
| reference | 0.0577 | 0.0214 | 0.0312 | 3 | 49 | 137 | 17 | 0 |
| fusion | 0.0476 | 0.0143 | 0.0220 | 2 | 40 | 138 | 15 | 0 |
| fusion_watershed | 0.1129 | 0.0500 | 0.0693 | 7 | 55 | 133 | 20 | 1 |
| mog2_unstabilized | 0.2617 | 0.2000 | 0.2267 | 28 | 79 | 112 | 20 | 0 |
| YOLOv8n raw_compensated | 0.3810 | 0.2286 | 0.2857 | 32 | 52 | 108 | 0 | 0 |
| YOLOv8n stabilized | 0.3545 | 0.2786 | 0.3120 | 39 | 71 | 101 | 0 | 0 |

Draft appearance groups on the same 24 legacy evaluation frames; all subgroup scores are provisional:

| Draft appearance | Reference instances | Raw recall | Stabilized recall |
|---|---:|---:|---:|
| carton | 47 | 0.4894 | 0.5106 |
| blue_wrapping | 8 | 0.0000 | 0.0000 |
| dark_wrapping | 44 | 0.0000 | 0.0227 |
| white_carton | 33 | 0.2424 | 0.3333 |
| mixed_wrapping | 8 | 0.1250 | 0.3750 |

Merge flags use the preserved geometric coverage diagnostic, not a separate human judgement. Duplicates are unmatched predictions overlapping a matched draft object at IoU >= 0.50.

Raw-compensated inference uses native frames and maps boxes to stabilized reference coordinates for conveyor gating without warping the image. Stabilized inference warps a smaller conveyor crop before detection and maps boxes back. Both delivered videos display the original native frames with boxes mapped back; the stabilized caption describes detector input, not a full-frame warp of the output movie. Both routes retain the full image width and therefore the same nominal horizontal parcel scale. **Background context, vertical padding and interpolation also change**, so any accuracy difference cannot be attributed to stabilization alone. Background-only feature masks and the approved similarity estimator remain unchanged.

| Full-video mode | Frames | Invalid camera fits | Detection ms | Camera ms | Warp ms | Pipeline ms | Pipeline FPS | Decode + pipeline FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw_compensated | 607 | 0 | 455.56 | 55.84 | 0.00 | 513.50 | 1.95 | 1.92 |
| stabilized | 607 | 0 | 388.20 | 50.83 | 4.17 | 445.53 | 2.24 | 2.22 |

Full-video timings exclude the first 20 frames, overlay/encoding and subsequent H.264 transcoding. Output videos preserve 607 frames and the source frame rate; output playback rate is not processing throughput. Historical Classical detection timing is retained in the comparison CSV; it is a separate run/software environment, so no controlled speed-up is claimed. The historical best-F1 temporal detector ran at 30.19 compute FPS; the 9.88 FPS figure refers to the fusion-watershed demo, not that best-F1 detector.

Appearance recall is saved for cartons, dark/blue/white/mixed parcels in `local/local_evaluation.json`. Human-verified occlusion/touching denominators are zero; those recalls remain null rather than fabricated. See the comparison sheets and detection-only H.264 videos under `local/`.

## Recommendation and next step

Do not begin Multi-object tracking yet. External recall is limited and local instance separation requires independent verification. Complete the existing frame/object review ledgers, correct boxes and add missing parcels; collect a separate untouched recording covering wrapped, touching and partially occluded parcels. Rescore the saved predictions after review. If confirmed local detection remains inadequate, request approval for targeted fine-tuning on verified full-parcel boxes, emphasizing blue/black wraps, flat parcels, light face/label distractors, partial entry/exit and adjacent/touching instances. Mix local training examples with external data. Prefer separate training and evaluation recordings; if the current short clip must supply training frames, keep temporal guard segments and preserve the legacy evaluation segment without calling it unseen. A new untouched recording is still needed for a credible final local test. No fine-tuning has been started.

## Reproduction

From the repository root, use the separate CPU environment described in README, retain the original prepared dataset and extract the returned result ZIP under `artifacts/parcel_detector/`. Run:

```powershell
.\.venv-detector\Scripts\python.exe scripts\benchmark_trained_detector.py --run artifacts/parcel_detector/run_20261210_120217_utc
.\.venv-detector\Scripts\python.exe scripts\check_detector_coordinates.py --run artifacts/parcel_detector/run_20261210_120217_utc
.\.venv-detector\Scripts\python.exe scripts\report_detector_evaluation.py --run artifacts/parcel_detector/run_20261210_120217_utc
```

The runner reuses a complete validation/pipeline benchmark on resume; use a fresh `--output` directory when changing models, labels, software or parameters. Colab training is not repeated.

## Native-frame decoder check

Custom ONNX preprocessing/decoding versus Ultralytics on four native 960x540 frames: **PASS**. Exact box/score differences and pre-/post-ROI detections are saved in `native_geometry_parity.json`. This untimed check uses the same square 640 letterbox and confidence/NMS settings.

## Qualitative inspection

Qualitative assistant inspection of saved native-frame previews. These observations are examples, not independent human annotation verification or subgroup ground truth; aggregate scores use the complete declared legacy subset.

- raw_compensated, frame 60: The central printed carton is detected, while clearly visible blue and black wrapped parcels have no whole-parcel boxes.
- raw_compensated, frame 180: No boxes are drawn despite a visible carton and several wrapped parcels, including adjacent/touching black packages. The native-frame diagnostic finds three off-belt proposals, all removed by ROI gating; no conveyor parcel is recovered before that filter.
- raw_compensated, frame 300: A prediction covers only a white face/label area of a black parcel; a narrow prediction covers part of the large white parcel at the right edge. The central carton prediction extends upward into the background.
- raw_compensated, frame 480: Several predictions fragment parcels into faces or subregions, and a large carton prediction includes background above the carton. Such repeated partial boxes can be ordinary false positives without satisfying the preserved IoU-based duplicate flag.
- stabilized, frame 60: No boxes are drawn, including on the central carton detected in the raw view. Crop, padding and interpolation differ as well as camera compensation.
- stabilized, frame 180: Narrow predictions cover light-colored side faces of adjacent wrapped parcels rather than their complete visible bodies; repeated partial face boxes are present.
- stabilized, frame 300: The central carton box is tighter than in the raw view, but a black parcel still receives only a partial face prediction and the large right-edge white parcel is missed.
- stabilized, frame 480: Fragmented face predictions remain on the large white and brown cartons, with an additional partial prediction inside the right-hand white parcel box. Cropping does not resolve reliable whole-instance localization.

## Validation

22 unit tests passed, including restoration of the PyTorch thread budget after official validation. All six candidate evaluations, ONNX parity at all sizes, four native-frame decoder comparisons and both 607-frame video exports passed their checks. See `artifact_audit.json`.
