# Classical detection — Camera stabilization and classical parcel detection

## Decision

The tested classical baselines do **not** provide sufficiently reliable individual-parcel detection for tracking. Recommend a **lightweight custom parcel detector**, with a small model such as YOLOv8n as an initial candidate to train and evaluate after approval. No neural model was installed, trained, or benchmarked here. A stock COCO model is not a dedicated parcel detector.

The demonstration uses **fusion_watershed**, the strongest compensated baseline on the tuning segment. This is an experimental comparison result, not an accepted production detector. Its held-out precision is **0.113**, recall **0.050**, and F1 **0.069** at IoU ≥0.50. Individual misses, merges and false positives remain visible in the comparisons. Further video-specific morphology/colour rules are not justified by these results.

## Scope and artifacts

Video inspection files are preserved. Classical detection adds modular source in `conveyor/`, configuration in `config/classical_detection.json`, 40 visually authored labelled frames in `data/annotations/conveyor/`, [evaluation JSON](evaluation.json), [metrics CSV](detection_metrics.csv), [benchmark JSON](benchmark.json), [performance CSV](performance.csv), and [detection-only video](detection_only.mp4).

No multi-object tracking, object counting, individual speed estimation, or belt speed estimation is implemented. Background point correspondences serve camera-motion estimation only; they are not parcel tracks.

## Stabilization

Shi–Tomasi points are selected **only** in configured stationary cage/wall/background polygons above the belt. Moving parcels and belt texture are excluded from these reference feature masks. Reference points are tracked directly into each current frame with pyramidal Lucas–Kanade and a forward/backward consistency check. RANSAC estimates a similarity transform; its inliers also yield a translation-only candidate. Direct reference matching avoids accumulated inter-frame transform error in this short clip. Longer clips will require careful reference refresh.

An entirely disjoint set of background polygons supplies the validation features. These features are not used for fitting. Model complexity is selected from their early tuning-segment residuals; later-segment diagnostics are then reported without changing the model. The comparison selected the simplest model passing a predeclared native-image p95 residual threshold of 1.5 px with fewer than three failed fits; translation failed this test. Diagnostics are computed on candidate transforms even when the production quality gate rejects a fit, avoiding a success-only residual comparison. These masks sample the stationary backdrop rather than all scene depths; foreground parallax and full belt-plane alignment have not been independently calibrated.

| Model, early tuning segment | Median validation residual px | p95 residual px | Rejected fits |
|---|---:|---:|---:|
| translation | 3.848 | 4.357 | 148 / 181 |
| similarity | 0.995 | 1.287 | 0 / 181 |

**similarity** is selected. Across 41 full-clip background validation samples at 15-frame intervals, displacement relative to the first frame has median **42.483 px**, p95 **60.759 px** before compensation; residual after compensation has median **0.692 px**, p95 **1.274 px**. These are reference-relative feature errors, not per-frame velocities. Production fit failures: **0 / 607**. With invalid fits, detections are marked unavailable rather than publishing stale compensated boxes.

The pipeline resizes to 640 × 360 and warps only the parcel search rectangle (640 pixels wide, less than full-frame height). Pixel alignment is necessary for background subtraction and reference differencing; translating only output coordinates would not stabilize those pixel models. Output boxes are mapped back to source coordinates. No native 960 × 540 frame is warped during detection. Full small-frame warps appear only in offline visualization.

Measured selected-pipeline overhead: background estimation **28.31 ms/frame**, cropped image plus validity-mask warps **3.66 ms/frame**; their sum is **31.97 ms/frame**. Held-out diagnostic flow is excluded from these production timings. See [raw versus compensated](stabilization_00600.jpg) and [ROI and feature masks](roi_and_background_masks.jpg).

## ROI and detection experiments

Two configurable polygons serve different purposes: a broader parcel search volume includes elevated package silhouettes, while a narrower belt-surface polygon preserves exposed belt for a future speed estimator. Candidate base points must lie on the belt polygon. Masks are defined in the first-frame reference system; native coordinates and a right-to-left direction vector are stored in configuration. Static exclusion polygons are supported. The search volume still overlaps some background in this oblique view: a two-dimensional polygon cannot perfectly separate elevated parcels from background behind them. Appearance/reference differencing suppresses static clutter where possible; remaining clutter false positives are explicitly scored.

All methods share configurable morphology, area/size/aspect/fill filtering, base-point gating, and IoU suppression. They do not require brown or rectangular objects; broad geometric bounds include wrapped packages. These filters are heuristics under evaluation, not guarantees of shape invariance.

- **MOG2:** stabilized adaptive background subtraction with shadow labels excluded. Moving belt texture, reflections, shadows and imperfect alignment produce fragmented or connected foreground. Initial foreground warm-up is included in accuracy evaluation.
- **Temporal:** absolute difference at a three-frame lag. Produces leading/trailing edges and belt texture; cannot detect a stationary parcel by itself.
- **Edges:** Canny, dilation and morphological closure, then external contours. Labels and outlines fragment; connected rails can form large contours.
- **Appearance:** weighted LAB distance from a manually selected exposed-belt sample in tuning frame 180. Mixed parcel colours and variable belt appearance limit one colour model.
- **Reference:** frozen pixelwise LAB median of 19 stabilized frames, indices 0–180 every 10 frames. This is tuning-only background calibration, not an empty-belt reference. Persistent parcel occupancy contaminates parts of the median; this is a measured design limitation, particularly at the crowded left side.
- **Fusion:** frozen-reference proposals plus foreground evidence supported by appearance and edges. Fixed-reference evidence remains available when motion stops. Shared shadows/texture can still connect parcels.
- **Fusion with watershed:** distance-transform seeds and marker watershed only for components with multiple separated peaks. Can split irregular/label-rich parcels and cannot reconstruct fully occluded instances. The quantitative comparison determines whether it helps.
- **Unstabilized MOG2 control:** same resize/crop/filter pipeline with an identity camera transform. This is an ablation, not a viable alternative camera compensation strategy.

Appearance distance was selected from 18/25/32 and reference difference from 20/35/50, using tuning F1 only. Other baseline settings are recorded in configuration. No additional parameter fitting was performed on the evaluation segment. Pilot results preceding the fixed-reference experiment are retained separately; the final comparison uses the frozen configuration.

## Annotation and evaluation protocol

Forty frames were extracted at indices 0,15,…,585, before detector comparison. The assistant visually authored bounding boxes from the original images and reviewed/corrected their overlays. **These are approximate assistant-authored visual reference labels, not independently human-verified ground truth.** They are useful for a reproducible preliminary comparison; human review is required before using their scores for an assignment accuracy claim or training-quality dataset. The annotation authoring script retains the literal coordinates and corrections; no detector boxes were used as labels.

Boxes describe visible axis-aligned extents, not amodal hidden parcel shape; shadows are excluded. Cropped parcels with at least 20 native pixels visible width are included. Heavily occluded/clipped uncertain parcels are explicit ignore regions. The final set contains **235 scored parcel instances and 32 ignored regions**: 13 tuning frames / 77 instances; 3 gap frames / 18 instances; 24 evaluation frames / 140 instances. Gap frames are scored separately but never used for selection. Frames 195–225 separate tuning (0–180) and evaluation (240–585). This is a single-clip temporal split; the same physical parcels may appear across segments, and adjacent samples are correlated. It is not a cross-camera or independent-site validation.

Maximum-cardinality one-to-one bipartite matching uses IoU ≥0.50, preferring high-IoU neighbours. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). An unmatched prediction with at least 50% of its own area inside an ignore region is excluded from FP after valid matches are assigned. Full per-frame boxes, matches and scores are in evaluation JSON. These are single-operating-point metrics, not COCO AP/mAP.

Duplicate diagnostic: unmatched prediction also matching an already matched ground-truth box at IoU ≥0.50. Merge diagnostic: one prediction covers at least 50% of each of two labelled objects, each occupying at least 10% of prediction area. Merge and duplicate counts are structural diagnostics and need not add to FP; broad overlapping annotation boxes can also trigger a merge flag. Zero duplicate flags do not establish perfect instance detection. No tracking ID-switch metrics are applicable.

### Held-out detection results: 24 frames, 140 scored instances

| Method | Precision | Recall | F1 | TP | FP | FN | Merge flags | Duplicate flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mog2 | 0.190 | 0.157 | 0.172 | 22 | 94 | 118 | 32 | 0 |
| temporal | 0.238 | 0.221 | 0.230 | 31 | 99 | 109 | 30 | 1 |
| edges | 0.000 | 0.000 | 0.000 | 0 | 1 | 140 | 0 | 0 |
| appearance | 0.179 | 0.086 | 0.116 | 12 | 55 | 128 | 23 | 0 |
| reference | 0.058 | 0.021 | 0.031 | 3 | 49 | 137 | 17 | 0 |
| fusion | 0.048 | 0.014 | 0.022 | 2 | 40 | 138 | 15 | 0 |
| fusion_watershed | 0.113 | 0.050 | 0.069 | 7 | 55 | 133 | 20 | 1 |
| mog2_unstabilized | 0.262 | 0.200 | 0.227 | 28 | 79 | 112 | 20 | 0 |

The demonstration method was selected on tuning F1, so it need not be the highest-scoring evaluation method. Evaluation outcomes did not trigger retuning. See [early crowded scene](comparison_00060.jpg), [mixed dark parcels](comparison_00165.jpg), [later held-out scene](comparison_00300.jpg), and [held-out mixed appearances](comparison_00480.jpg). Green boxes are reference labels; red boxes are detector proposals. All 40 labelled frames have per-method comparison images in `comparisons/`.

Camera alignment improvement did **not** translate into improved MOG2 detection with these settings: stabilized F1 is 0.172, versus 0.227 for the unstabilized control. Resampling, moving surface texture, background adaptation and instance-mask merging remain confounders. Background residual reduction is not evidence of detector accuracy. Tuning contains brown/blue/dark parcels; later evaluation adds white cartons and mixed wrapping, exposing the poor transfer of these heuristics.

Selected baseline recall by appearance on evaluation frames:

| Appearance | Matched / labelled | Recall |
|---|---:|---:|
| carton | 0 / 47 | 0.000 |
| blue_wrapping | 1 / 8 | 0.125 |
| dark_wrapping | 3 / 44 | 0.068 |
| white_carton | 3 / 33 | 0.091 |
| mixed_wrapping | 0 / 8 | 0.000 |

## Stationary-object check

After sequentially processing through source frame 300, the exact image is repeated 240 times. Proposal counts are:

| Method | First repeat | Last repeat | Range |
|---|---:|---:|---:|
| mog2 | 6 | 0 | 0–7 |
| appearance | 3 | 3 | 3–3 |
| reference | 3 | 3 | 3–3 |
| fusion | 3 | 3 | 3–3 |

This is only a synthetic frozen-image persistence check. Persistent proposals may be wrong; it is not stationary-parcel recall, a physical stop/restart experiment, or proof of robustness. It demonstrates why adaptive motion-only evidence is insufficient and why a frozen appearance cue is retained.

## CPU performance

Measured hardware: **11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz**, 4 logical CPUs, 7.78 GiB physical RAM; Windows-11-10.0.26300-SP0. Python 3.12.6, OpenCV 4.14.0, NumPy 2.5.5; OpenCV explicitly limited to 1 worker thread. No GPU/neural inference. This is a Windows host benchmark, **not measured edge-device performance**.

Each baseline is replayed once over all 607 frames; the selected method is repeated three times to measure its timing variability. These are separate benchmark runs without concurrent detector experiments. First 20 frames are excluded from latency summaries (587 timed frames/run). Compute includes resize, camera estimation, cropped image/validity-mask alignment, detection and box mapping; file decode is separately added. It excludes startup/template calibration, held-out diagnostic flow, metric matching, overlays, encoding and disk image writes. Table values average available per-run mean latency; p95 column averages available per-run p95. Baseline timings have only one replay and should not be treated as statistically stable rankings. FPS is reciprocal mean service time, not camera-capture FPS or guaranteed sustained throughput.

| Method | Compute mean ms | Compute p95 ms | Compute FPS | Decode + compute ms | Decode + compute FPS |
|---|---:|---:|---:|---:|---:|
| mog2 | 56.95 | 78.97 | 17.6 | 60.80 | 16.4 |
| temporal | 33.13 | 57.33 | 30.2 | 36.39 | 27.5 |
| edges | 36.56 | 51.57 | 27.3 | 40.00 | 25.0 |
| appearance | 112.16 | 350.69 | 8.9 | 118.43 | 8.4 |
| reference | 81.21 | 187.10 | 12.3 | 85.85 | 11.6 |
| fusion | 90.05 | 129.86 | 11.1 | 93.62 | 10.7 |
| fusion_watershed | 101.18 | 166.45 | 9.9 | 105.46 | 9.5 |
| mog2_unstabilized | 26.69 | 36.91 | 37.5 | 30.17 | 33.1 |

The detection-only demo, including overlays and encoding, processed 607 frames in **65.53 s** (**9.3 output frames/s**). All **607 frames** of the saved MP4 were decoded successfully. Source timing is preserved at 29.97 FPS; this offline run is not paced to real time. CPU process time is recorded in raw JSON, but no OS-sampled CPU-utilization percentage is claimed. Per-stage timing and run ranges are in [performance summary](performance_summary.json).

## Limitations and next recommendation

Mixed wrapping, moving belt texture, shadows, parcel proximity, partial occlusion and oblique projection defeat these simple instance masks. Stabilization helps camera alignment but cannot supply missing instance boundaries. Template initialization without an empty belt also hurts. These findings reject the tested configurations; they do not prove every possible classical method impossible. Additional fragile per-video rules are not a sensible use of effort.

After approval, collect/verify a parcel-labelled dataset with varied wraps, empty belt, stopping/restarting, close/touching parcels, lighting changes and camera variation. Evaluate a small trained single-class parcel detector against this classical baseline with a genuinely separated validation set; export/quantize only after measuring accuracy and CPU cost on the intended device. Preserve background compensation for later image-motion measurements, regardless of the detector chosen. No real-world speeds, physical calibration, stopping/slipping robustness, long-run reliability or target-edge throughput are established here.

Footage provenance/reuse permission remains unknown, as documented in Video inspection. The local video was user-supplied. Original source/creator/licence must be established before redistribution of the footage or derivative demo.

**Classical detection is complete. Wait for user approval before Multi-object tracking.** A trained detector is a recommendation only; implementation and training require a separately agreed scope before parcel tracking.
