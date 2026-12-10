"""Assemble the Classical detection report strictly from saved measured results."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from conveyor.geometry import polygon_mask


def main():
    root = Path('reports/classical_detection')
    evaluation = json.loads((root/'evaluation.json').read_text())
    benchmark = json.loads((root/'benchmark.json').read_text())
    tuning = json.loads((root/'tuning_results.json').read_text())
    config = json.loads((root/'selected_config.json').read_text())
    demo = json.loads((root/'demo_validation.json').read_text())
    selected = next(r for r in evaluation['methods'] if r['method']==config['selected_method'])
    annotations = json.loads(Path('data/annotations/conveyor/annotations.json').read_text())
    with (root/'detection_metrics.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['method','split','frames','ground_truth','tp','fp','fn','precision','recall','f1','mean_matched_iou','merged_detections','duplicate_detections','ignored_predictions'])
        writer.writeheader()
        for result in evaluation['methods']:
            for split,metrics in result['metrics'].items():
                writer.writerow({'method':result['method'],'split':split,**{k:metrics[k] for k in writer.fieldnames if k not in ('method','split')}})
    def performance(method):
        repeats = benchmark['methods'][method]
        fields = ('compute_ms','decode_compute_ms','estimate_ms','warp_ms','detect_ms','resize_ms')
        aggregate = {field:float(np.mean([r['timing'][field]['mean'] for r in repeats])) for field in fields}
        aggregate['compute_fps'] = 1000/aggregate['compute_ms']
        aggregate['decode_compute_fps'] = 1000/aggregate['decode_compute_ms']
        aggregate['compute_p95_ms'] = float(np.mean([r['timing']['compute_ms']['p95'] for r in repeats]))
        aggregate['run_mean_range_ms'] = [min(r['timing']['compute_ms']['mean'] for r in repeats),max(r['timing']['compute_ms']['mean'] for r in repeats)]
        return aggregate
    perf = {r['method']:performance(r['method']) for r in evaluation['methods']}
    (root/'performance_summary.json').write_text(json.dumps(perf,indent=2)+'\n')
    with (root/'performance.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method','mean_compute_ms','compute_fps','decode_compute_ms','decode_compute_fps','mean_estimation_ms','mean_crop_warp_ms','mean_detection_ms'])
        for name,p in perf.items():
            writer.writerow([name,p['compute_ms'],p['compute_fps'],p['decode_compute_ms'],p['decode_compute_fps'],p['estimate_ms'],p['warp_ms'],p['detect_ms']])
    drift = selected['drift_samples']
    def distribution(key):
        values = [r[key] for r in drift]
        return float(np.median(values)),float(np.percentile(values,95))
    before = distribution('before_px')
    after = distribution(config['stabilization']['model']+'_residual_px')
    metric_rows = []
    performance_rows = []
    for result in evaluation['methods']:
        m = result['metrics']['evaluation']
        metric_rows.append(f"| {result['method']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['tp']} | {m['fp']} | {m['fn']} | {m['merged_detections']} | {m['duplicate_detections']} |")
        p = perf[result['method']]
        performance_rows.append(f"| {result['method']} | {p['compute_ms']:.2f} | {p['compute_p95_ms']:.2f} | {p['compute_fps']:.1f} | {p['decode_compute_ms']:.2f} | {p['decode_compute_fps']:.1f} |")
    camera_rows = []
    for c in tuning['stabilization_models']:
        camera_rows.append(f"| {c['model']} | {c['residual_px']['median']:.3f} | {c['residual_px']['p95']:.3f} | {c['invalid_fits']} / 181 |")
    stop_rows = []
    for name,s in evaluation['synthetic_stop_probes'].items():
        stop_rows.append(f"| {name} | {s['first_repeated_count']} | {s['last_repeated_count']} | {s['minimum_count']}–{s['maximum_count']} |")
    recall_rows = []
    for appearance,r in selected['metrics']['evaluation']['recall_by_appearance'].items():
        recall_rows.append(f"| {appearance} | {r['matched']} / {r['total']} | {r['recall']:.3f} |")
    hardware = benchmark['hardware']
    p = perf[config['selected_method']]
    stable_mog = next(r for r in evaluation['methods'] if r['method']=='mog2')['metrics']['evaluation']
    raw_mog = next(r for r in evaluation['methods'] if r['method']=='mog2_unstabilized')['metrics']['evaluation']
    text = f'''# Classical detection — Camera stabilization and classical parcel detection

## Decision

The tested classical baselines do **not** provide sufficiently reliable individual-parcel detection for tracking. Recommend a **lightweight custom parcel detector**, with a small model such as YOLOv8n as an initial candidate to train and evaluate after approval. No neural model was installed, trained, or benchmarked here. A stock COCO model is not a dedicated parcel detector.

The demonstration uses **{config['selected_method']}**, the strongest compensated baseline on the tuning segment. This is an experimental comparison result, not an accepted production detector. Its held-out precision is **{selected['metrics']['evaluation']['precision']:.3f}**, recall **{selected['metrics']['evaluation']['recall']:.3f}**, and F1 **{selected['metrics']['evaluation']['f1']:.3f}** at IoU ≥0.50. Individual misses, merges and false positives remain visible in the comparisons. Further video-specific morphology/colour rules are not justified by these results.

## Scope and artifacts

Video inspection files are preserved. Classical detection adds modular source in `conveyor/`, configuration in `config/classical_detection.json`, 40 visually authored labelled frames in `data/annotations/conveyor/`, [evaluation JSON](evaluation.json), [metrics CSV](detection_metrics.csv), [benchmark JSON](benchmark.json), [performance CSV](performance.csv), and [detection-only video](detection_only.mp4).

No multi-object tracking, object counting, individual speed estimation, or belt speed estimation is implemented. Background point correspondences serve camera-motion estimation only; they are not parcel tracks.

## Stabilization

Shi–Tomasi points are selected **only** in configured stationary cage/wall/background polygons above the belt. Moving parcels and belt texture are excluded from these reference feature masks. Reference points are tracked directly into each current frame with pyramidal Lucas–Kanade and a forward/backward consistency check. RANSAC estimates a similarity transform; its inliers also yield a translation-only candidate. Direct reference matching avoids accumulated inter-frame transform error in this short clip. Longer clips will require careful reference refresh.

An entirely disjoint set of background polygons supplies the validation features. These features are not used for fitting. Model complexity is selected from their early tuning-segment residuals; later-segment diagnostics are then reported without changing the model. The comparison selected the simplest model passing a predeclared native-image p95 residual threshold of 1.5 px with fewer than three failed fits; translation failed this test. Diagnostics are computed on candidate transforms even when the production quality gate rejects a fit, avoiding a success-only residual comparison. These masks sample the stationary backdrop rather than all scene depths; foreground parallax and full belt-plane alignment have not been independently calibrated.

| Model, early tuning segment | Median validation residual px | p95 residual px | Rejected fits |
|---|---:|---:|---:|
{chr(10).join(camera_rows)}

**{config['stabilization']['model']}** is selected. Across {len(drift)} full-clip background validation samples at 15-frame intervals, displacement relative to the first frame has median **{before[0]:.3f} px**, p95 **{before[1]:.3f} px** before compensation; residual after compensation has median **{after[0]:.3f} px**, p95 **{after[1]:.3f} px**. These are reference-relative feature errors, not per-frame velocities. Production fit failures: **{selected['invalid_camera_fits']} / {selected['frames']}**. With invalid fits, detections are marked unavailable rather than publishing stale compensated boxes.

The pipeline resizes to 640 × 360 and warps only the parcel search rectangle (640 pixels wide, less than full-frame height). Pixel alignment is necessary for background subtraction and reference differencing; translating only output coordinates would not stabilize those pixel models. Output boxes are mapped back to source coordinates. No native 960 × 540 frame is warped during detection. Full small-frame warps appear only in offline visualization.

Measured selected-pipeline overhead: background estimation **{p['estimate_ms']:.2f} ms/frame**, cropped image plus validity-mask warps **{p['warp_ms']:.2f} ms/frame**; their sum is **{p['estimate_ms']+p['warp_ms']:.2f} ms/frame**. Held-out diagnostic flow is excluded from these production timings. See [raw versus compensated](stabilization_00600.jpg) and [ROI and feature masks](roi_and_background_masks.jpg).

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
{chr(10).join(metric_rows)}

The demonstration method was selected on tuning F1, so it need not be the highest-scoring evaluation method. Evaluation outcomes did not trigger retuning. See [early crowded scene](comparison_00060.jpg), [mixed dark parcels](comparison_00165.jpg), [later held-out scene](comparison_00300.jpg), and [held-out mixed appearances](comparison_00480.jpg). Green boxes are reference labels; red boxes are detector proposals. All 40 labelled frames have per-method comparison images in `comparisons/`.

Camera alignment improvement did **not** translate into improved MOG2 detection with these settings: stabilized F1 is {stable_mog['f1']:.3f}, versus {raw_mog['f1']:.3f} for the unstabilized control. Resampling, moving surface texture, background adaptation and instance-mask merging remain confounders. Background residual reduction is not evidence of detector accuracy. Tuning contains brown/blue/dark parcels; later evaluation adds white cartons and mixed wrapping, exposing the poor transfer of these heuristics.

Selected baseline recall by appearance on evaluation frames:

| Appearance | Matched / labelled | Recall |
|---|---:|---:|
{chr(10).join(recall_rows)}

## Stationary-object check

After sequentially processing through source frame 300, the exact image is repeated 240 times. Proposal counts are:

| Method | First repeat | Last repeat | Range |
|---|---:|---:|---:|
{chr(10).join(stop_rows)}

This is only a synthetic frozen-image persistence check. Persistent proposals may be wrong; it is not stationary-parcel recall, a physical stop/restart experiment, or proof of robustness. It demonstrates why adaptive motion-only evidence is insufficient and why a frozen appearance cue is retained.

## CPU performance

Measured hardware: **{hardware['cpu']}**, {hardware['logical_cpus']} logical CPUs, {hardware['physical_ram_bytes']/2**30:.2f} GiB physical RAM; {hardware['os']}. Python {hardware['python']}, OpenCV {hardware['opencv']}, NumPy {hardware['numpy']}; OpenCV explicitly limited to {hardware['opencv_threads']} worker thread. No GPU/neural inference. This is a Windows host benchmark, **not measured edge-device performance**.

Each baseline is replayed once over all 607 frames; the selected method is repeated three times to measure its timing variability. These are separate benchmark runs without concurrent detector experiments. First 20 frames are excluded from latency summaries (587 timed frames/run). Compute includes resize, camera estimation, cropped image/validity-mask alignment, detection and box mapping; file decode is separately added. It excludes startup/template calibration, held-out diagnostic flow, metric matching, overlays, encoding and disk image writes. Table values average available per-run mean latency; p95 column averages available per-run p95. Baseline timings have only one replay and should not be treated as statistically stable rankings. FPS is reciprocal mean service time, not camera-capture FPS or guaranteed sustained throughput.

| Method | Compute mean ms | Compute p95 ms | Compute FPS | Decode + compute ms | Decode + compute FPS |
|---|---:|---:|---:|---:|---:|
{chr(10).join(performance_rows)}

The detection-only demo, including overlays and encoding, processed {demo['frames_written']} frames in **{demo['wall_seconds_with_overlays_and_encoding']:.2f} s** (**{demo['output_fps']:.1f} output frames/s**). All **{demo['frames_decoded']} frames** of the saved MP4 were decoded successfully. Source timing is preserved at 29.97 FPS; this offline run is not paced to real time. CPU process time is recorded in raw JSON, but no OS-sampled CPU-utilization percentage is claimed. Per-stage timing and run ranges are in [performance summary](performance_summary.json).

## Limitations and next recommendation

Mixed wrapping, moving belt texture, shadows, parcel proximity, partial occlusion and oblique projection defeat these simple instance masks. Stabilization helps camera alignment but cannot supply missing instance boundaries. Template initialization without an empty belt also hurts. These findings reject the tested configurations; they do not prove every possible classical method impossible. Additional fragile per-video rules are not a sensible use of effort.

After approval, collect/verify a parcel-labelled dataset with varied wraps, empty belt, stopping/restarting, close/touching parcels, lighting changes and camera variation. Evaluate a small trained single-class parcel detector against this classical baseline with a genuinely separated validation set; export/quantize only after measuring accuracy and CPU cost on the intended device. Preserve background compensation for later image-motion measurements, regardless of the detector chosen. No real-world speeds, physical calibration, stopping/slipping robustness, long-run reliability or target-edge throughput are established here.

Footage provenance/reuse permission remains unknown, as documented in Video inspection. The local video was user-supplied. Original source/creator/licence must be established before redistribution of the footage or derivative demo.

**Classical detection is complete. Wait for user approval before Multi-object tracking.** A trained detector is a recommendation only; implementation and training require a separately agreed scope before parcel tracking.
'''
    (root/'REPORT.md').write_text(text,encoding='utf-8')
    first = cv2.imread('data/annotations/conveyor/frame_00000.jpg')
    colors = [('parcel search',config['roi']['parcel_polygon'],(0,220,255)),
              ('belt surface',config['roi']['belt_polygon'],(255,200,0))]
    for _,poly,color in colors:
        cv2.polylines(first,[np.array(poly,np.int32)],True,color,2)
    for name,color in [('background_polygons',(0,255,0)),('validation_polygons',(255,0,255))]:
        for poly in config['stabilization'][name]:
            cv2.polylines(first,[np.array(poly,np.int32)],True,color,2)
    cv2.rectangle(first,(0,475),(960,540),(20,20,20),-1)
    cv2.putText(first,'Yellow: parcel ROI | cyan: belt ROI | green: fit | magenta: held-out',(10,503),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1)
    cv2.putText(first,'Masks in first-frame reference coordinates | belt pixels preserved',(10,530),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1)
    cv2.imwrite(str(root/'roi_and_background_masks.jpg'),first)
    print('Report and CSVs generated from measured artifacts.')


if __name__=='__main__':
    main()
