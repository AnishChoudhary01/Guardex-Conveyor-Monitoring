# Video inspection — Video inspection and feasibility

## Conclusion

Use a **classical CV prototype with camera-motion compensation, parcel ROI, motion foreground proposals, edge/shape refinement, and lightweight tracking** as the next experiment. Colour should be supporting evidence only. The supplied clip contains mixed parcels, not just brown cardboard boxes.

Classical CV is plausible for this scene, but **reliable individual-parcel detection has not yet been demonstrated**. The trial masks fail to give consistently clean, separate instances. Classical detection must validate and refine them on labelled examples before committing to this detector for the full system. No training or YOLO dependency is justified yet. A COCO model does not supply a dedicated cardboard-box class and would not resolve this task by assumption.

## Input and measured metadata

| Item | Observation |
|---|---|
| Local source | `data/input.mp4`, 4,179,525 bytes |
| Resolution | 960 × 540 pixels |
| Nominal frame rate | 29.97002997 FPS |
| Container frame count | 607 |
| Sequentially decoded frames | 607 |
| Duration, decoded frames / nominal FPS | 20.25357 seconds |
| Last frame timestamp, index / nominal FPS | 20.22020 seconds |
| Decode completeness | All 607 advertised frames decoded successfully |

Frame-index timing assumes constant frame rate. Presentation-timestamp regularity has not been independently verified; this should be checked before implementing prerecorded-video speed measurements. Runtime processing time must not substitute for video time.

Twelve full-resolution frames were saved at approximately 0.00, 1.84, 3.67, 5.51, 7.34, 9.18, 11.04, 12.88, 14.71, 16.55, 18.39, and 20.22 seconds. See [contact sheet](contact_sheet.jpg), individual `frame_*.jpg` files, and [metadata](metadata.json).

## Visual inspection

| Topic | Findings and implications |
|---|---|
| Camera stability | Visually modest drift rather than a perfectly fixed camera. Sparse LK on a stationary cage/wall patch confirms movement. Stabilize to a reference and anchor the ROI/counting line there. |
| Camera angle/perspective | Elevated oblique side view. Belt edges slope down toward the right; top and side faces of packages are visible. Apparent dimensions depend on depth and parcel height. |
| Conveyor direction | Parcels traverse from right to left, generally toward the upper left along the projected belt axis. Do not assume motion is exactly horizontal. |
| Appearance | Brown cartons, bright blue packages, black plastic-wrapped parcels with white labels, white cartons, and irregular wrapping. No single hue represents all objects. |
| Size | Large variation. Approximate visual examples in frame 331 range from a small brown carton around 110 × 140 px to a white carton around 285 × 240 px. These are illustrative image extents, not an annotated size distribution or physical dimensions. |
| Spacing | Uneven gaps, multiple parcels present simultaneously, and closely following packages. Initial/final parcels can be cropped by frame boundaries. |
| Overlap/touching | Some nearby black parcels have partly overlapping silhouettes in the oblique view. Physical contact cannot be established from these samples. Persistent heavy occlusion and reliably separable touching instances are not demonstrated. |
| Belt contrast | Grey/green belt separates well from some light/brown packages; dark wrapping is closer in intensity. White labels and tape fragment threshold masks; cast shadows can join regions. |
| Lighting | Bright labels, reflective tape/wrapping, and strong local shadows. No obvious large illumination transition in the sampled frames. Whole-frame grey mean spans 104.84–116.79 over all frames, but changing parcel content also changes this statistic; it does not isolate lighting stability. |
| Exposed belt | Textured/worn surface is visible between parcels and near the front edge. Sparse optical flow is worth testing there, but feature availability and independent belt-motion accuracy have not been measured. Masks must exclude parcels, shadows, stationary rails, and blue housing. |
| Physical references | No verified belt width, measured marker spacing, parcel dimensions, or camera calibration supplied. Printed labels and familiar-looking cartons do not establish scale. Report px/s until calibration exists. |

## Camera-motion probe

Shi–Tomasi features and forward/backward Lucas–Kanade tracking were applied to the background patch `(x=300, y=5, width=150, height=125)` every 15 frames. Points failing a one-pixel round-trip check were excluded; at least eight surviving points were required per pair.

Measured across 40 valid pairs:

- Median pair translation: **dx = −0.4205 px, dy = +1.3204 px**.
- 95th percentile of pair median translation magnitude: **3.4892 px**.
- Median feature residual around each pair translation: **0.0922 px**.

These are inter-sample measurements on one manually selected patch, not accumulated whole-scene drift or a calibrated camera model. They justify testing robust background-based stabilization. Use background features across several stationary areas and an affine transform with outlier rejection; exclude moving parcels and belt. Measure residual motion before trusting corrected speeds. If compensation is unreliable, mark measurements unavailable.

## Detection feasibility probes

[Comparison image](feasibility_comparison.jpg) shows four timestamps: 1.84, 5.51, 11.04, and 16.55 seconds. Raw masks are also saved as `probe_*.png`. The trial polygon is intentionally broad enough to include raised parcel silhouettes; it includes clutter behind them. It is **not a finished production ROI**. A narrower belt mask is separately required for belt optical flow.

| Probe | Settings | Observed result |
|---|---|---|
| HSV brown segmentation | H 8–35, S 45–255, V 45–255 in OpenCV units | Captures portions of cartons but also belt/background; misses or breaks blue, black, and white parcels. Reject as sole detector. |
| Adaptive Gaussian threshold | Grayscale, inverse binary, block 31, C 7 | Highlights text, tape, belt texture, and object edges; fragments each parcel rather than producing filled instances. Use edges only as supporting structure. |
| MOG2 foreground | History 180, variance threshold 25, shadows enabled; retain foreground value 255; 5 × 5 closing | Reveals moving parcel regions but also camera/background motion, fragmented parcels, and spurious regions. Unstabilized MOG2 is insufficient. |

For reproducibility, connected components with area ≥400 px had these counts:

| Frame | HSV | Adaptive | MOG2 |
|---|---:|---:|---:|
| 55 | 8 | 25 | 5 |
| 165 | 6 | 24 | 7 |
| 331 | 6 | 21 | 14 |
| 496 | 7 | 19 | 9 |

**These are mask-component counts, not predicted parcel counts, ground truth, or accuracy metrics.** No hyperparameter search or labelled evaluation was performed. LAB segmentation, stabilized foreground detection, watershed, and learned detection have not been tested in this phase.

## Recommended architecture and validation gates

1. **Acquisition and stabilization:** support file/camera sources later, preserve source timestamps, estimate background transform, and map each frame into a fixed reference. Process at native resolution initially; benchmark downscaling only after small-parcel detection is adequate.
2. **Two ROIs:** a parcel search area including elevated silhouettes, with static-clutter exclusions; and a narrower belt-surface polygon. Configure in reference coordinates. A temporary line near the central belt can be chosen in Classical detection after checking occlusion and full visibility.
3. **Detection:** test stabilized MOG2 as proposal generation, combine with belt/background appearance and edge/contour closure, then filter by perspective-aware size and geometry. Avoid aggressive morphology that merges adjacent objects. A frozen/reference appearance cue is needed for stationary parcels because adaptive background models can absorb them. Do not claim stopped-object handling until tested.
4. **Instance separation:** first inspect whether a merged proposal comes from shadows, partial occlusion, or true touching. Test distance-transform watershed with conservative markers and tracking predictions only when distinct instances remain visible. Watershed cannot reconstruct a fully occluded box. If validated classical proposals still miss/merge parcels, consider a small custom detector; justify annotation/training with measured failure cases.
5. **Tracking:** use constant-velocity prediction and gated centroid/IoU association. Start with greedy assignment if unambiguous, adding Hungarian assignment only if crowded associations justify it. Keep tracks through short misses, confirm new IDs, and age out lost tracks. Kalman correction and explicit merge/occlusion handling remain to be evaluated.
6. **Counting:** signed distance to a directional line, a configurable hysteresis band, confirmed transitions in the right-to-left direction, and a per-ID counted flag. Tracks first observed beyond the line cannot be assumed to have crossed it. ID recovery matters because an ID flag alone does not prevent counting the same physical parcel twice after fragmentation.
7. **Individual speeds:** smooth tracked displacement over a temporal window in source time after removing camera motion. Report px/s. For future homography, calibrate a belt-plane mapping using measured coplanar points; elevated parcel centres do not lie on that plane. Prefer a consistent contact/base feature where visible and document remaining parallax error.
8. **Hybrid belt speed:** robust median longitudinal velocity of confirmed tracks provides an explicitly labelled object-based estimate. Periodically run Shi–Tomasi/LK on exposed belt pixels, dilate parcel exclusions, apply forward/backward and direction checks, and aggregate surviving flow. Use the same corrected coordinate system and time basis for comparisons. Compare only comparable belt locations/scales when perspective remains unrectified. A stale/low-confidence reading is unavailable, not zero. Preserve near-zero flow as a valid stopped candidate when there are sufficient reliable features. Disagreement indicates possible slip or estimation error, not proven slip.
9. **Output/evaluation:** OpenCV overlays and output writer, per-stage timings, crossing-event ground truth, representative instance labels, ID-switch review, speed stability, and object-only versus hybrid cost on identical frames. Select optical-flow cadence by measurement, initially testing every 3–5 frames. No web components are needed.

This design has no model-inference requirement and can reduce work through ROIs, sparse features, and periodic flow. It is suitable to prototype for edge use, but real-time throughput and target-device compatibility remain unbenchmarked. Stabilization adds necessary work for this particular footage.

## Scope, measured results, and limitations

Completed: full decode, metadata extraction, twelve saved frames, four segmentation comparisons, and a background-motion probe. Both inspection scripts executed successfully on the complete clip. Python 3.12.6, OpenCV 4.14.0, and NumPy 2.5.5 were used.

Not measured: detection recall/precision, ground-truth crossing count, predicted count, duplicate counts, ID switches, individual/belt speeds, flow confidence on the belt, slip, speed agreement, processing FPS, latency, CPU usage, or edge-device performance. Host hardware inventory through Windows CIM was unavailable in the restricted environment. No evaluation results are fabricated in its place.

The approximately 20-second clip is too limited to establish robustness across long runs, different cameras/belts, sustained contact, full occlusion, stopping/restarting, abrupt lighting changes, reverse travel, empty-belt operation, or slippage. The sampled images do not establish those events; dedicated clips and ground truth are needed. No physical speed can be claimed without scale calibration.

The original footage creator, source, licence, and reuse permissions are unknown; the user supplied the local file. Obtain original attribution and applicable permission before sharing the footage or a derived demonstration video.

## Plan of action

After approval, first implement and inspect stabilization plus ROI proposals on representative labelled frames. Continue to tracking/counting only when individual detections are adequate. Then add timestamp-based speed, independent belt flow, overlays, output video, live input, and measured benchmarking. If the first validation gate fails, report the failures and evaluate the simplest justified alternative.

**Classical detection has not started. User approval is required by the supplied assignment before proceeding.**
