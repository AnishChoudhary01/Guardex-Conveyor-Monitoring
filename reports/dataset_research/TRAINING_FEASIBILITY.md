# Dataset research — YOLOv8n training and evaluation proposal

**Status: planning complete; downloads and training await approval.** Use **YOLOv8n detection initialized from `yolov8n.pt`**, with one class `0: parcel`. Keep the existing camera stabilizer and every classical detector/result. No tracking, counting or speed estimation is included. PyTorch and Ultralytics are not installed in the project environment; no weights were loaded or downloaded.

## Model and dataset choice

The official [YOLOv8 model documentation](https://docs.ultralytics.com/models/yolov8/) lists the nano detection model at about **3.2 million parameters** and supports training/export. Start from pretrained features and replace/adapt the detection class head to one class; COCO categories must not be relabelled as parcels or used as parcel ground truth. Use the requested YOLOv8n, not a larger variant or a segmentation architecture. No model benchmark from the documentation is a measurement on our CPU or footage.

Propose the compact **Package-Seg** corpus as external transfer-learning data after approval and audit. Convert its YOLO polygon instances to detection boxes, map `package` → `parcel`, and retain the published recording-based train/validation/test groups. See [dataset research](DATASET_RESEARCH.md) for source, licence, counts, competing datasets and unresolved checks. Add Parcel2D only if a train/validation audit identifies a material coverage gap and a small 2D subset can be obtained without unnecessary 3D downloads.

## Annotation review: current data cannot be treated as verified truth

The new [review index](ANNOTATION_REVIEW.md) links **40 native-resolution raw/label pairs**, five overview sheets and two human review ledgers. The original Classical detection JSON/images are unchanged. All draft labels remain pending; the assistant's review is not independent human verification.

Geometry/integrity audit: **235 scored draft instances + 32 ignored regions**, no out-of-bounds boxes and matching hashes for all 40 source images. Geometry checks do not establish correct parcel identity, instance separation, missing-object coverage or box accuracy. Appearance counts among the 235 scored drafts are **92 dark wrapping, 66 cartons, 36 blue wrapping, 33 white cartons and 8 mixed wrapping**. These are repeated frame instances, not 235 unique parcels.

Visible issues requiring human correction include:

- **Frames 150–210, dark packages:** several boxes extend into exposed belt/shadows or have displaced top/bottom boundaries. [Frame 180](annotation_previews/frame_00180.jpg), objects 3–5, is a clear review priority. The original source is shown without overlays beside it.
- **Rear-row ignore boxes:** revisit every ignored entry's location, whether a real parcel is identifiable, and whether its visible extent can be annotated. An ignore flag is not a confirmed detection or a valid background label.
- **Frame boundaries and close parcels:** inspect every entering/leaving package, separation of black packages, and whether labels follow visible parcel extents consistently. Box intersection is only an audit flag; it is not an occlusion annotation.
- **Background parcels and class scope:** external data labels generic packages, including stationary ones. Local labels historically focus on the conveyor. Before export, decide and document which visible packages inside a training crop need labels; do not train with recognizable, relevant parcels silently unlabelled as background. One practical policy is to label all identifiable parcel instances within each training image/crop and keep a separate on-belt relevance attribute for ROI-filtered operational evaluation.

Human workflow: use `object_review.csv` for accept/correct/remove decisions, corrected native `xyxy` coordinates and occlusion/touching attributes; use `frame_review.csv` for missing instances and frame completeness. Record reviewer and date. Save approved corrections to a **new annotation version**, leaving the originals intact. Review all instances, not just the flagged ones. A second pass is especially useful for partially hidden, clipped and irregular parcels. No export script or training-ready label set is generated in this phase.

**Ignore handling is an export gate:** standard YOLO detection TXT labels do not encode our custom per-instance ignore flag. Simply dropping the 32 ignored labels would turn visible parcels into unlabelled negatives. Resolve their labels, use reviewed crops that exclude unresolved content, or exclude the affected training images; do not silently discard them while keeping the image. Do not discard a sealed evaluation frame merely because it is difficult.

### Are additional local annotations needed?

Yes, for trustworthy adaptation and coverage; fix the existing drafts first. Only 13 legacy tuning frames lie before frame 181, and their scored drafts contain **no white cartons or mixed wrapping**. Those appearances occur in the later legacy evaluation segment. Annotating dense neighbouring frames would add correlated views, not independent examples or new parcel types.

An optional, small queue proposes **six early training frames: 7, 22, 37, 52, 67, 82**, and **two development frames: 157, 172**. Annotate them only when human inspection finds a useful new extent/occlusion condition. They have not been extracted or labelled in Dataset research. Their current status is `PROPOSED_NOT_ANNOTATED`. Do not label intermediate/evaluation neighbours and move them into training to improve a score. A different recording containing white/mixed parcels, stops and touching objects would add more value than densely sampling this clip.

## Leakage prevention and evaluation separation

### External corpus

1. Pin release/configuration revision, archive hash and class/label policy. Inspect **train/validation only** for coverage and quality after download approval.
2. Keep recording/scene and augmentation-parent families together. Check exact/near duplicates across splits and record any regrouping before training. A public random image split is not sufficient evidence of independence.
3. Reserve the advertised **292-image Package-Seg test recording group** without image preview or model-based selection. This is a **proposed reservation**, not a downloaded/audited test manifest. Only call it accepted after source grouping and duplicate checks pass.
4. Tune epochs, augmentation, image size, confidence and NMS on train/development data. Open the test for a final locked-model evaluation; do not repeatedly pick the winning model on test scores. Unknown overlap with pretrained corpora cannot be ruled out from these metadata pages.

### Our 607-frame recording

Existing Classical detection evaluation frames have been viewed and scored. They cannot honestly be renamed a new untouched test. Preserve the **entire frame 240–606 segment** outside training, not just its 24 labelled frames. Keep the 24 frames as a **legacy comparison set** with their limitations recorded.

For a tiny local-adaptation pilot only, propose this further partition inside the early segment:

| Role | Native frame range | Existing labelled frames | Use |
|---|---|---|---|
| Adaptation train | 0–90 (~0–3.00 s) | 0,15,30,45,60,75,90 (7 frames) | Human-verified labels only; optional six new early views |
| Temporal gap | 91–149 | 105,120,135 (3 frames) | Exclude from both training and model selection |
| Development | 150–180 (~5.01–6.01 s) | 150,165,180 (3 frames) | Human-verified local development; never training; optional 157/172 |
| Legacy gap | 181–239 | 195,210,225 (3 frames) | Keep unused |
| Legacy benchmark | 240–606 (~8.01–20.22 s) | 24 existing frames at 15-frame intervals through 585 | No training, augmentation source, calibration or hyperparameter selection |

This stricter proposal differs from the original 13-frame tuning split; it does **not** modify it or its results. The same physical parcels/background can cross these ranges despite the temporal gap. Seven to thirteen training views and three to five development views are too small to validate generalization or meaningful early stopping by themselves. Use external recording-separated validation, treat local results as exploratory and prioritize another recording before claiming dependable adaptation.

A genuinely unseen **local test requires a separate recording**, reserved before previews/tuning. None is currently available. Until then, report external sealed-test results and the exposed legacy local benchmark separately; do not claim an independently tested local production detector.

## Proposed training experiments after approval

All values below are proposed starting points, not results or validated optimal settings. `config/detector_training_plan.json` is a planning record, not an executable Ultralytics config.

| Stage | Proposed setup | Selection rule |
|---|---|---|
| Smoke test | YOLOv8n pretrained; 416 px; batch 8; 2 epochs on a small verified training subset | Check class mapping, per-instance labels, loss behaviour, available memory and epoch time. Do not use test images. |
| External transfer | Same nano model at **416** and **640**; up to 100 epochs/run, early-stop patience 15; batch 8, reduce to 4 if necessary; GPU mixed precision | Choose using external validation plus approved local development only. Keep identical groups and comparable seeds. |
| Optional local adaptation | Start from the selected external checkpoint; conservative LR around 1e-4, up to 20 epochs, patience 5; retain external training replay (target about 75% of examples) | Only with verified labels and sufficient useful diversity. Compare external-only against adapted model on development data. Skip adaptation if the tiny local set makes selection unstable. |
| Export | FP32 ONNX, batch 1, fixed supported input size; CPU runtime | Compare exported and PyTorch boxes/confidences/NMS and accuracy before timing claims. |

Use mild brightness/colour changes, ±5° rotation, translation about 5% and scale perturbation about 20%, with correctly transformed/clipped labels. Start without mosaic, mixup or flips; large transformations and unrealistic synthetic touching can distort this fixed-camera task. No augmentation on validation/test. Package-free negative training examples must actually be free of relevant parcels. Keep validation at native scene distribution and preserve small/occluded instance labels.

Ultralytics documents [training and early-stopping configuration](https://docs.ultralytics.com/modes/train/) and [augmentation settings](https://docs.ultralytics.com/usage/cfg/). Explicitly use `yolov8n.pt`; current documentation contains examples for newer families, which are not a request to change the user's model. Pin a tested Ultralytics/PyTorch combination in a separate training environment after approval, retaining the current minimal classical environment. Built-in dataset configuration and weight constructors may auto-download: neither has been invoked here.

## CPU inference and retained stabilization

The official [ONNX integration documentation](https://docs.ultralytics.com/integrations/onnx/) supports CPU inference. Plan PyTorch CPU FP32 as a correctness reference and ONNX Runtime CPU FP32 as the first deployment candidate. Time preprocessing, inference, NMS, ROI filtering, camera estimation and any alignment separately and together, with batch 1. Test actual 416 and 640 inputs; do not infer speed from parameter count or vendor benchmark tables. Verify output coordinate/letterbox mapping and partial-occlusion behaviour after export. Consider INT8 only later, with training-only representative calibration images and measured parity/accuracy/speed; quantization is not a guaranteed speed-up. FP16 CPU support/performance must not be assumed.

Preserve `BackgroundStabilizer` unchanged. Two later integration options should be measured: (A) stabilized ROI inference with correctly transformed labels/boxes, maintaining the existing coordinate convention, and (B) raw-image inference with the same background transform used to compensate box coordinates, avoiding an unnecessary image warp for the neural detector. Both need consistent crop/letterbox and ROI policies. No integration is implemented now.

**There is already a real-time budget issue.** The measured selected classical pipeline spent 28.31 ms in camera estimation + 3.66 ms in alignment + 7.09 ms in resizing, about **39.06 ms before detection**. A 29.97 FPS stream permits about **33.37 ms/frame**. On those host measurements, retaining all these per-frame operations already exceeds that budget. Coordinate compensation may remove a warp but does not remove feature estimation. Avoid promising that replacing the detector alone will reach real time; any later optimization of stabilization cadence, feature count or background-only processing needs a separate measured comparison while preserving accuracy. No edge-device FPS is known.

## Estimated resources — not measurements

| Resource | Planning allowance | Qualification |
|---|---|---|
| Training GPU | One available T4-class GPU, preferably 16 GB VRAM; target 8–16 GB | Batch/resolution memory is unmeasured; start with the smoke test and reduce batch if needed. |
| Colab host RAM | About 12 GB or more | Avoid caching an unnecessarily large image corpus in RAM. |
| Free disk | Reserve 10–15 GB for a separate environment, data, checkpoints and exports | Primary dataset is only ~109 MB compressed; environment/install and intermediate files dominate this budget. Not a measured installation footprint. |
| Training time | Roughly 20–120 minutes per external 100-epoch run; approximately 1–4 GPU-hours for the two-resolution experiment | Unmeasured planning range for ~1.6k training images, not a guarantee. Measure short-run seconds/epoch and replace this estimate before committing a session budget. Early stopping may shorten runs; quotas/I/O can extend them. |
| Model storage | Rough tensor scale: ~12.8 MB at FP32 for 3.2M parameters; FP16 ~6.4 MB, INT8 ~3.2 MB | Arithmetic estimates only. Actual single-class head, ONNX graph, buffers, metadata and checkpoints change file size; measure actual exports later. |
| Human annotation review | Budget roughly 1–3 minutes/frame plus difficult-instance correction and a second pass | Estimate, not observed labour time. No reviewer has signed off any label in the prepared ledgers. |

The existing host is an Intel i3-1115G4, four logical CPUs, 7.78 GiB RAM in the recorded Classical detection benchmark. No suitable CUDA training GPU has been verified; CPU training is technically possible but not the proposed efficient path. [Google's Colab FAQ](https://research.google.com/colaboratory/faq.html) states that resource availability and limits vary. A particular GPU, free session length, price or completion time is not guaranteed. No paid resource or cloud upload has been initiated.

## Eventual evaluation and comparison protocol

- **Common detection scores:** precision, recall and F1 at IoU 0.50, with confidence/NMS fixed on development data; report TP, FP and misses. Calculate mAP50 and mAP50–95 with a standard detection evaluator, retaining confidence-ranked predictions. Old classical results do not contain comparable confidence-ranked AP: mark their mAP unavailable unless a defensible new scoring method is explicitly implemented and documented.
- **Instance failure diagnostics:** apply the existing merge/duplicate definitions to the same boxes and label policy; these are overlap diagnostics, not proven physical contact. Human-tag occlusion and touching; report stratified recall/AP with denominators. Do not infer occlusion from bbox intersection or claim robustness from a handful of cases.
- **Label-version fairness:** retain original Classical detection scores as historical results. After human corrections, re-score cached classical predictions and the neural detector against the **same verified label version**, ignore policy, ROI, IoU and frame set. Do not compare corrected neural scores directly against old unverified-label scores as if they shared ground truth.
- **Model/compute:** actual parameter count, checkpoint/ONNX bytes, precision/runtime, hardware/software, input shape, threads, warm-up, repeat count, inference mean/median/p95 latency and reciprocal service FPS. Separately measure complete decode + stabilization + preprocessing + inference + NMS + ROI pipeline FPS and annotated-export FPS. Use the same source, frame set and hardware as the classical controls; no concurrent benchmark workload. Report actual target-edge results only if tested there.
- **Comparison anchors:** best legacy held-out F1 **0.230** belongs to the temporal classical detector, which measured **30.19 compute FPS / 27.48 decode+compute FPS**. The **9.88 compute FPS** figure belongs to the tuning-selected watershed fusion detector, whose held-out F1 was **0.069**. They are different operating points and must not be combined into a fictional single baseline. Source: preserved [Classical detection report](../phase2/REPORT.md), [metrics](../phase2/detection_metrics.csv) and [timings](../phase2/performance_summary.json).
- **Acceptance:** require a material accuracy improvement on development and reserved evaluation, reliable individual-instance separation, and a measured latency acceptable to the intended device. No trained accuracy, mAP, speed-up or model file size is claimed in this phase.

## Approval boundary

The concrete proposed next action is: download only the approximately 109 MB Package-Seg release after recording its licence/version, audit train/validation and split provenance, finish independent annotation review, then run a small YOLOv8n GPU smoke test before the bounded transfer-learning experiments. If source audit or human verification fails, stop that training plan and report the gap. A truly unseen local test also requires new footage.

**Wait for the user's approval before any external dataset/weight download or model training.** Multi-object tracking, tracking, counting and speed estimation remain out of scope.
